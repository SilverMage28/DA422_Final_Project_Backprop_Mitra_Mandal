import os
import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision.datasets import CIFAR100
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from tqdm import tqdm
import timm
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Optional

#Configuration

try:
    from bitsandbytes.optim import AdamW8bit
    HAS_BNB = True
except ImportError:
    print("⚠️ bitsandbytes not installed. 8-bit AdamW will be skipped.")
    HAS_BNB = False

CONFIG = {
    "seed": 42,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "model_name": "vit_small_patch16_224",  # ~22M params
    "batch_size": 64,
    "num_epochs": 15,
    "warmup_epochs": 1,
    "lr": 3e-4,
    "weight_decay": 0.05,
    "num_workers": 2,
    "results_dir": "results_final",

    # Defaults for Projected AdamW
    "proj_compression": 32,
    "proj_block_size": 256,
    "proj_ortho_iters": 3,

    # For batch size search
    "max_bs_search": 512,
}

os.makedirs(CONFIG["results_dir"], exist_ok=True)


def seed_everything(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


seed_everything(CONFIG["seed"])


# Projected Optimizer 


class ProjectedAdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        compression_ratio: int = 32,
        block_size: int = 256,
        seed: int = 42,
        use_projection: bool = True,
        ortho_iters: int = 5,
    ):
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            compression_ratio=compression_ratio, block_size=block_size,
            use_projection=use_projection, ortho_iters=ortho_iters
        )
        super().__init__(params, defaults)
        self.base_seed = seed

    @torch.no_grad()
    def get_orthogonal_matrix(self, H, iters=5):
        # Newton-Schulz Iteration
        rows, cols = H.shape[-2], H.shape[-1]
        X = H / math.sqrt(rows)
        for _ in range(iters):
            A = torch.matmul(X.transpose(-2, -1), X)
            X = 1.5 * X - 0.5 * torch.matmul(X, A)
        return X

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        param_idx = 0

        for group in self.param_groups:
            use_proj = group.get('use_projection', True)
            comp_ratio = group.get('compression_ratio', 32)
            blk_size = group.get('block_size', 256)
            ortho_iters = group.get('ortho_iters', 5)
            rank = max(1, blk_size // comp_ratio)

            lr = group['lr']
            beta1, beta2 = group['betas']
            eps = group['eps']
            wd = group['weight_decay']

            for p in group['params']:
                param_idx += 1
                if p.grad is None: 
                    continue

                grad = p.grad
                state = self.state[p]
                p_flat = p.data.view(-1)
                g_flat = grad.view(-1)
                n = p_flat.numel()

                if len(state) == 0:
                    state['step'] = 0
                    state['seed'] = self.base_seed + param_idx
                    if not use_proj or n < blk_size:
                        state['compressed'] = False
                        state['m'] = torch.zeros_like(p_flat)
                        state['v'] = torch.zeros_like(p_flat)
                    else:
                        state['compressed'] = True
                        num_blocks = math.ceil(n / blk_size)
                        state['m_low'] = torch.zeros(num_blocks, rank, dtype=torch.float32, device=p.device)
                        state['v_low'] = torch.zeros(num_blocks, rank, dtype=torch.float32, device=p.device)

                state['step'] += 1
                step_t = state['step']

                if wd != 0:
                    p_flat.mul_(1 - lr * wd)

                if not state['compressed']:
                    m, v = state['m'], state['v']
                    m.mul_(beta1).add_(g_flat, alpha=1 - beta1)
                    v.mul_(beta2).addcmul_(g_flat, g_flat, value=1 - beta2)
                    m_hat = m / (1 - beta1 ** step_t)
                    v_hat = v / (1 - beta2 ** step_t)
                    denom = v_hat.sqrt().add_(eps)
                    p_flat.addcdiv_(m_hat, denom, value=-lr)
                    continue

                m_low, v_low = state['m_low'], state['v_low']
                num_blocks = m_low.shape[0]

                target_len = num_blocks * blk_size
                padding = target_len - n
                if padding > 0:
                    g_padded = torch.cat([g_flat, torch.zeros(padding, device=p.device, dtype=g_flat.dtype)])
                else:
                    g_padded = g_flat
                g_batch = g_padded.view(num_blocks, blk_size)

                gen = torch.Generator(device=p.device)
                gen.manual_seed(state['seed'])
                H = torch.randn(num_blocks, blk_size, rank, device=p.device, generator=gen, dtype=torch.float32)

                # Newton-Schulz
                Q = self.get_orthogonal_matrix(H, iters=ortho_iters)
                m_approx = torch.matmul(Q, m_low.unsqueeze(-1)).squeeze(-1)
                v_approx = torch.matmul(Q, v_low.unsqueeze(-1)).squeeze(-1)
                v_approx.abs_()

                m_approx.mul_(beta1).add_(g_batch, alpha=1 - beta1)
                v_approx.mul_(beta2).addcmul_(g_batch, g_batch, value=1 - beta2)

                m_hat = m_approx / (1 - beta1 ** step_t)
                v_hat = v_approx / (1 - beta2 ** step_t)
                denom = v_hat.sqrt().add_(eps)

                update_batch = m_hat / denom
                update_flat = update_batch.view(-1)
                if padding > 0: 
                    update_flat = update_flat[:-padding]
                p_flat.add_(update_flat, alpha=-lr)

                state['m_low'] = torch.matmul(Q.transpose(1, 2), m_approx.unsqueeze(-1)).squeeze(-1)
                state['v_low'] = torch.matmul(Q.transpose(1, 2), v_approx.unsqueeze(-1)).squeeze(-1)

        return loss


# Helper Functions

def get_param_groups(model, weight_decay, skip_layers=["head", "norm", "bias"]):
    projected_params = []
    standard_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(k in name for k in skip_layers) or param.ndim < 2:
            standard_params.append(param)
        else:
            projected_params.append(param)
    return [
        {"params": projected_params, "weight_decay": weight_decay, "use_projection": True},
        {"params": standard_params, "weight_decay": 0.0, "use_projection": False},
    ]


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct, total, total_loss = 0, 0, 0.0
    for imgs, labels in loader:
        imgs, labels = imgs.to(CONFIG["device"]), labels.to(CONFIG["device"])
        with torch.amp.autocast(CONFIG["device"]):
            out = model(imgs)
            loss = F.cross_entropy(out, labels)
        total_loss += loss.item() * imgs.size(0)
        correct += (out.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def compute_optimizer_state_mb(optimizer: torch.optim.Optimizer) -> float:
    """
    Compute total optimizer state size in MB.
    This isolates the memory contribution of optimizer states (m, v, m_low, v_low, etc.).
    """
    total_bytes = 0
    for state in optimizer.state.values():
        if not isinstance(state, dict):
            continue
        for v in state.values():
            if torch.is_tensor(v):
                total_bytes += v.numel() * v.element_size()
    return total_bytes / (1024 ** 2)


def newton_schulz_orthogonalize(H: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """
    Standalone Newton–Schulz orthogonalization, mirroring the optimizer's method
    but NOT touching the optimizer code itself.
    """
    rows = H.shape[-2]
    X = H / math.sqrt(rows)
    for _ in range(iters):
        A = torch.matmul(X.transpose(-2, -1), X)
        X = 1.5 * X - 0.5 * torch.matmul(X, A)
    return X


def compute_ortho_stats(
    ratios: List[int],
    block_size: int,
    ortho_iters: int,
    device: str,
    num_blocks: int = 4,
) -> pd.DataFrame:
    """
    Offline orthogonality error diagnostics for Newton–Schulz.
    Not tied to actual optimizer state; just uses random H.
    """
    records = []
    for r in ratios:
        rank = max(1, block_size // r)
        H = torch.randn(num_blocks, block_size, rank, device=device, dtype=torch.float32)
        Q = newton_schulz_orthogonalize(H, iters=ortho_iters)
        # Compute average ||Q^T Q - I||_F / rank over blocks
        QtQ = torch.matmul(Q.transpose(-2, -1), Q)  # [B, rank, rank]
        I = torch.eye(rank, device=device, dtype=torch.float32).expand_as(QtQ)
        err = (QtQ - I).norm(dim=(-2, -1)).mean().item() / rank
        records.append({
            "compression_ratio": r,
            "rank": rank,
            "block_size": block_size,
            "ortho_iters": ortho_iters,
            "avg_ortho_error": err,
        })
    df = pd.DataFrame(records)
    save_path = os.path.join(CONFIG["results_dir"], "ortho_stats.csv")
    df.to_csv(save_path, index=False)
    print(f"🧪 Saved orthogonality stats to {save_path}")
    return df


def find_max_batch_size_for_optimizer(
    optimizer_type: str,
    hyperparams: Dict[str, Any],
    base_bs: int,
    max_bs: int,
) -> Optional[int]:
    """
    Find the maximum batch size that fits in GPU memory for a *single* forward+backward+step.

    This is an approximate "hardware capacity" metric to support the memory-efficiency claim.
    Uses random data; does not alter main training runs.
    """
    device = CONFIG["device"]
    if device == "cpu" or not torch.cuda.is_available():
        print(f"⚠️ Skipping batch size search for {optimizer_type} (no CUDA).")
        return None

    bs = max(8, base_bs // 2)  # start a bit lower, then grow
    best = None

    print(f"\n🔎 Searching max batch size for {optimizer_type} ...")

    while bs <= max_bs:
        try:
            torch.cuda.empty_cache()
            seed_everything(CONFIG["seed"])

            # Fresh model
            model = timm.create_model(CONFIG["model_name"], pretrained=True, num_classes=100)
            model.to(device)

            # Optimizer
            param_groups = get_param_groups(model, CONFIG["weight_decay"])

            if optimizer_type == "AdamW":
                optimizer = torch.optim.AdamW(param_groups, lr=CONFIG["lr"])
            elif optimizer_type == "8bit_AdamW" and HAS_BNB:
                optimizer = AdamW8bit(param_groups, lr=CONFIG["lr"])
            elif optimizer_type == "ProjectedAdamW":
                optimizer = ProjectedAdamW(
                    param_groups,
                    lr=CONFIG["lr"],
                    compression_ratio=hyperparams.get("compression_ratio", CONFIG["proj_compression"]),
                    block_size=hyperparams.get("block_size", CONFIG["proj_block_size"]),
                    ortho_iters=hyperparams.get("ortho_iters", CONFIG["proj_ortho_iters"]),
                )
            else:
                raise ValueError(f"Unknown optimizer type: {optimizer_type}")

            imgs = torch.randn(bs, 3, 224, 224, device=device)
            labels = torch.randint(0, 100, (bs,), device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device):
                logits = model(imgs)
                loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()

            best = bs
            print(f"  ✅ bs={bs} OK")
            bs *= 2

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"  💥 OOM at bs={bs}")
                torch.cuda.empty_cache()
                break
            else:
                raise

    if best is not None:
        print(f"🔚 Max batch size for {optimizer_type}: {best}")
    else:
        print(f"❌ No batch size found for {optimizer_type} (this is unusual).")
    return best


def run_experiment(
    exp_name: str,
    optimizer_type: str,
    hyperparams: Dict[str, Any],
    train_loader: DataLoader,
    test_loader: DataLoader,
) -> pd.DataFrame:
    """
    Unified Training Loop that tracks all Proposal Metrics:
    - Convergence (Loss/Acc per epoch)
    - Throughput (samples/sec)
    - Peak Memory
    - Wall-Clock Time
    - Optimizer state memory (MB)
    """
    print(f"\n{'='*70}")
    print(f"🚀 Experiment: {exp_name} | Opt: {optimizer_type}")
    print(f"   Params: {hyperparams}")
    print(f"{'='*70}")

    seed_everything(CONFIG["seed"])
    model = timm.create_model(CONFIG["model_name"], pretrained=True, num_classes=100)
    model.to(CONFIG["device"])

    param_groups = get_param_groups(model, CONFIG["weight_decay"])

    # Initialize Optimizer based on type
    if optimizer_type == "AdamW":
        optimizer = torch.optim.AdamW(param_groups, lr=CONFIG["lr"])
    elif optimizer_type == "8bit_AdamW" and HAS_BNB:
        optimizer = AdamW8bit(param_groups, lr=CONFIG["lr"])
    elif optimizer_type == "ProjectedAdamW":
        optimizer = ProjectedAdamW(
            param_groups,
            lr=CONFIG["lr"],
            compression_ratio=hyperparams.get("compression_ratio", CONFIG["proj_compression"]),
            block_size=hyperparams.get("block_size", CONFIG["proj_block_size"]),
            ortho_iters=hyperparams.get("ortho_iters", CONFIG["proj_ortho_iters"]),
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")

    scaler = torch.amp.GradScaler(CONFIG["device"])
    warmup = LinearLR(optimizer, start_factor=1e-4, end_factor=1.0, total_iters=CONFIG["warmup_epochs"])
    cosine = CosineAnnealingLR(optimizer, T_max=CONFIG["num_epochs"] - CONFIG["warmup_epochs"])
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[CONFIG["warmup_epochs"]])

    history = []
    total_start_time = time.time()
    opt_state_mb: Optional[float] = None  

    for epoch in range(1, CONFIG["num_epochs"] + 1):
        model.train()
        epoch_start = time.time()
        running_loss = 0.0
        processed = 0
        peak_mem = 0.0

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        pbar = tqdm(train_loader, desc=f"Ep {epoch}", leave=False)
        for imgs, labels in pbar:
            imgs, labels = imgs.to(CONFIG["device"]), labels.to(CONFIG["device"])

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(CONFIG["device"]):
                logits = model(imgs)
                loss = F.cross_entropy(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if opt_state_mb is None:
                opt_state_mb = compute_optimizer_state_mb(optimizer)

            running_loss += loss.item() * imgs.size(0)
            processed += imgs.size(0)

            if torch.cuda.is_available():
                current_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
                peak_mem = max(peak_mem, current_mem)

            pbar.set_postfix({"Loss": f"{running_loss/processed:.3f}", "Mem": f"{peak_mem:.0f}MB"})

        scheduler.step()
        epoch_time = time.time() - epoch_start
        throughput = processed / epoch_time

        val_loss, val_acc = evaluate(model, test_loader)

        print(
            f"Ep {epoch} | Time: {epoch_time:.1f}s | Speed: {throughput:.0f} img/s | "
            f"Mem: {peak_mem:.0f}MB | Train Loss: {running_loss/processed:.4f} | Val Acc: {val_acc*100:.2f}%"
        )

        history.append({
            "experiment": exp_name,
            "optimizer_type": optimizer_type,
            "epoch": epoch,
            "train_loss": running_loss / processed,
            "val_acc": val_acc,
            "val_loss": val_loss,
            "peak_mem_mb": peak_mem,
            "throughput": throughput,
            "epoch_time": epoch_time,
            "opt_state_mb": opt_state_mb if opt_state_mb is not None else float('nan'),
        })

    total_time = time.time() - total_start_time
    print(f"✅ Finished {exp_name}. Total Time: {total_time/60:.1f} min")

    return pd.DataFrame(history)


def plot_results(all_results: pd.DataFrame):
    """Generates Convergence Plots: Validation Accuracy & Training Loss."""
    plt.figure(figsize=(12, 5))

    # 1. Validation Accuracy
    plt.subplot(1, 2, 1)
    for exp in all_results['experiment'].unique():
        df = all_results[all_results['experiment'] == exp]
        plt.plot(df['epoch'], df['val_acc'], label=exp, marker='o')
    plt.title("Convergence: Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.legend()

    # 2. Training Loss
    plt.subplot(1, 2, 2)
    for exp in all_results['experiment'].unique():
        df = all_results[all_results['experiment'] == exp]
        plt.plot(df['epoch'], df['train_loss'], label=exp, linestyle='--')
    plt.title("Convergence: Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()

    save_path = f"{CONFIG['results_dir']}/convergence_plot.png"
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"📊 Plots saved to {save_path}")


def compute_threshold_epochs(
    all_results: pd.DataFrame,
    thresholds: List[float],
) -> pd.DataFrame:
    """
    For each experiment and accuracy threshold, compute the first epoch
    at which val_acc >= threshold. This implements the "iterations to threshold"
    convergence metric from the proposal.
    """
    records = []
    for exp in all_results["experiment"].unique():
        exp_df = all_results[all_results["experiment"] == exp]
        for thr in thresholds:
            crossed = exp_df[exp_df["val_acc"] >= thr]
            if len(crossed) == 0:
                epoch_to_thr = None
            else:
                epoch_to_thr = int(crossed.iloc[0]["epoch"])
            records.append({
                "experiment": exp,
                "threshold": thr,
                "epoch_to_threshold": epoch_to_thr,
            })
    df = pd.DataFrame(records)
    save_path = os.path.join(CONFIG["results_dir"], "threshold_epochs.csv")
    df.to_csv(save_path, index=False)
    print(f"📈 Saved threshold-epoch table to {save_path}")
    return df


# Main

if __name__ == "__main__":
    # Data Setup
    stats = ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    transform_train = T.Compose([
        T.Resize(224),
        T.RandomHorizontalFlip(),
        T.RandomCrop(224, padding=4),
        T.ToTensor(),
        T.Normalize(*stats),
    ])
    transform_test = T.Compose([
        T.Resize(224),
        T.ToTensor(),
        T.Normalize(*stats),
    ])

    train_ds = CIFAR100(root="data", train=True, download=True, transform=transform_train)
    test_ds = CIFAR100(root="data", train=False, download=True, transform=transform_test)

    train_loader = DataLoader(
        train_ds,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=CONFIG["num_workers"],
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=128,
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=True,
    )

    experiments: List[pd.DataFrame] = []

    # Orthogonality Diagnostics

    compression_ratios_for_ortho = [16, 32, 64]
    compute_ortho_stats(
        ratios=compression_ratios_for_ortho,
        block_size=CONFIG["proj_block_size"],
        ortho_iters=CONFIG["proj_ortho_iters"],
        device=CONFIG["device"],
    )

    # Baseline Experiments

    #Standard AdamW
    experiments.append(
        run_experiment("AdamW (Baseline)", "AdamW", {}, train_loader, test_loader)
    )

    #8-bit AdamW
    if HAS_BNB:
        experiments.append(
            run_experiment("AdamW-8bit", "8bit_AdamW", {}, train_loader, test_loader)
        )

    # Projected AdamW
    ratios = [16, 32, 64]

    for r in ratios:
        experiments.append(
            run_experiment(
                f"Projected-Ratio{r}",
                "ProjectedAdamW",
                {"compression_ratio": r, "block_size": CONFIG["proj_block_size"], "ortho_iters": CONFIG["proj_ortho_iters"]},
                train_loader,
                test_loader,
            )
        )

    # Result Saving
    final_df = pd.concat(experiments, ignore_index=True)
    final_path = f"{CONFIG['results_dir']}/full_experiment_data.csv"
    final_df.to_csv(final_path, index=False)
    print(f"\n💾 Saved full experiment data to {final_path}")

    # Plots
    plot_results(final_df)

    # Threshold-based Convergence Metrics
    thresholds = [0.70, 0.75, 0.80]
    thresh_df = compute_threshold_epochs(final_df, thresholds)

    # Batch Size Scaling (Hardware Capacity)
    bs_records = []

    # AdamW baseline
    max_bs_adamw = find_max_batch_size_for_optimizer(
        "AdamW", {}, base_bs=CONFIG["batch_size"], max_bs=CONFIG["max_bs_search"]
    )
    bs_records.append({
        "optimizer_type": "AdamW",
        "experiment": "AdamW (Baseline)",
        "max_batch_size": max_bs_adamw,
    })

    # 8-bit AdamW
    if HAS_BNB:
        max_bs_8bit = find_max_batch_size_for_optimizer(
            "8bit_AdamW", {}, base_bs=CONFIG["batch_size"], max_bs=CONFIG["max_bs_search"]
        )
        bs_records.append({
            "optimizer_type": "8bit_AdamW",
            "experiment": "AdamW-8bit",
            "max_batch_size": max_bs_8bit,
        })

    # Projected AdamW
    for r in ratios:
        max_bs_proj = find_max_batch_size_for_optimizer(
            "ProjectedAdamW",
            {"compression_ratio": r, "block_size": CONFIG["proj_block_size"], "ortho_iters": CONFIG["proj_ortho_iters"]},
            base_bs=CONFIG["batch_size"],
            max_bs=CONFIG["max_bs_search"],
        )
        bs_records.append({
            "optimizer_type": "ProjectedAdamW",
            "experiment": f"Projected-Ratio{r}",
            "compression_ratio": r,
            "max_batch_size": max_bs_proj,
        })

    bs_df = pd.DataFrame(bs_records)
    bs_path = os.path.join(CONFIG["results_dir"], "batch_size_capacity.csv")
    bs_df.to_csv(bs_path, index=False)
    print(f"📦 Saved batch size capacity table to {bs_path}")

    # Final Summary Table

    summary = final_df.groupby("experiment").last().reset_index()

    avg_throughput = (
        final_df.groupby("experiment")["throughput"]
        .mean()
        .reset_index()
        .rename(columns={"throughput": "throughput_avg"})
    )
    summary = pd.merge(summary, avg_throughput, on="experiment", how="left")

    cols = ["experiment", "val_acc", "peak_mem_mb", "opt_state_mb", "throughput_avg"]
    print("\n🏆 Final Experiment Summary (last epoch + avg throughput):")
    print(summary[cols].sort_values("val_acc", ascending=False))

    print("\n⏱️ Threshold convergence summary:")
    print(thresh_df.pivot(index="experiment", columns="threshold", values="epoch_to_threshold"))

    print("\n📦 Max batch size per optimizer configuration:")
    print(bs_df)

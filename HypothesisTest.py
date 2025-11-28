import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import timm
import torchvision.transforms as T
from torchvision.datasets import CIFAR100
import matplotlib.pyplot as plt
import numpy as np
import copy

from NSProjAdamWFinal import ProjectedAdamW

# Config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "vit_small_patch16_224"
BATCH_SIZE = 64
STEPS = 50  

def get_param_vector(model):
    """Returns a flat vector of all learnable parameters."""
    return torch.cat([p.view(-1) for p in model.parameters() if p.requires_grad])

def cosine_similarity(vec_a, vec_b):
    return F.cosine_similarity(vec_a.unsqueeze(0), vec_b.unsqueeze(0)).item()

def run_alignment_check():
    print(f"🔬 Starting Gradient Alignment Test...")
    
    stats = ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    transform = T.Compose([T.Resize(224), T.ToTensor(), T.Normalize(*stats)])
    ds = CIFAR100(root="data", train=True, download=True, transform=transform)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
    
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=100).to(DEVICE)
    
    params_base = [p.clone().detach().requires_grad_(True) for p in model.parameters()]
    params_16   = [p.clone().detach().requires_grad_(True) for p in model.parameters()]
    params_32   = [p.clone().detach().requires_grad_(True) for p in model.parameters()] 
    
    # Helper to load state from model to copies
    def sync_params(source_model, target_params):
        with torch.no_grad():
            for src, tgt in zip(source_model.parameters(), target_params):
                tgt.data.copy_(src.data)
                if src.grad is not None:
                    if tgt.grad is None:
                        tgt.grad = torch.zeros_like(tgt)
                    tgt.grad.copy_(src.grad)

    opt_base = torch.optim.AdamW(params_base, lr=1e-3)
    
    opt_16 = ProjectedAdamW(params_16, lr=1e-3, compression_ratio=16, 
                            block_size=256, use_projection=True)
    
    opt_32 = ProjectedAdamW(params_32, lr=1e-3, compression_ratio=32, 
                            block_size=256, use_projection=True)

    similarities_16 = []
    similarities_32 = []
    
    iterator = iter(loader)
    
    for step in range(STEPS):
        try:
            imgs, labels = next(iterator)
        except StopIteration:
            break
            
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        
        # Get True Gradient on Main Model
        model.zero_grad()
        output = model(imgs)
        loss = F.cross_entropy(output, labels)
        loss.backward()
        
        # Sync Gradients to shadow params
        sync_params(model, params_base)
        sync_params(model, params_16)
        sync_params(model, params_32)
        
        # Step Optimizers
        
        # Base Step
        old_base = torch.cat([p.data.view(-1) for p in params_base]).clone()
        opt_base.step()
        new_base = torch.cat([p.data.view(-1) for p in params_base])
        delta_base = new_base - old_base
        
        # Ratio 16 Step
        old_16 = torch.cat([p.data.view(-1) for p in params_16]).clone()
        opt_16.step()
        new_16 = torch.cat([p.data.view(-1) for p in params_16])
        delta_16 = new_16 - old_16
        
        # Ratio 32 Step
        old_32 = torch.cat([p.data.view(-1) for p in params_32]).clone()
        opt_32.step()
        new_32 = torch.cat([p.data.view(-1) for p in params_32])
        delta_32 = new_32 - old_32
        
        # Calculate Similarity
        sim_16 = cosine_similarity(delta_base, delta_16)
        sim_32 = cosine_similarity(delta_base, delta_32)
        
        similarities_16.append(sim_16)
        similarities_32.append(sim_32)
        
        print(f"Step {step}: Sim-16={sim_16:.4f} | Sim-32={sim_32:.4f}")
        
        with torch.no_grad():
            for p, p_base in zip(model.parameters(), params_base):
                p.data.copy_(p_base.data)
                
    return similarities_16, similarities_32

# Run
sim_16, sim_32 = run_alignment_check()

# Plot
plt.figure(figsize=(8, 5))
plt.plot(sim_16, label=f"Ratio 16 (Rank 16) - Mean: {np.mean(sim_16):.4f}", alpha=0.7)
plt.plot(sim_32, label=f"Ratio 32 (Rank 8) - Mean: {np.mean(sim_32):.4f}", linewidth=2)
plt.axhline(1.0, color='gray', linestyle='--')
plt.title("Cosine Similarity to Full-Rank AdamW Update")
plt.xlabel("Step")
plt.ylabel("Cosine Similarity")
plt.legend()
plt.savefig("results_final/gradient_alignment.png")
print("✅ Alignment plot saved.")
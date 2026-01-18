import torch
import sys
import os
sys.path.append(os.getcwd())
from baselines.common.pinn_utils import PhysicsLoss

def test():
    device = "cpu"
    loss_fn = PhysicsLoss(device)
    
    B, H, W = 2, 64, 64
    pred_R = torch.ones(B, 1) * 5.0 # R=5m
    images = torch.rand(B, 3, H, W)
    wavelengths = torch.ones(B, 1) * 550e-9
    n_index = torch.ones(B, 1) * 1.5
    
    # Test call
    loss = loss_fn(pred_R, images, wavelengths, refractive_index=n_index)
    print(f"Loss computed: {loss.item()}")
    assert not torch.isnan(loss)
    print("Test Passed!")

if __name__ == "__main__":
    test()

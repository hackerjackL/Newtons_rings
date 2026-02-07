import torch
import torch.nn as nn
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), ".")))
from baselines.common.dl_utils import create_model

def test_dl_io():
    print("🚀 Starting Mini DL Logic Test...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Test cases: (model_name, use_physics)
    test_cases = [
        ("resnet18", True),
        ("resnet18", False),
        ("vit_b_16", True),
        ("vit_b_16", False)
    ]
    
    batch_size = 4
    dummy_img = torch.randn(batch_size, 3, 448, 448).to(device)
    dummy_physics = torch.randn(batch_size, 2).to(device)
    
    for model_name, use_physics in test_cases:
        print(f"\n--- Testing Model: {model_name} | Physics: {use_physics} ---")
        
        # 1. Create Model
        model = create_model(model_name, pretrained=False, in_channels=3, use_physics=use_physics).to(device)
        
        # 2. Forward Pass
        try:
            if use_physics:
                out, pred_wave = model(dummy_img, dummy_physics)
            else:
                out, pred_wave = model(dummy_img)
            
            print(f"✅ Success! Radius Output Shape: {out.shape}, Wave Output Shape: {pred_wave.shape}")
            
            # 3. Dummy Backward Pass (Check gradient flow)
            loss = out.mean() + pred_wave.mean()
            loss.backward()
            print("✅ Gradient flow check passed.")
            
        except Exception as e:
            print(f"❌ FAILED! Error: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    test_dl_io()

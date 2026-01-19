
import torch
import torch.nn as nn
from torchvision import models

class PhysicsConditionedModel(nn.Module):
    """
    A generic wrapper that conditions any standard backbone on physics parameters.
    Uses a lightweight Adapter Layer (1x1 Conv) to fuse input image and physics map
    before feeding into the standard backbone.
    
    This approach is architecture-agnostic and robust for ResNet, Swin, ViT, etc.
    """
    def __init__(self, model_name, pretrained=True, in_channels=3, physics_dim=2, output_dim=1):
        super().__init__()
        
        # 1. Adapter Layer
        # Maps (Image Channels + Physics Channels) -> 3 Channels
        # This allows us to use standard pretrained backbones without modifying their internal structure (which is fragile for Swin/ViT).
        self.adapter = nn.Sequential(
            nn.Conv2d(in_channels + physics_dim, 3, kernel_size=1, bias=False),
            nn.BatchNorm2d(3),
            nn.ReLU(inplace=True)
        )
        
        # Initialize adapter to be close to identity for the image part
        # so training starts smoothly
        nn.init.dirac_(self.adapter[0].weight[:in_channels, :3]) # First 3 channels pass through
        nn.init.zeros_(self.adapter[0].weight[:, 3:]) # Physics channels start at 0 influence
        
        # 2. Base Model (Standard 3-channel input)
        # We always request in_channels=3 because the adapter converts everything to 3
        self.base_model = create_model(model_name, pretrained, in_channels=3, use_physics=False, output_dim=output_dim)

    def forward(self, x, p_map):
        # x: [B, C, H, W]
        # p_map: [B, P, H, W]
        combined_input = torch.cat([x, p_map], dim=1) # [B, C+P, H, W]
        adapted_input = self.adapter(combined_input)  # [B, 3, H, W]
        return self.base_model(adapted_input)

def create_model(model_name, pretrained=True, in_channels=3, use_physics=False, output_dim=1):
    """
    Factory function to create DL models.
    """
    if use_physics:
        return PhysicsConditionedModel(model_name, pretrained, in_channels, physics_dim=2, output_dim=output_dim)
    
    # Standard Weights
    weights_resnet = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    weights_eff = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    weights_mob = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    weights_vit = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
    weights_swin = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
    
    model = None
    
    if model_name == "resnet18":
        model = models.resnet18(weights=weights_resnet)
        model.fc = nn.Linear(model.fc.in_features, output_dim)
        
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights_eff)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, output_dim)
        
    elif model_name == "mobilenet_v3":
        model = models.mobilenet_v3_small(weights=weights_mob)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, output_dim)
        
    elif model_name == "vit_b_16":
        model = models.vit_b_16(weights=weights_vit)
        model.heads.head = nn.Linear(model.heads.head.in_features, output_dim)
        
    elif model_name == "swin_t":
        model = models.swin_t(weights=weights_swin)
        model.head = nn.Linear(model.head.in_features, output_dim)
        
    elif model_name == "mlp_mixer":
        # SimpleMLP is our custom lightweight baseline
        model = SimpleMLP(in_channels=3) # Always 3 here as handle_input_channels below handles the rest
        # But wait, SimpleMLP takes in_channels. 
        # If we are here (use_physics=False), we need to handle non-3 channels below.
        model = SimpleMLP(in_channels=3)
        
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Handle Input Channels (Greyscale / Raw) for non-physics mode
    # If in_channels != 3, we need to modify the first layer
    # For SimpleMLP, we just re-init it.
    if in_channels != 3:
        if model_name == "mlp_mixer":
             model = SimpleMLP(in_channels)
        elif "resnet" in model_name:
            old_conv = model.conv1
            new_conv = nn.Conv2d(in_channels, old_conv.out_channels, 
                                 kernel_size=old_conv.kernel_size, stride=old_conv.stride, 
                                 padding=old_conv.padding, bias=old_conv.bias is not None)
            if pretrained and in_channels == 1:
                with torch.no_grad():
                    new_conv.weight[:] = torch.mean(old_conv.weight, dim=1, keepdim=True)
            model.conv1 = new_conv
            
        elif "efficientnet" in model_name or "mobilenet" in model_name:
            first_conv_layer = model.features[0][0]
            new_conv = nn.Conv2d(in_channels, first_conv_layer.out_channels,
                                 kernel_size=first_conv_layer.kernel_size, stride=first_conv_layer.stride,
                                 padding=first_conv_layer.padding, bias=first_conv_layer.bias is not None)
            if pretrained and in_channels == 1:
                with torch.no_grad():
                    new_conv.weight[:] = torch.mean(first_conv_layer.weight, dim=1, keepdim=True)
            model.features[0][0] = new_conv
            
        elif "vit" in model_name:
            old_conv = model.conv_proj
            new_conv = nn.Conv2d(in_channels, old_conv.out_channels,
                                 kernel_size=old_conv.kernel_size, stride=old_conv.stride,
                                 padding=old_conv.padding, bias=old_conv.bias is not None)
            if pretrained and in_channels == 1:
                with torch.no_grad():
                    new_conv.weight[:] = torch.mean(old_conv.weight, dim=1, keepdim=True)
            model.conv_proj = new_conv
            
        elif "swin" in model_name:
            # Swin is hard to patch directly due to PatchMerger structure.
            # Best strategy: Adapter layer for Swin too if channels != 3
            # Or just warn. But for Gray/Raw, we really need it.
            # Let's use the same Adapter strategy for Swin 1-channel support.
            model = InputAdapterModel(model, in_channels)

    return model

class InputAdapterModel(nn.Module):
    """Adapts arbitrary input channels to 3 channels for models like Swin."""
    def __init__(self, base_model, in_channels):
        super().__init__()
        self.base_model = base_model
        self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1)
        # Init to replicate gray to RGB
        if in_channels == 1:
            with torch.no_grad():
                self.adapter.weight[:] = 1.0/3.0 
                
    def forward(self, x):
        return self.base_model(self.adapter(x))

class SimpleMLP(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=4), # 224 -> 56, 448 -> 112
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=4), # 56 -> 14, 112 -> 28
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((14, 14)), # Force 14x14 output regardless of input size
            nn.Flatten(),
            nn.Linear(64*14*14, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
    def forward(self, x):
        return self.features(x)

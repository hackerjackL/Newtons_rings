
import torch
import torch.nn as nn
from torchvision import models

class PhysicsInformedModel(nn.Module):
    def __init__(self, model_name, pretrained=True, in_channels=3, physics_dim=2, output_dim=1):
        super().__init__()
        # 1. Base Model
        self.base_model = create_model(model_name, pretrained, in_channels=in_channels, use_physics=False, output_dim=output_dim)
        
        # 2. Modify first layer to accommodate physics map
        # We need to find the first conv layer and replace it
        if "resnet" in model_name:
            old_conv = self.base_model.conv1
            new_conv = nn.Conv2d(in_channels + physics_dim, old_conv.out_channels, 
                                 kernel_size=old_conv.kernel_size, stride=old_conv.stride, 
                                 padding=old_conv.padding, bias=old_conv.bias is not None)
            self.base_model.conv1 = new_conv
        elif "efficientnet" in model_name or "mobilenet" in model_name:
            first_conv_layer = self.base_model.features[0][0]
            new_conv = nn.Conv2d(in_channels + physics_dim, first_conv_layer.out_channels,
                                 kernel_size=first_conv_layer.kernel_size, stride=first_conv_layer.stride,
                                 padding=first_conv_layer.padding, bias=first_conv_layer.bias is not None)
            self.base_model.features[0][0] = new_conv
        elif "vit" in model_name:
            old_conv = self.base_model.conv_proj
            new_conv = nn.Conv2d(in_channels + physics_dim, old_conv.out_channels,
                                 kernel_size=old_conv.kernel_size, stride=old_conv.stride)
            self.base_model.conv_proj = new_conv
        elif "swin" in model_name:
            # Swin first layer is Conv2d at features[0][0]
            old_conv = self.base_model.features[0][0]
            new_conv = nn.Conv2d(in_channels + physics_dim, old_conv.out_channels,
                                 kernel_size=old_conv.kernel_size, stride=old_conv.stride)
            self.base_model.features[0][0] = new_conv

    def forward(self, x, p_map):
        combined_input = torch.cat([x, p_map], dim=1)
        return self.base_model(combined_input)

def create_model(model_name, pretrained=True, in_channels=3, use_physics=False, output_dim=1):
    if use_physics:
        return PhysicsInformedModel(model_name, pretrained, in_channels, output_dim=output_dim)
    
    weights_resnet = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    weights_eff = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    weights_mob = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    weights_vit = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
    weights_swin = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
    
    if model_name == "resnet18":
        model = models.resnet18(weights=weights_resnet)
        model.fc = nn.Linear(model.fc.in_features, 1)
        
    elif model_name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
        
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights_eff)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        
    elif model_name == "mobilenet_v3":
        model = models.mobilenet_v3_small(weights=weights_mob)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 1)
        
    elif model_name == "vit_b_16":
        model = models.vit_b_16(weights=weights_vit)
        model.heads.head = nn.Linear(model.heads.head.in_features, 1)
        
    elif model_name == "swin_t":
        model = models.swin_t(weights=weights_swin)
        model.head = nn.Linear(model.head.in_features, 1)
        
    elif model_name == "mlp_mixer":
        model = SimpleMLP(in_channels)
        return model # SimpleMLP handles channels in init
        
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Handle Input Channels
    if in_channels != 3:
        if "resnet" in model_name:
            # ResNet: conv1 is (3, 64, 7, 7)
            old_conv = model.conv1
            new_conv = nn.Conv2d(in_channels, old_conv.out_channels, 
                                 kernel_size=old_conv.kernel_size, stride=old_conv.stride, 
                                 padding=old_conv.padding, bias=old_conv.bias is not None)
            
            # If pretrained, average weights?
            if pretrained and in_channels == 1:
                with torch.no_grad():
                    new_conv.weight[:] = torch.mean(old_conv.weight, dim=1, keepdim=True)
            
            model.conv1 = new_conv
            
        elif "efficientnet" in model_name or "mobilenet" in model_name:
            # EfficientNet/MobileNet: features[0][0] is usually the first conv
            first_conv_layer = model.features[0][0]
            new_conv = nn.Conv2d(in_channels, first_conv_layer.out_channels,
                                 kernel_size=first_conv_layer.kernel_size, stride=first_conv_layer.stride,
                                 padding=first_conv_layer.padding, bias=first_conv_layer.bias is not None)
            if pretrained and in_channels == 1:
                with torch.no_grad():
                    new_conv.weight[:] = torch.mean(first_conv_layer.weight, dim=1, keepdim=True)
            model.features[0][0] = new_conv
            
        elif "vit" in model_name:
            # ViT: conv_proj is (3, 768, 16, 16)
            old_conv = model.conv_proj
            new_conv = nn.Conv2d(in_channels, old_conv.out_channels,
                                 kernel_size=old_conv.kernel_size, stride=old_conv.stride,
                                 padding=old_conv.padding, bias=old_conv.bias is not None)
            if pretrained and in_channels == 1:
                with torch.no_grad():
                    new_conv.weight[:] = torch.mean(old_conv.weight, dim=1, keepdim=True)
            model.conv_proj = new_conv
            
        # Add logic for Swin if needed (Swin uses PatchEmbed, harder to hack)
        # For Swin, usually easier to repeat input channel
    
    return model

class SimpleMLP(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=4), # 224 -> 56
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=4), # 56 -> 14
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64*14*14, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
    def forward(self, x):
        return self.features(x)

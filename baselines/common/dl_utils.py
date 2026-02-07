import torch
import torch.nn as nn
from torchvision import models
import torch.nn.functional as F

class PhysicsFeatureFusionModel(nn.Module):
    """
    Academic Grade Physics-Informed DL Model.
    - Fuses physics parameters at the feature level (after GAP).
    - Includes Physics Dropout to prevent shortcut learning.
    - Supports Multi-Task Learning (MTL) for wavelength reconstruction.
    """
    def __init__(self, base_model, model_name, physics_dim=2, output_dim=1, physics_dropout_prob=0.2):
        super().__init__()
        self.base_model = base_model
        self.model_name = model_name
        self.physics_dim = physics_dim
        self.physics_dropout_prob = physics_dropout_prob
        
        # Identify the feature dimension before the final FC layer
        if "resnet" in model_name or "regnet" in model_name or "shufflenet" in model_name:
            self.feature_dim = base_model.fc.in_features
            base_model.fc = nn.Identity()
        elif "efficientnet" in model_name or "mnasnet" in model_name:
            self.feature_dim = base_model.classifier[1].in_features
            base_model.classifier[1] = nn.Identity()
        elif "mobilenet" in model_name:
            self.feature_dim = base_model.classifier[3].in_features
            base_model.classifier[3] = nn.Identity()
        elif "vit" in model_name:
            self.feature_dim = base_model.heads.head.in_features
            base_model.heads.head = nn.Identity()
        elif "swin" in model_name:
            self.feature_dim = base_model.head.in_features
            base_model.head = nn.Identity()
        elif "densenet" in model_name:
            self.feature_dim = base_model.classifier.in_features
            base_model.classifier = nn.Identity()
        elif "convnext" in model_name:
            self.feature_dim = base_model.classifier[2].in_features
            base_model.classifier[2] = nn.Identity()
        elif "squeezenet" in model_name:
            self.feature_dim = 512
            base_model.classifier[1] = nn.Identity()
        elif "mlp_mixer" in model_name:
            self.feature_dim = 256
            base_model.fc_out = nn.Identity()
        
        # Task 1: Main Regressor (Image Features + Physics Features) -> Radius
        self.regressor = nn.Sequential(
            nn.Linear(self.feature_dim + physics_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(512, output_dim)
        )
        
        # Task 2: Auxiliary Head (Image Features only) -> Wavelength Reconstruction
        # This forces the backbone to extract physics-related visual features.
        self.wavelength_head = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1) # Predict normalized wavelength
        )

    def forward(self, x, p_vec=None):
        # x: [B, C, H, W]
        # p_vec: [B, 2] (Normalized Wavelength, N_index)
        
        # Special handling for ViT resize
        if "vit" in self.model_name and (x.size(2) != 224 or x.size(3) != 224):
            x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
            
        features = self.base_model(x) # [B, feature_dim]
        features = torch.flatten(features, 1)
        
        # 1. Auxiliary Task: Wavelength reconstruction from image features
        pred_wave = self.wavelength_head(features)
        
        # 2. Main Task: Radius prediction
        if self.physics_dim > 0 and p_vec is not None:
            # Academic Trick: Physics Dropout to prevent shortcutting
            if self.training and self.physics_dropout_prob > 0:
                mask = (torch.rand(p_vec.size(0), 1, device=p_vec.device) > self.physics_dropout_prob).float()
                p_vec = p_vec * mask
            
            combined = torch.cat([features, p_vec], dim=1)
        else:
            # No physics input needed for the regressor head
            combined = features
            
        return self.regressor(combined), pred_wave

def create_model(model_name, pretrained=True, in_channels=3, use_physics=False, output_dim=1):
    """
    Factory function to create DL models with mandatory physics-informed wrapper.
    Always returns a model that outputs (radius, wavelength) for MTL.
    """
    # 1. Load standard backbone
    # ... (rest of backbone loading logic remains same)
    backbone = None
    
    if model_name == "resnet18":
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        if not use_physics: backbone.fc = nn.Linear(backbone.fc.in_features, output_dim)
        
    elif model_name == "resnet34":
        backbone = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        if not use_physics: backbone.fc = nn.Linear(backbone.fc.in_features, output_dim)
        
    elif model_name == "efficientnet_b0":
        backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        if not use_physics: backbone.classifier[1] = nn.Linear(backbone.classifier[1].in_features, output_dim)
        
    elif model_name == "mobilenet_v3":
        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        if not use_physics: backbone.classifier[3] = nn.Linear(backbone.classifier[3].in_features, output_dim)
        
    elif model_name == "shufflenet_v2":
        backbone = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None)
        if not use_physics: backbone.fc = nn.Linear(backbone.fc.in_features, output_dim)
        
    elif model_name == "mnasnet":
        backbone = models.mnasnet1_0(weights=models.MNASNet1_0_Weights.IMAGENET1K_V1 if pretrained else None)
        if not use_physics: backbone.classifier[1] = nn.Linear(backbone.classifier[1].in_features, output_dim)
        
    elif model_name == "squeezenet":
        backbone = models.squeezenet1_1(weights=models.SqueezeNet1_1_Weights.IMAGENET1K_V1 if pretrained else None)
        if not use_physics: backbone.classifier[1] = nn.Conv2d(512, output_dim, kernel_size=1)
        
    elif model_name == "densenet121":
        backbone = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        if not use_physics: backbone.classifier = nn.Linear(backbone.classifier.in_features, output_dim)
        
    elif model_name == "convnext_tiny":
        backbone = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        if not use_physics: backbone.classifier[2] = nn.Linear(backbone.classifier[2].in_features, output_dim)
        
    elif model_name == "regnet_y_400mf":
        backbone = models.regnet_y_400mf(weights=models.RegNet_Y_400MF_Weights.IMAGENET1K_V1 if pretrained else None)
        if not use_physics: backbone.fc = nn.Linear(backbone.fc.in_features, output_dim)
        
    elif model_name == "vit_b_16":
        backbone = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        if not use_physics: backbone.heads.head = nn.Linear(backbone.heads.head.in_features, output_dim)
        
    elif model_name == "swin_t":
        backbone = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None)
        if not use_physics: backbone.head = nn.Linear(backbone.head.in_features, output_dim)
        
    elif model_name == "mlp_mixer":
        backbone = SimpleMLP(in_channels=in_channels)
        if not use_physics: backbone.fc_out = nn.Linear(256, output_dim)
        
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # 2. Handle Input Channels (Greyscale / Raw)
    if in_channels != 3 and model_name != "mlp_mixer":
        if "resnet" in model_name:
            old_conv = backbone.conv1
            backbone.conv1 = nn.Conv2d(in_channels, old_conv.out_channels, 
                                     kernel_size=old_conv.kernel_size, stride=old_conv.stride, 
                                     padding=old_conv.padding, bias=old_conv.bias is not None)
        elif "regnet" in model_name:
            old_conv = backbone.stem[0]
            backbone.stem[0] = nn.Conv2d(in_channels, old_conv.out_channels, 
                                     kernel_size=old_conv.kernel_size, stride=old_conv.stride, 
                                     padding=old_conv.padding, bias=old_conv.bias is not None)
        elif "shufflenet" in model_name:
            old_conv = backbone.conv1[0]
            backbone.conv1[0] = nn.Conv2d(in_channels, old_conv.out_channels, 
                                     kernel_size=old_conv.kernel_size, stride=old_conv.stride, 
                                     padding=old_conv.padding, bias=old_conv.bias is not None)
        elif "efficientnet" in model_name or "mobilenet" in model_name:
            first_conv_layer = backbone.features[0][0]
            backbone.features[0][0] = nn.Conv2d(in_channels, first_conv_layer.out_channels,
                                             kernel_size=first_conv_layer.kernel_size, stride=first_conv_layer.stride,
                                             padding=first_conv_layer.padding, bias=first_conv_layer.bias is not None)
        elif "mnasnet" in model_name:
            old_conv = backbone.layers[0]
            backbone.layers[0] = nn.Conv2d(in_channels, old_conv.out_channels,
                                             kernel_size=old_conv.kernel_size, stride=old_conv.stride,
                                             padding=old_conv.padding, bias=old_conv.bias is not None)
        elif "vit" in model_name:
            old_conv = backbone.conv_proj
            backbone.conv_proj = nn.Conv2d(in_channels, old_conv.out_channels,
                                         kernel_size=old_conv.kernel_size, stride=old_conv.stride,
                                         padding=old_conv.padding, bias=old_conv.bias is not None)
        elif "swin" in model_name:
            # Swin uses a Conv2d as the first layer in features[0][0]
            old_proj = backbone.features[0][0]
            backbone.features[0][0] = nn.Conv2d(in_channels, old_proj.out_channels,
                                                   kernel_size=old_proj.kernel_size, stride=old_proj.stride,
                                                   padding=old_proj.padding, bias=old_proj.bias is not None)
        elif "densenet" in model_name:
            old_conv = backbone.features.conv0
            backbone.features.conv0 = nn.Conv2d(in_channels, old_conv.out_channels,
                                             kernel_size=old_conv.kernel_size, stride=old_conv.stride,
                                             padding=old_conv.padding, bias=old_conv.bias is not None)
        elif "convnext" in model_name:
            old_conv = backbone.features[0][0]
            backbone.features[0][0] = nn.Conv2d(in_channels, old_conv.out_channels,
                                             kernel_size=old_conv.kernel_size, stride=old_conv.stride,
                                             padding=old_conv.padding, bias=old_conv.bias is not None)
        elif "squeezenet" in model_name:
            old_conv = backbone.features[0]
            backbone.features[0] = nn.Conv2d(in_channels, old_conv.out_channels,
                                         kernel_size=old_conv.kernel_size, stride=old_conv.stride,
                                         padding=old_conv.padding, bias=old_conv.bias is not None)

    # 3. Always wrap with Physics/MTL Fusion Model
    # Even if use_physics is False, we keep the MTL head for wavelength reconstruction
    return PhysicsFeatureFusionModel(
        backbone, 
        model_name, 
        physics_dim=2 if use_physics else 0, 
        output_dim=output_dim
    )

class SimpleMLP(nn.Module):
    """Refactored SimpleMLP with explicit feature/output separation."""
    def __init__(self, in_channels=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=4), 
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 256),
            nn.ReLU(inplace=True)
        )
        self.fc_out = nn.Identity() # Placeholder for regression head
        
    def forward(self, x):
        feat = self.features(x)
        return self.fc_out(feat)

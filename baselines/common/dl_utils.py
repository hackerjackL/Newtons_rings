import torch
import torch.nn as nn
from torchvision import models
import torch.nn.functional as F

class PhysicsFeatureFusionModel(nn.Module):
    """
    Pure Visual Frequency Analysis Model for Newton's Rings.
    This model extracts visual features from the interference pattern and predicts
    the physical invariant xi. It does NOT take physical parameters as input,
    ensuring scale-invariance and robustness to camera parameter changes.
    """
    def __init__(self, base_model, model_name, output_dim=1, physics_recon_dim=3):
        super().__init__()
        self.base_model = base_model
        self.model_name = model_name
        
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
        
        # Main Regressor for physical invariant xi
        self.regressor = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(512, output_dim)
        )
        
        # Multi-task head for physics reconstruction (Regularization)
        # It helps the visual features capture physical properties like wavelength
        self.physics_head = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, physics_recon_dim)
        )

    def forward(self, x, p=None):
        # 1. Extract Visual Features
        if "vit" in self.model_name and (x.size(2) != 224 or x.size(3) != 224):
            x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)

        features = self.base_model(x)
        if len(features.shape) > 2:
            features = torch.flatten(features, 1)
            
        # 2. Main Prediction (Physical Invariant xi)
        xi_pred = self.regressor(features)
        
        # 3. Physics Reconstruction (for training regularization)
        p_recon = self.physics_head(features)
        
        return xi_pred, p_recon

def create_model(model_name, pretrained=True, in_channels=3, output_dim=1):
    """
    Factory function to create pure visual frequency analysis models.
    Physical parameter inputs are removed to ensure decoupling.
    """
    # 1. Load standard backbone
    backbone = None
    
    if model_name == "resnet18":
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    elif model_name == "resnet34":
        backbone = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
    elif model_name == "efficientnet_b0":
        backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    elif model_name == "mobilenet_v3":
        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    elif model_name == "shufflenet_v2":
        backbone = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None)
    elif model_name == "mnasnet":
        backbone = models.mnasnet1_0(weights=models.MNASNet1_0_Weights.IMAGENET1K_V1 if pretrained else None)
    elif model_name == "squeezenet":
        backbone = models.squeezenet1_1(weights=models.SqueezeNet1_1_Weights.IMAGENET1K_V1 if pretrained else None)
    elif model_name == "densenet121":
        backbone = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
    elif model_name == "convnext_tiny":
        backbone = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
    elif model_name == "regnet_y_400mf":
        backbone = models.regnet_y_400mf(weights=models.RegNet_Y_400MF_Weights.IMAGENET1K_V1 if pretrained else None)
    elif model_name == "vit_b_16":
        backbone = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
    elif model_name == "swin_t":
        backbone = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None)
    elif model_name == "mlp_mixer":
        backbone = SimpleMLP(in_channels=in_channels)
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
    return PhysicsFeatureFusionModel(
        backbone, 
        model_name, 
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

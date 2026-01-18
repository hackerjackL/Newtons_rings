
import os
import json
import glob
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image

class NewtonRingsDataset(Dataset):
    """
    Standard Dataset for Newton's Rings Benchmark.
    Supports both RGB and RAW (if available) loading.
    """
    def __init__(self, root_dir, split="train", mode="rgb", transform=None, domain_filter=None):
        """
        Args:
            root_dir (str): Path to 'runs/vis512_final_benchmark' (or similar).
            split (str): 'train', 'val', or 'test'.
            mode (str): 'rgb' or 'raw'.
            transform (callable, optional): PyTorch transforms.
            domain_filter (str, optional): If provided, only load this domain (e.g. 'industrial_sodium').
        """
        self.root_dir = root_dir
        self.split = split
        self.mode = mode.lower()
        self.transform = transform
        self.samples = []
        
        self._load_samples(domain_filter)

    def _load_samples(self, domain_filter):
        label_dir = os.path.join(self.root_dir, "labels")
        # Pattern matches {domain}_{split}.jsonl
        # e.g. industrial_sodium_train.jsonl
        pattern = f"*{self.split}*.jsonl"
        label_files = glob.glob(os.path.join(label_dir, pattern))
        
        if not label_files:
            print(f"[Warning] No label files found in {label_dir} with pattern {pattern}")
            return

        for lf in label_files:
            # Check domain filter
            domain_name = os.path.basename(lf).replace(f"_{self.split}.jsonl", "")
            if domain_filter and domain_name != domain_filter:
                continue
            
            # Decide which collection to look into based on domain
            # RGB Collection domains usually: industrial_sodium, scientific_red, scientific_blue, cheap_microscope
            # Gray Collection domains usually: precision_mono
            # We need to map domain to collection folder?
            # Actually, the JSONL 'image' field has the relative path like "rgb_collection/srgb/..." or "gray_collection/srgb/..."
            
            with open(lf, 'r') as f:
                for i, line in enumerate(f, 1):
                    try:
                        item = json.loads(line)
                        rel_path = item['image']
                        
                        # Adjust path for RAW if requested
                        # The jsonl usually points to srgb. 
                        # If mode is 'raw', we try to swap 'srgb' -> 'raw' in the path.
                        if self.mode == 'raw':
                            rel_path = rel_path.replace("/srgb/", "/raw/")
                            
                        full_path = os.path.join(self.root_dir, rel_path)
                        
                        # Verify existence
                        if not os.path.exists(full_path):
                            # It's possible raw doesn't exist even if requested
                            continue
                            
                        # Extract Target: Curvature Radius
                        target = float(item['sim_params']['curvature_radius_m'])
                        
                        # Extract Physics Params
                        sim_params = item.get('sim_params', {})
                        params_flat = item.get('params_flat', {})
                        wavelength = float(sim_params.get('wavelength_m', 550e-9))
                        n_index = float(sim_params.get('refractive_index', 1.0))
                        
                        # Calculate absolute center from relative offsets
                        # Default to image center (256, 256) for 512x512 images
                        dx = float(params_flat.get('center_dx_px', 0.0))
                        dy = float(params_flat.get('center_dy_px', 0.0))
                        center_x = 256.0 + dx
                        center_y = 256.0 + dy
                        
                        meta = {
                            'domain': domain_name,
                            'target_m': target,
                            'wavelength': wavelength,
                            'n_index': n_index,
                            'center_x': center_x,
                            'center_y': center_y,
                            'pixel_size': item.get('pixel_size_m', params_flat.get('pixel_size_m', 5.0e-6)),
                            'visibility': float(sim_params.get('visibility', 0.5)),
                            'read_noise_e': float(sim_params.get('read_noise_e', 5.0)),
                            'blur_sigma_px': float(sim_params.get('blur_sigma_px', 1.0)),
                        }
                        
                        self.samples.append((full_path, target, meta))
                    except Exception as e:
                        print(f"[Error] Failed to load sample at {lf}:{i}: {e}")
                        continue

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target, meta = self.samples[idx]
        
        # Load basic PIL image
        img_pil = Image.open(path)
        
        if self.mode == 'rgb':
            img = img_pil.convert("RGB")
        elif self.mode == 'gray':
            img = img_pil.convert("L")
        elif self.mode == 'linear_rgb':
            # RGB -> Float -> Inverse Gamma
            img = img_pil.convert("RGB")
            # Transform happens later, but we need to signal that it's linear
            # Actually, standard transforms.ToTensor() gives [0,1]. 
            # We can apply linearization in transform.
        elif self.mode == 'linear_gray':
            img = img_pil.convert("L")
        elif self.mode == 'raw':
             # Real RAW (if exists)
             # If it's 16-bit grayscale, return it as is (or as float32)
             # OpenCV and other tools can handle it.
             img = np.array(img_pil)
        else:
            raise ValueError(f"Unknown mode {self.mode}")
            
        if self.transform:
            img = self.transform(img)
            
        # Normalize target R from [0.2, 1.0] to [0, 1]
        norm_target = (target - 0.2) / (1.0 - 0.2)
        return img, torch.tensor(norm_target, dtype=torch.float32), meta

def get_default_transforms(mode='rgb', size=448):
    from torchvision import transforms
    
    # Base transform structure
    t_list = []
    
    # If input is numpy (e.g. RAW), convert to Tensor first or handle carefully
    if 'raw' in mode:
        # RAW is numpy uint16. ToTensor() handles uint8/uint16/float32.
        # But wait, ToTensor() only scales uint16 if it's a PIL image.
        # For numpy uint16, it might just wrap it. 
        # Let's be explicit.
        t_list.append(transforms.Lambda(lambda x: torch.from_numpy(x.astype(np.float32) / 65535.0).unsqueeze(0)))
        t_list.append(transforms.CenterCrop(size))
    else:
        # Standard PIL path
        t_list.append(transforms.CenterCrop(size))
        t_list.append(transforms.ToTensor())
    
    # Linearization MUST happen before Normalization (to avoid negative values raising NaN in pow)
    if 'linear' in mode:
        t_list.append(transforms.Lambda(lambda x: torch.pow(x, 2.2)))
    
    if 'rgb' in mode:
        # For RGB, standard normalization usually applies to sRGB.
        # If linear_rgb, ImageNet mean/std (which are for sRGB) might be wrong?
        # But usually we just want to center data.
        # Let's use standard for sRGB, and 0.5 for Linear (since it's dark).
        if 'linear' in mode:
             # Linear data is usually darker. Mean is lower.
             t_list.append(transforms.Normalize([0.2, 0.2, 0.2], [0.2, 0.2, 0.2])) # Approx linear mean
        else:
             t_list.append(transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
             
    elif 'gray' in mode:
        if 'linear' in mode:
             t_list.append(transforms.Normalize([0.2], [0.2]))
        else:
             t_list.append(transforms.Normalize([0.5], [0.5]))
             
    elif 'raw' in mode:
        # RAW data is typically 1-channel (Bayer) but can be loaded as 16-bit.
        # ToTensor() handles uint16 by scaling to [0, 1] if input is numpy.
        # We need to make sure it's 3-channel if create_model expects 3.
        # Most DL models (EfficientNet, etc.) expect 3 channels.
        t_list.append(transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x))
        # RAW data is typically dark, similar to linear.
        t_list.append(transforms.Normalize([0.2, 0.2, 0.2], [0.2, 0.2, 0.2]))
        
    return transforms.Compose(t_list)

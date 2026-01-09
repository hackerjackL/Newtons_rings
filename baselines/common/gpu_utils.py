import torch
import numpy as np

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def to_tensor(data, device=None):
    if device is None:
        device = get_device()
    if isinstance(data, np.ndarray):
        return torch.from_numpy(data).to(device).float()
    elif isinstance(data, torch.Tensor):
        return data.to(device).float()
    elif isinstance(data, (list, tuple)):
        return torch.tensor(data, device=device).float()
    return data

def to_numpy(data):
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    if isinstance(data, np.ndarray):
        return data
    return np.array(data)

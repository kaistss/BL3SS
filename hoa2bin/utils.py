import torch
import numpy as np

def to_torch(arr, device, dtype=np.float32):
    """Convert numpy array to torch tensor on specified device."""
    return torch.from_numpy(arr.astype(dtype)).to(device)

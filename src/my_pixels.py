"""Local experiment hook (not part of SADL): change the uint8 frames on the GPU before the encoder.

SADL_PIXEL_MODE=none     unchanged
SADL_PIXEL_MODE=meansub  frame - dataset mean frame + 128 (removes the static background and walls)
SADL_PIXEL_MODE=randbg   white background pixels replaced by a natural image, one image per window
"""
import os

import numpy as np
import torch

MODE = os.environ.get('SADL_PIXEL_MODE', 'none')
_cache = {}


def _mean(device):
    if ('mean', device) not in _cache:
        m = np.load(os.environ['SADL_MEAN_FRAME'])                      # (H, W, 3) float32
        _cache['mean', device] = torch.from_numpy(m).permute(2, 0, 1).to(device)
    return _cache['mean', device]


def _bank(device):
    if ('bank', device) not in _cache:
        _cache['bank', device] = torch.load(os.environ['SADL_BG_BANK']).to(device)   # (N, 3, H, W) uint8
    return _cache['bank', device]


def transform(pixels, sample_id=None, mode=None):
    mode = mode or MODE
    if mode == 'none' or pixels.numel() == 0:
        return pixels
    if mode == 'meansub':
        return (pixels.float() - _mean(pixels.device) + 128).clamp_(0, 255).to(torch.uint8)
    if mode == 'randbg':
        bank = _bank(pixels.device)
        if sample_id is None:
            idx = torch.randint(0, len(bank), (pixels.shape[0],), device=pixels.device)
        else:
            idx = (sample_id.long() * 2654435761) % len(bank)
        bg = bank[idx].unsqueeze(1)                                     # same background for all frames
        white = (pixels >= 245).all(dim=-3, keepdim=True)
        return torch.where(white, bg, pixels)
    raise ValueError(mode)

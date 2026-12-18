"""Local experiment hook (not part of SADL): change the uint8 frames on the GPU before the encoder.

SADL_PIXEL_MODE=none     unchanged
SADL_PIXEL_MODE=meansub  frame - dataset mean frame + 128 (removes the static background and walls)
SADL_PIXEL_MODE=randbg   white background pixels replaced by a natural image, one image per window
SADL_PIXEL_MODE=randbgframe  as randbg, but an independently chosen image for every frame of a window
"""
import os

import numpy as np
import torch

MODE = os.environ.get('SADL_PIXEL_MODE', 'none')
RESAMPLE = os.environ.get('SADL_BG_RESAMPLE') == '1'   # new backgrounds for a window every time it is seen
RAMP = int(os.environ.get('SADL_BG_RAMP', 0))   # steps over which the images fade in from the original white background
MIXRAMP = int(os.environ.get('SADL_BG_MIXRAMP', 0))   # steps over which the share of clips with a natural background rises from 0 to 1 (the rest keep white)
_cache = {}
_calls = 0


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
    global _calls
    mode = mode or MODE
    _calls += 1
    salt = _calls if RESAMPLE else 0
    if mode == 'none' or pixels.numel() == 0:
        return pixels
    if mode == 'meansub':
        return (pixels.float() - _mean(pixels.device) + 128).clamp_(0, 255).to(torch.uint8)
    if mode == 'randbg':
        bank = _bank(pixels.device)
        if sample_id is None:
            idx = torch.randint(0, len(bank), (pixels.shape[0],), device=pixels.device)
        else:
            idx = (sample_id.long() * 2654435761 + salt * 7919) % len(bank)
        bg = bank[idx].unsqueeze(1)                                     # same background for all frames
        white = (pixels >= 245).all(dim=-3, keepdim=True)
        if RAMP and _calls < RAMP:
            a = _calls / RAMP
            bg = (pixels.float() * (1 - a) + bg.float() * a).to(torch.uint8)
        return torch.where(white, bg, pixels)
    if mode == 'randbgframe':
        bank = _bank(pixels.device)
        n, t = pixels.shape[:2]
        # splitmix-style hash, so the image of one frame says nothing about the image of the next
        key = sample_id.long()[:, None] * 64 + torch.arange(t, device=pixels.device)[None] + salt * 1000003
        for mult in (0x45D9F3B, 0x45D9F3B):
            key = (((key >> 16) ^ key) * mult) & 0xFFFFFFFF
        bg = bank[((key >> 16) ^ key) % len(bank)]                      # (N, T, 3, H, W)
        white = (pixels >= 245).all(dim=-3, keepdim=True)
        if RAMP and _calls < RAMP:                                      # one call per training step and rank
            a = _calls / RAMP
            bg = (pixels.float() * (1 - a) + bg.float() * a).to(torch.uint8)
        if MIXRAMP and _calls < MIXRAMP:                                # whole clips stay white; no blended images
            h = ((sample_id.long() * 2654435761) >> 8) % 1000          # fixed order in which clips switch
            natural = (h.float() / 1000 < _calls / MIXRAMP).view(-1, 1, 1, 1, 1)
            white = white & natural
        return torch.where(white, bg, pixels)
    raise ValueError(mode)

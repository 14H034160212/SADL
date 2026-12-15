"""Local experiment hook (not part of SADL): natural-image backgrounds during control evaluation.

SADL_EVAL_BG=/path/bank.pt  white pixels of `pixels` and `goal` are replaced by one image per environment, the same
image for the current frame and the goal frame, fixed for the whole episode. Unset: no change."""
import os
import numpy as np
import torch


def install(base_policy, seed=0):
    path = os.environ.get('SADL_EVAL_BG')
    if not path:
        return
    bank = torch.load(path).permute(0, 2, 3, 1).numpy()          # (N, H, W, 3) uint8
    order = np.random.default_rng(1000 + seed).permutation(len(bank))
    original = base_policy._prepare_info
    state = {'saved': False}

    def _prepare_info(self, info):
        info = dict(info)
        for key in ('pixels', 'goal'):
            x = np.asarray(info[key])                             # (env, time, H, W, 3)
            assert x.dtype == np.uint8 and x.ndim == 5 and x.shape[2:] == bank.shape[1:], (key, x.dtype, x.shape)
            # SADL_EVAL_BG_GOAL=different: the goal frame gets another image than the current frame
            shift = 250 if key == 'goal' and os.environ.get('SADL_EVAL_BG_GOAL') == 'different' else 0
            bg = bank[order[(np.arange(len(x)) + shift) % len(bank)]][:, None]
            info[key] = np.where((x >= 245).all(-1, keepdims=True), bg, x)
        if not state['saved']:
            state['saved'] = True
            print('EVAL_BG=' + path, {k: info[k].shape for k in ('pixels', 'goal')})
            np.savez(os.environ.get('SADL_EVAL_BG_DUMP', '/tmp/claude-1022/eval_bg_dump.npz'),
                     pixels=info['pixels'][:4, 0], goal=info['goal'][:4, 0])
        return original(self, info)

    base_policy._prepare_info = _prepare_info

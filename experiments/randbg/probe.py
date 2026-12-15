"""Probe trained encoders: f_H (SADL's collapse metric), effective rank of H, and a linear probe of the agent
position from H, on frames from held-out episodes. Usage: probe.py RUN_DIR [RUN_DIR ...] > results.jsonl"""
import json, os, sys
import hdf5plugin, h5py, numpy as np, torch
from omegaconf import OmegaConf
import hydra
ROOT = '/data/qbao775/sadl_verify'
sys.path[:0] = [f'{ROOT}/SADL/src', f'{ROOT}/SADL/src/model']
from my_pixels import transform
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
os.environ.setdefault('SADL_MEAN_FRAME', f'{ROOT}/indep/tworoom_mean.npy')

f = h5py.File(f'{ROOT}/hf/datasets/tworoom.h5', 'r')
off, ln = f['ep_offset'][:], f['ep_len'][:]
rng = np.random.default_rng(123)
def frames(episodes, n):
    eps = rng.choice(episodes, n)
    idx = np.unique([int(off[e] + rng.integers(0, ln[e])) for e in eps])
    return torch.from_numpy(np.stack([f['pixels'][i] for i in idx])).permute(0, 3, 1, 2), torch.from_numpy(f['pos_agent'][idx])
train_px, train_pos = frames(np.arange(0, 7000), 3000)
test_px, test_pos = frames(np.arange(8000, 10000), 1500)
gtest = torch.Generator().manual_seed(7)

def encode(enc, px, mode, bank=None):
    out = []
    for i in range(0, len(px), 250):
        x = px[i:i + 250].cuda()
        if mode == 'meansub':
            x = transform(x, mode='meansub')
        elif mode in ('randbg', 'randbgframe'):
            idx = torch.randint(0, len(bank), (len(x),), generator=gtest).cuda()
            white = (x >= 245).all(dim=1, keepdim=True); x = torch.where(white, bank[idx], x)
        x = (x.float() / 255 - MEAN.cuda()) / STD.cuda()
        with torch.no_grad():
            out.append(enc(x, interpolate_pos_encoding=True).last_hidden_state[:, 0].float().cpu())
    return torch.cat(out)

def f_h(h):
    return float(((h - h.mean(0)) ** 2).sum() / (h ** 2).sum())
def erank(h):
    s = torch.linalg.svdvals(h - h.mean(0)); p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()))
def probe_r2(htr, ytr, hte, yte, lam=1e-2):
    mu, sd = htr.mean(0), htr.std(0) + 1e-6
    a = (htr - mu) / sd; b = (hte - mu) / sd
    a = torch.cat([a, torch.ones(len(a), 1)], 1); b = torch.cat([b, torch.ones(len(b), 1)], 1)
    w = torch.linalg.solve(a.T @ a + lam * len(a) * torch.eye(a.shape[1]), a.T @ ytr.double().float())
    pred = b @ w
    return float(1 - ((pred - yte) ** 2).sum() / ((yte - yte.mean(0)) ** 2).sum())

bank_test = torch.load(f'{ROOT}/indep/bg_bank_test.pt').cuda()
for run in sys.argv[1:]:
    c = json.load(open(f'{run}/contract.json'))
    mode = c.get('pixel_mode', 'none')
    exp = f'{run}/exports/tworoom'
    cfg = OmegaConf.load(f'{exp}/config.yaml')
    model = hydra.utils.instantiate(cfg)
    model.load_state_dict(torch.load(f'{exp}/weights_epoch_1.pt', map_location='cpu'))
    enc = model.encoder.cuda().eval()
    res = dict(run=os.path.basename(run), mode=mode, sadl=c['sadl_weight'])
    htr, hte = encode(enc, train_px, mode, bank_test), encode(enc, test_px, mode, bank_test)
    res.update(f_H=f_h(hte), erank=erank(hte), probe_r2=probe_r2(htr, train_pos, hte, test_pos))
    if mode == 'none':   # background shift at test time only (unseen natural images)
        hte_bg = encode(enc, test_px, 'randbg', bank_test)
        res.update(f_H_bgshift=f_h(hte_bg), probe_r2_bgshift_sameprobe=probe_r2(htr, train_pos, hte_bg, test_pos))
    print(json.dumps(res), flush=True)

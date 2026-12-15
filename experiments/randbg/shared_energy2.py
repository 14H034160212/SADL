"""Sample-variation energy of the encoder output H at initialisation, built the way SADL builds it
(stable_pretraining.backbone.utils.vit_hf, tiny, patch 14, 224, random init), on two kinds of input."""
import hdf5plugin, h5py, numpy as np, torch, torchvision, torchvision.transforms as T
from stable_pretraining.backbone.utils import vit_hf
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
rng = np.random.default_rng(0)
f = h5py.File('./hf/datasets/tworoom.h5', 'r')
off, ln = f['ep_offset'][:], f['ep_len'][:]
eps = rng.choice(len(off), 256, replace=False)
idx = np.sort([int(off[e] + rng.integers(0, ln[e])) for e in eps])
tw = torch.from_numpy(np.stack([f['pixels'][i] for i in idx])).permute(0, 3, 1, 2).float() / 255
ds = torchvision.datasets.CIFAR10('cifar', train=False, download=False,
                                  transform=T.Compose([T.Resize(224), T.ToTensor()]))
cf = torch.stack([ds[i][0] for i in range(256)])
inputs = {'TwoRoom frames': ((tw - mean) / std).cuda(), 'CIFAR-10 images': ((cf - mean) / std).cuda()}
pix_var = {k: float(((v - v.mean(0, keepdim=True)) ** 2).sum() / (v ** 2).sum()) for k, v in inputs.items()}
def frac(h):
    return float(((h - h.mean(0, keepdim=True)) ** 2).sum() / (h ** 2).sum())
print('input pixels, sample-variation energy:', {k: f'{100*v:.2f}%' for k, v in pix_var.items()})
for seed in range(3):
    torch.manual_seed(seed)
    enc = vit_hf(size='tiny', patch_size=14, image_size=224, pretrained=False, use_mask_token=False).cuda().eval()
    row = []
    for name, x in inputs.items():
        with torch.no_grad():
            h = enc(x, interpolate_pos_encoding=True).last_hidden_state[:, 0]
        row.append(f'{name}: {100*frac(h):.4f}%')
    print(f'seed {seed}  H (CLS) sample-variation energy  ' + ' | '.join(row))

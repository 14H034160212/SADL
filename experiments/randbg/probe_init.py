import os, sys, json, torch
sys.argv = ['probe.py']
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'probe.py')).read().split("bank_test = torch.load")[0])
bank_test = torch.load(f'{ROOT}/indep/bg_bank_test.pt').cuda()
from stable_pretraining.backbone.utils import vit_hf
for seed in (3072, 3073, 3074):
    torch.manual_seed(seed)
    enc = vit_hf(size='tiny', patch_size=14, image_size=224, pretrained=False, use_mask_token=False).cuda().eval()
    for mode in ('none', 'randbg'):
        htr, hte = encode(enc, train_px, mode, bank_test), encode(enc, test_px, mode, bank_test)
        print(json.dumps(dict(run=f'INIT_S{seed}', mode=mode, f_H=f_h(hte), erank=erank(hte), probe_r2=probe_r2(htr, train_pos, hte, test_pos))), flush=True)

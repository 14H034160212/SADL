"""Control: can the same ViT-tiny read the agent position from random-background frames when trained to do so?"""
import os, sys, torch, numpy as np
sys.argv = ['probe.py']
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'probe.py')).read().split("bank_test = torch.load")[0])
from stable_pretraining.backbone.utils import vit_hf
tr_bank = torch.load(f'{ROOT}/indep/bg_bank_train.pt').cuda(); te_bank = torch.load(f'{ROOT}/indep/bg_bank_test.pt').cuda()
px, pos = frames(np.arange(0, 7000), 6900)
px = px.cuda(); mu, sd = pos.mean(0), pos.std(0); y = ((pos - mu) / sd).float().cuda()
def comp(x, bank):
    idx = torch.randint(0, len(bank), (len(x),)).cuda(); w = (x >= 245).all(1, keepdim=True)
    return (torch.where(w, bank[idx], x).float() / 255 - MEAN.cuda()) / STD.cuda()
torch.manual_seed(0)
enc = vit_hf(size='tiny', patch_size=14, image_size=224, pretrained=False, use_mask_token=False).cuda()
head = torch.nn.Linear(192, 2).cuda()
steps = 1867; opt = torch.optim.AdamW([*enc.parameters(), *head.parameters()], lr=5e-4, weight_decay=1e-3)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=steps, pct_start=0.05)
for s in range(steps):
    i = torch.randint(0, len(px), (256,)).cuda()
    with torch.autocast('cuda', torch.bfloat16):
        out = head(enc(comp(px[i], tr_bank), interpolate_pos_encoding=True).last_hidden_state[:, 0])
        loss = (out.float() - y[i]).pow(2).mean()
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt.step(); sch.step()
enc.eval(); pred = []
with torch.no_grad():
    for i in range(0, len(test_px), 250):
        pred.append(head(enc(comp(test_px[i:i+250].cuda(), te_bank), interpolate_pos_encoding=True).last_hidden_state[:, 0]).cpu())
p = torch.cat(pred) * sd + mu; yt = test_pos.float()
print('supervised ViT-tiny, random backgrounds, held-out episodes and unseen backgrounds: R2 = %.3f' % float(1 - ((p - yt) ** 2).sum() / ((yt - yt.mean(0)) ** 2).sum()), 'train loss %.4f' % loss.item())

"""What does the representation encode: the background image or the agent?
Crossed design: B unseen background images x F held-out frames.
 var_bg / var_frame / var_inter: share of the variance of H explained by the background, the frame (agent + target), both.
 bg_top1: background identified by nearest class mean (class means from half of the frames, tested on the other half).
 pos_r2: linear probe of the agent position; pos_r2_centred: the same after removing each background's mean vector
 (does position hide under the background?). Probes train on ~2,900 frames with half of the backgrounds, test on
 ~1,500 frames of other episodes with the other half."""
import json, os, sys
sys.argv, RUNS = sys.argv[:1], sys.argv[1:]
src = open('/data/qbao775/sadl_verify/indep/probe.py').read().split('bank_test = torch.load')[0]
exec(src)
bank = torch.load(f'{ROOT}/indep/bg_bank_test.pt')
g = torch.Generator().manual_seed(0); B, F = 100, 120
bgs = bank[torch.randperm(len(bank), generator=g)[:B]].cuda()
sel = torch.randperm(len(test_px), generator=g)[:F]; fr = test_px[sel].cuda(); pos = test_pos[sel].float()
white = (fr >= 245).all(dim=1, keepdim=True)
def enc_all(enc):
    H = []
    for b in range(B):
        x = torch.where(white, bgs[b:b + 1], fr)
        x = (x.float() / 255 - MEAN.cuda()) / STD.cuda()
        with torch.no_grad():
            H.append(enc(x, interpolate_pos_encoding=True).last_hidden_state[:, 0].float().cpu())
    return torch.stack(H)                                            # B, F, D
for run in RUNS:
    untrained = run.startswith('untrained:'); r = run.split(':')[-1]
    c = json.load(open(f'{r}/contract.json')); exp = f'{r}/exports/tworoom'
    torch.manual_seed(0); model = hydra.utils.instantiate(OmegaConf.load(f'{exp}/config.yaml'))
    if not untrained:
        model.load_state_dict(torch.load(f'{exp}/weights_epoch_1.pt', map_location='cpu'))
    H = enc_all(model.encoder.cuda().eval())
    m = H.mean((0, 1)); mb, mf = H.mean(1), H.mean(0); tot = ((H - m) ** 2).sum()
    vb = F * ((mb - m) ** 2).sum() / tot; vf = B * ((mf - m) ** 2).sum() / tot
    h2 = F // 2; b2 = B // 2; cm = H[:, :h2].mean(1); sd = H.reshape(-1, H.shape[-1]).std(0) + 1e-6
    d = torch.cdist((H[:, h2:] / sd).reshape(-1, H.shape[-1]), cm / sd)
    top1 = float((d.argmin(1) == torch.arange(B).repeat_interleave(F - h2)).float().mean())
    def enc_mix(px, lo, hi, seed):                                  # many frames, backgrounds lo..hi
        gi = torch.Generator().manual_seed(seed); k = torch.randint(lo, hi, (len(px),), generator=gi); out = []
        for i in range(0, len(px), 250):
            x = px[i:i + 250].cuda(); w = (x >= 245).all(dim=1, keepdim=True)
            x = torch.where(w, bgs[k[i:i + 250].cuda()], x); x = (x.float() / 255 - MEAN.cuda()) / STD.cuda()
            with torch.no_grad():
                out.append(model.encoder(x, interpolate_pos_encoding=True).last_hidden_state[:, 0].float().cpu())
        return torch.cat(out), k
    (xa, ka), (xb, kb) = enc_mix(train_px, 0, b2, 1), enc_mix(test_px, b2, B, 2)
    r2 = probe_r2(xa, train_pos, xb, test_pos); r2c = probe_r2(xa - mb[ka], train_pos, xb - mb[kb], test_pos)
    print(json.dumps(dict(run=('untrained' if untrained else os.path.basename(r)), objective=c.get('objective'), mode=c.get('pixel_mode'), sadl=c['sadl_weight'],
        var_bg=round(float(vb), 3), var_frame=round(float(vf), 3), var_inter=round(float(1 - vb - vf), 3), bg_top1=round(top1, 3),
        pos_r2=round(r2, 3), pos_r2_centred=round(r2c, 3))), flush=True)

# Does SADL help when the background varies?

Local experiments on TwoRoom with the LeWM objective (latent prediction only), not part of the SADL release.

- `exp_matrix.json`: 5 settings x 3 seeds, 2 GPUs x 128 windows (global batch 256 as in the release), 1 epoch.
  A none/no SADL, B none/SADL 0.01, C minus the mean frame/no SADL, D random natural backgrounds/no SADL,
  E random natural backgrounds/SADL.
- `src/my_pixels.py`: the input changes, applied to the uint8 frames on the GPU (`SADL_PIXEL_MODE`).
- `run_exp.sh`: training. `probe.py`: f_H, effective rank and a linear probe of the agent position on held-out episodes.
- `probe_init.py`: the same for untrained encoders. `supervised_randbg.py`: the same encoder trained with position labels.
- `probe_final.jsonl`, `probe_init.jsonl`, `planning_eval.txt`: results.

Set `SADL_EXP_ROOT` to a folder with `hf/datasets/tworoom.h5`, the mean frame and the CIFAR-10 background banks.

## INTACT and control with natural backgrounds

- `exp_matrix.json` F-H: the INTACT objective. F none/SADL 0.01, G random natural backgrounds/SADL 0.01, H random natural backgrounds/no SADL.
- `eval/my_eval_bg.py` (hook in `eval/protocol.py`): `SADL_EVAL_BG=bank.pt` puts one image per episode behind both the current and the goal frame.
- `ctrl_eval.sh`: control tests. `control_eval.jsonl`: success per run (`_bg` unseen images, `_trainbg` training images, `_white` original; `PUB` is the published checkpoint).
- `probe_fgh.jsonl`: probes. `actor_loss.jsonl`: the actor's local and goal NLL during training.

On this branch `evaluate.py --gpu` is required and restricted to our machine's allowed GPUs; change the choices for yours.

Run I (`randbgframe`): as G, but every frame of a clip gets its own random image. `ctrl_eval_i.sh` tests it; `_bgdiff` means
different images behind the current and the goal frame. It did not help after one epoch: about 29% success against 22% for random actions.

Runs K and L: G and I for five epochs (one seed), with `SADL_BG_RESAMPLE=1`. This overturns the one-epoch result: K reaches 99%
(24% when the goal frame has a different background), L reaches 100% in all three tests. `ctrl_eval_kl.sh`, `probe_kl.jsonl`.

## Five epochs, with and without SADL, 3 seeds

Success on unseen images, same image / different images / white, one value per seed (3072, 3073, 3074). Random actions: 22%.

| runs | background | SADL | same | different | white |
|---|---|---|---|---|---|
| O_S3072, K_S3073, K_S3074 | per clip | 0.01 | 98, 98, 97 | 39, 32, 29 | 97, 96, 98 |
| M | per clip | 0 | 98, 99, 98 | 40, 25, 29 | 98, 97, 98 |
| P_S3072, L_S3073, L_S3074 | per frame | 0.01 | 82, 100, 100 | 80, 100, 100 | 62, 100, 100 |
| N | per frame | 0 | 19, 64, 26 | 18, 63, 22 | 18, 57, 22 |

These twelve runs do not set `SADL_BG_RESAMPLE`. K_S3072 and L_S3072 (above) used `SADL_BG_RESAMPLE=1`, so O_S3072 and P_S3072 repeat
them without it. Scripts: `ctrl_eval_mnkl.sh`, `ctrl_eval_mn2.sh`, `ctrl_eval_op.sh`; probes: `probe_5epochs.jsonl`.

## LeWM (no actor), five epochs, 3 seeds

CEM planner, same columns as above. Random actions: 22%.

| runs | background | SADL | same | different | white |
|---|---|---|---|---|---|
| R | per clip | 0.01 | 28, 28, 30 | 29, 29, 31 | 21, 25, 38 |
| Q | per clip | 0 | 34, 31, 33 | 31, 28, 35 | 20, 30, 29 |
| T | per frame | 0.01 | 31, 86, 31 | 23, 86, 30 | 34, 87, 37 |
| S | per frame | 0 | 27, 33, 35 | 25, 21, 30 | 30, 25, 33 |

Only T_S3073 learned the agent's position. Script: `ctrl_eval_lewm5.sh`; probes: `probe_lewm5.jsonl`.

`bg_identity.py` splits the variance of the encoder output into background, frame and interaction (100 unseen images x 120 frames), and
repeats the position probe after removing each background's mean output. Results: `bg_identity.jsonl`. In the LeWM per-clip runs the
background explains 99.9-100% of the variance and the position can't be read. In the INTACT per-clip runs it explains about 97%, and
the position can be read from the rest (R2 0.98-0.99).

## LeWM, per-frame backgrounds with SADL: longer training, longer warmup, fade-in

Cells `EXPU` (20 epochs), `EXPW` (5 epochs, `warmup_fraction` 0.04 = 373 steps instead of 93) and `EXPV`
(5 epochs, backgrounds faded in linearly from the original white over the first 1,866 steps, `SADL_BG_RAMP=1866`
in `src/my_pixels.py`, default 0 = off; run with `run_exp_fadein.sh`). CEM success in %, 2 x 50 episodes per cell,
unseen backgrounds: same image behind current and goal frame / different images / white.

| cell | seeds | learned | CEM | probe R² |
|---|---|---|---|---|
| EXPT (5 ep, no change) | 3072, 3073, 3074 | 1 of 3 | 31/23/34, 86/86/87, 31/30/37 | −0.02, 0.97, −0.03 |
| EXPU (20 ep) | 3072, 3074 | 1 of 2 | 77/78/78, 34/29/31 | 0.99, −0.05 |
| EXPW (4x warmup) | 3072, 3074 | 0 of 2 | 31/34/41, 35/32/27 | −0.03, −0.01 |
| EXPV (fade-in) | 3072, 3073, 3074 | 3 of 3 | 80/81/82, 83/83/83, 83/83/83 | 0.97, 0.996, 0.98 |
| EXPX (easy clips first) | 3072, 3073, 3074 | 3 of 3 | 83/83/83, 80/80/80, 82/82/82 | 0.99, 0.99, 0.99 |
| EXPY (fade-in, one image per clip) | 3072, 3073, 3074 | 0 of 3 | 18/23/25, 27/26/19, 26/23/26 | −0.04, −0.04, −0.03 |

The fade-in runs leave the loss plateau after 350–450 steps. Results: `control_eval.jsonl`, `probe_lewm_longer_fadein_warmup.jsonl`.

`EXPX` blends nothing: over the first 1,866 steps whole clips switch from white to fully natural backgrounds
(`SADL_BG_MIXRAMP=1866`). `EXPY` is the fade-in (`SADL_BG_RAMP=1866`) with one image per clip (`pixel_mode` `randbg`). It ends with
a lower training loss (about 0.04) than the `EXPV` and `EXPX` runs that learned (about 0.05), but the position can't be read from the encoder.
Run both with `run_exp_curricula.sh` and these variables. Results: `control_eval.jsonl`, `probe_lewm_curricula.jsonl`.

## LeWM, one image per clip with SADL: two changed objectives

Both are off by default and live in `src/engine.py`. 5 epochs, `pixel_mode` `randbg`, no curriculum.

- `EXPZ`, `SADL_WITHIN_SIGREG=0.015`: an extra SIGReg term on the latents minus each clip's mean.
- `EXPR2`, `SADL_PRED_RELATIVE=1`: the prediction error divided by the within-clip variance of the latents.

| cell | seeds | CEM (same / different / white) | probe R² | effective rank |
|---|---|---|---|---|
| EXPR (no change) | 3072, 3073, 3074 | 28/29/21, 28/29/25, 30/31/38 | −0.05, −0.05, −0.05 | 132, 133, 132 |
| EXPZ | 3072, 3073, 3074 | 34/32/32, 47/30/52, 32/30/23 | −0.03, 0.51, −0.03 | 126, 82, 125 |
| EXPR2 | 3072, 3073, 3074 | 36/29/32, 24/29/25, 36/38/38 | 0.00, −0.01, 0.00 | 19, 35, 24 |

`EXPZ_S3073` left the loss plateau after about 3,600 of 9,332 steps and partly represents the agent; the other two `EXPZ` runs
stayed on it. Only one weight was tried. Run with `run_exp_curricula.sh` and the variable above.
Results: `control_eval.jsonl`, `probe_lewm_objectives.jsonl`.

### Fade-in plus the extra SIGReg term (`EXPZF`)

`SADL_BG_RAMP=1866 SADL_WITHIN_SIGREG=0.015`, one image per clip, otherwise as above. Controls: `EXPY` (fade-in only) and `EXPZ` (term only).

| cell | seeds | CEM (same / different / white) | probe R² | background share of the encoder variance |
|---|---|---|---|---|
| EXPZF | 3072, 3073, 3074 | 73/75/75, 77/76/77, 76/76/75 | 0.99, 0.99, 0.99 | 0.2%, 0.2%, 0.4% |

Background share from `bg_identity.py` (100 unseen backgrounds x 120 frames); `EXPR` is at 99.9%.
Prior work: SIGReg on temporally centred latents is from Liu et al., arXiv 2607.26924 (they replace the raw term, we add to it).
MotionJEPA (arXiv 2609.23881) and Chen et al. (arXiv 2611.06901) address backgrounds fixed within an episode without a curriculum.

### MotionJEPA's difference-image loss, no curriculum (`EXPMJ`, `EXPMJR`)

`SADL_DISREG="lambda_d,lambda_pred"` in `src/engine.py` (default off) adds DISReg from MotionJEPA (arXiv 2609.23881,
github.com/vivoTechResearch/motionjepa): a small encoder embeds the difference of consecutive frames, and an MLP predicts that
embedding from the two image latents. One image per clip, 5 epochs, batch 256, SADL on. This is a port into this code, not a run of
the official training script; preprocessing, predictor and SIGReg were checked against the official code.

The published weights are for batch 64, and the SIGReg statistic grows with the batch size. `EXPMJ` therefore divides both SIGReg weights
by 4 (`sigreg_weight` 0.0625, `SADL_DISREG=0.5,0.5`). `EXPMJR` uses them undivided (`sigreg_weight` 0.25, `SADL_DISREG=2,0.5`).

| cell | seeds | CEM (same / different / white) | probe R² | background share of the encoder variance | position R², background mean removed |
|---|---|---|---|---|---|
| EXPMJ | 3072, 3073, 3074 | 27/31/18, 67/41/69, 68/36/71 | 0.48, 0.69, 0.78 | 94.6%, 95.3%, 94.0% | 0.55, 0.71, 0.80 |
| EXPMJR | 3072, 3073, 3074 | 24/17/34, 39/42/35, 31/28/38 | 0.26, −0.04, −0.04 | 98.0%, 99.5%, 99.5% | 0.16, −0.36, −0.39 |

`EXPMJ` does represent the agent, but next to the background, so planning works only when the current and the goal frame share one.
The paper reports 99.6% on TwoRoom with wood textures; that setup was not reproduced here.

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

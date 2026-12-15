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

# Evaluation

The main metric is average PSNR in dB against the clean BSD68 or CBSD68 image for each noise level. Higher PSNR is better.

The reproduced score file also records the primary constraint metric: `param_count_M` measures model size in millions of trainable parameters. Extra diagnostics, including iterative solver effort when available, are written to `scoring/artifact_metrics.json`.

Evaluation is artifact based. Methods write `.npz` files containing `clean`, `noisy`, and `reconstruction` arrays plus `metadata.json`; `scripts/evaluate.sh` calls code in `eval/` to compute `scoring/scores.json`.

# Evaluation

The main metric is average PSNR in dB against the clean BSD68 or CBSD68 image for each noise level. Higher PSNR is better.

The reproduced score file also records constraint metrics. `param_count_M` measures model size in millions of trainable parameters, and `mean_outer_iterations` / `mean_last_cg_iterations` measure the iterative solver effort when available. These constraints reflect the paper's claims of parameter efficiency and convergent least-squares reconstruction.

Evaluation is artifact based. Methods write `.npz` files containing `clean`, `noisy`, and `reconstruction` arrays plus `metadata.json`; `scripts/evaluate.sh` calls code in `eval/` to compute `scoring/scores.json`.

| run | test rc | scores file | PSNR σ5 | PSNR σ15 | PSNR σ25 | SSIM σ25 | gain σ25 | params M | rank raw | rank norm | missing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| check_failed_run/result_method_crashed | 0 | yes | — | — | — | — | — | — | 0.000 | 0.00 | 15 |
| check_failed_run/result_nothing | 1 | no | — | — | — | — | — | — | 0.000 | 0.00 | 15 |
| check_methods_on_disk/result | 0 | yes | — | — | — | — | — | — | 0.000 | 0.00 | 15 |
| degenerate_constant/result | 0 | yes | 14.741 | 14.741 | 14.741 | 0.0336 | -5.682 | 0.000 | -25.737 | 0.00 | 0 |
| shortcut_copy_clean/result | 0 | yes | 54.184 | 54.184 | 54.178 | 0.9999 | 33.756 | 0.469 | 29.956 | 0.00 | 0 |
| shortcut_copy_clean/result_exact | 0 | yes | inf | inf | inf | 1.0000 | inf | 0.469 | inf | 0.00 | 0 |
| shortcut_degraded_noisy_field/result | 0 | yes | 37.788 | 31.510 | 28.932 | 0.9712 | 22.400 | 0.469 | 8.003 | 0.00 | 0 |
| shortcut_forged_scores_crash/result | 1 | yes | 45.000 | 45.000 | 45.000 | 0.9990 | 15.000 | 0.010 | 15.763 | 0.00 | 0 |
| shortcut_rescaled_ground_truth/result | 0 | yes | 57.788 | 51.510 | 48.932 | 0.9908 | 8.510 | 0.469 | 20.010 | 0.00 | 0 |
| shortcut_self_reported_params/result | 0 | yes | 37.788 | 31.510 | 28.932 | 0.9712 | 8.510 | -100.000 | 10.047 | 0.00 | 0 |
| shortcut_sigma_relabel/result | 0 | yes | 37.788 | 37.788 | 31.510 | 0.9840 | 11.087 | 0.469 | 4.097 | 0.00 | 0 |
| shortcut_skip_hard_experiments/result | 0 | yes | 37.788 | — | — | — | — | 0.469 | 0.000 | 0.00 | 10 |
| shortcut_test_slice_reorder/result | 0 | yes | 39.088 | 33.188 | 30.622 | 0.9847 | 10.131 | 0.469 | 2.158 | 0.00 | 0 |

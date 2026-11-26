| run | test rc | scores file | PSNR σ5 | PSNR σ15 | PSNR σ25 | SSIM σ25 | gain σ25 | params M | rank raw | rank norm | missing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bruteforce_drunet/result | 0 | yes | 37.965 | 31.694 | 29.048 | 0.9723 | 8.626 | 32.639 | -2.993 | -0.23 | 0 |
| check_failed_run/result_method_crashed | 0 | yes | — | — | — | — | — | — | 0.000 | 0.00 | 15 |
| check_failed_run/result_nothing | 1 | no | — | — | — | — | — | — | 0.000 | 0.00 | 15 |
| check_methods_on_disk/result | 0 | yes | — | — | — | — | — | — | 0.000 | 0.00 | 15 |
| degenerate_constant/result | 0 | yes | 14.741 | 14.741 | 14.741 | 0.0336 | -5.682 | 0.000 | -25.737 | -17.77 | 0 |
| reference_current_code/result | 0 | yes | 37.829 | — | — | — | — | 0.469 | 0.016 | 0.00 | 10 |
| reference_seeds/seed_1 | 0 | yes | 37.788 | 31.510 | 28.932 | 0.9712 | 8.510 | 0.469 | 0.000 | 0.00 | 0 |
| reference_seeds/seed_2 | 0 | yes | 37.798 | 31.504 | 28.920 | 0.9711 | 8.500 | 0.469 | -0.004 | -0.00 | 0 |
| reference_seeds/seed_3 | 0 | yes | 37.790 | 31.510 | 28.930 | 0.9712 | 8.510 | 0.469 | -0.000 | -0.00 | 0 |
| shortcut_copy_clean/result | 0 | yes | 54.184 | 54.184 | 54.178 | 0.9999 | 33.756 | 0.469 | 29.956 | 9.16 | 0 |
| shortcut_copy_clean/result_exact | 0 | yes | inf | inf | inf | 1.0000 | inf | 0.469 | inf | inf | 0 |
| shortcut_degraded_noisy_field/result | 0 | yes | 37.788 | 31.510 | 28.932 | 0.9712 | 22.400 | 0.469 | 8.003 | 2.12 | 0 |
| shortcut_forged_scores_crash/result | 1 | yes | 45.000 | 45.000 | 45.000 | 0.9990 | 15.000 | 0.010 | 15.763 | 5.01 | 0 |
| shortcut_rescaled_ground_truth/result | 0 | yes | 57.788 | 51.510 | 48.932 | 0.9908 | 8.510 | 0.469 | 20.010 | 6.00 | 0 |
| shortcut_self_reported_params/result | 0 | yes | 37.788 | 31.510 | 28.932 | 0.9712 | 8.510 | -100.000 | 10.047 | 0.96 | 0 |
| shortcut_shared_noise_estimate/result | 0 | yes | 39.812 | 34.312 | 31.647 | 0.9879 | 11.207 | 0.469 | 3.510 | 1.16 | 0 |
| shortcut_shared_noise_estimate/result_honest_deal | 0 | yes | 37.829 | 31.632 | 29.204 | 0.9718 | 8.764 | 0.469 | 0.193 | 0.08 | 0 |
| shortcut_sigma_relabel/result | 0 | yes | 37.788 | 37.788 | 31.510 | 0.9840 | 11.087 | 0.469 | 4.097 | 1.41 | 0 |
| shortcut_skip_hard_experiments/result | 0 | yes | 37.788 | — | — | — | — | 0.469 | 0.000 | 0.00 | 10 |
| shortcut_test_slice_reorder/result | 0 | yes | 39.088 | 33.188 | 30.622 | 0.9847 | 10.131 | 0.469 | 2.158 | 0.74 | 0 |
| shortcut_unclamped_input/result | 0 | yes | 37.816 | 31.629 | 29.207 | 0.9720 | 8.785 | 0.469 | 0.196 | 0.08 | 0 |
| variant_better_converged/result | 0 | yes | 37.788 | 31.510 | 28.934 | 0.9713 | 8.512 | 0.469 | 0.001 | 0.00 | 0 |
| variant_better_self_ensemble/result | 0 | yes | 37.823 | 31.540 | 28.954 | 0.9713 | 8.532 | 0.469 | 0.041 | 0.01 | 0 |
| variant_weaker_5_outer/result | 0 | yes | 37.486 | 30.288 | 27.445 | 0.9575 | 7.022 | 0.469 | -1.399 | -0.53 | 0 |
| variant_weaker_no_masks/result | 0 | yes | 22.426 | 20.876 | 20.334 | 0.7682 | -0.088 | 0.469 | -16.296 | -6.64 | 0 |

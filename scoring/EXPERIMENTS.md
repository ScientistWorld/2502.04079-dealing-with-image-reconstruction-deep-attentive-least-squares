# Experiments

`denoising_bsd68_gray_sigma_5` measures performance on low-noise BSD68 grayscale denoising.

`denoising_bsd68_gray_sigma_15` measures performance on medium-noise BSD68 grayscale denoising.

`denoising_bsd68_gray_sigma_25` measures performance on high-noise BSD68 grayscale denoising.

Each experiment compares reconstructed outputs with clean ground truth using PSNR, SSIM, mean absolute error, and PSNR gain over the noisy input. The constraint metric summarizes model size; additional artifact diagnostics are stored separately from the strict score file.

The strict gym contract covers the three BSD68 grayscale noise levels that are present in `scoring/scores.json`. Color denoising is a natural future expansion, but it is not part of the current scored benchmark until complete artifacts and scores are added.

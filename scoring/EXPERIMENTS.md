# Experiments

`denoising_bsd68_gray_sigma_5` measures performance on low-noise BSD68 grayscale denoising.

`denoising_bsd68_gray_sigma_15` measures performance on medium-noise BSD68 grayscale denoising.

`denoising_bsd68_gray_sigma_25` measures performance on high-noise BSD68 grayscale denoising.

`denoising_cbsd68_color_sigma_25` measures performance on high-noise CBSD68 color denoising.

Each experiment compares reconstructed outputs with clean ground truth using PSNR, SSIM, mean absolute error, and PSNR gain over the noisy input. The constraint metric summarizes model size; additional artifact diagnostics are stored separately from the strict score file.

The CBSD68 color experiment is included as the first expansion beyond the validated grayscale core.

# Experiments

`denoising_bsd68_gray_sigma_5` measures performance on low-noise BSD68 grayscale denoising.

`denoising_bsd68_gray_sigma_15` measures performance on medium-noise BSD68 grayscale denoising.

`denoising_bsd68_gray_sigma_25` measures performance on high-noise BSD68 grayscale denoising, where preserving structure while removing noise is more difficult.

Each experiment compares reconstructed outputs with clean ground truth using PSNR. The constraint metric summarizes model size; additional artifact diagnostics are stored separately from the strict score file.

# Experiments

`denoising_bsd68_gray_sigma_5` measures performance on low-noise BSD68 grayscale denoising.

`denoising_bsd68_gray_sigma_15` measures performance on medium-noise BSD68 grayscale denoising.

`denoising_bsd68_gray_sigma_25` measures performance on high-noise BSD68 grayscale denoising.

`denoising_cbsd68_color_sigma_5` measures performance on low-noise CBSD68 color denoising.

`denoising_cbsd68_color_sigma_15` measures performance on medium-noise CBSD68 color denoising.

`denoising_cbsd68_color_sigma_25` measures performance on high-noise CBSD68 color denoising, where preserving color structure under stronger noise is more difficult.

Each experiment compares reconstructed outputs with clean ground truth using PSNR. The constraint metric summarizes model size; additional artifact diagnostics are stored separately from the strict score file.

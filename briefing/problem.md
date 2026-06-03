# Problem Definition

Recover clean images from measurements corrupted by additive white Gaussian noise. The evaluation instances used here are BSD68 grayscale denoising and CBSD68 color denoising: each clean image is perturbed with Gaussian noise at standard deviations 5, 15, and 25 on the 0-255 image scale.

Inputs are noisy images in `[0, 1]`. A valid method must output one reconstructed image with the same shape and range for each input. The evaluator is method-agnostic and reads saved reconstruction artifacts, not method internals.

The central research question is whether an image reconstruction method can improve PSNR over the noisy input and simple smoothing while remaining a compact, convergent iterative reconstruction procedure.

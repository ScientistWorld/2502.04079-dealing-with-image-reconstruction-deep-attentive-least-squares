# Overview

DEALing with Image Reconstruction: Deep Attentive Least Squares introduces an interpretable learned reconstruction method built from iterative quadratic least-squares updates. It combines learned convolutional filters with spatial attention masks, then solves each update by conjugate gradients.

This workspace reproduces the core denoising result on BSD68 grayscale and CBSD68 color images using the official pretrained DEAL models, compares against simple baselines, and scores PSNR together with model-size and iteration constraints.

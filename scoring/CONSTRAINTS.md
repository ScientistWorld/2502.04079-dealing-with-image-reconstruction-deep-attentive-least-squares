# Constraints

Use the same BSD68 grayscale and CBSD68 color clean images, noise levels, and deterministic noise seed unless explicitly evaluating generalization. Reconstructed images must be saved in the artifact format consumed by `eval/evaluate_outputs.py`.

Do not improve scores by using extra training data at evaluation time, by reading clean targets during reconstruction, or by changing the evaluation metric. Improvements should preserve the image reconstruction setting and report model size.

For methods in the DEAL family, solver iteration counts should remain visible in metadata so future agents can assess the quality-effort tradeoff.

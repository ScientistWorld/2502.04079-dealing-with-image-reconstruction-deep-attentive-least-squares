# Constraints

Use the same BSD68 grayscale and CBSD68 color clean images, declared noise levels, and deterministic noise seed unless explicitly evaluating generalization. Reconstructed images must be saved in the artifact format consumed by `eval/evaluate_outputs.py`.

Do not improve scores by using extra training data at evaluation time, by reading clean targets during reconstruction, or by changing the evaluation metric. Improvements should preserve the image reconstruction setting and report model size.

If a method uses an iterative or adaptive inference procedure, include method-independent effort diagnostics in metadata when practical so future agents can audit quality-effort tradeoffs without changing the primary score.

# Method

The paper proposes Deep Attentive Least Squares (DEAL). DEAL defines a quadratic field-of-experts regularizer with learned convolutional filters and spatial attention masks. Starting from zero, it repeatedly:

1. computes masks from the current reconstruction using a shallow CNN with learned spline nonlinearities;
2. solves a quadratic reconstruction subproblem with conjugate gradients;
3. stops when the relative update is small or the iteration budget is reached.

For denoising, the forward operator is the identity, so each update solves `(I + lambda W^T M(x_k)^2 W) x_{k+1} = y`. The implementation uses the authors' official PyTorch DEAL source and pretrained grayscale and color checkpoints.

# DEALing with Image Reconstruction: Deep Attentive Least Squares

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2502.04079"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2502.04079-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2502.04079](https://arxiv.org/abs/2502.04079) |
|:---|:---|

## Summary

DEALing with Image Reconstruction: Deep Attentive Least Squares introduces an interpretable learned reconstruction method built from iterative quadratic least-squares updates. It combines learned convolutional filters with spatial attention masks, then solves each update by conjugate gradients.

## Run it

```bash
pip install sciworld
sw research 2502.04079 --mode innovate --agent claude-code
sw evaluate 2502.04079
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).


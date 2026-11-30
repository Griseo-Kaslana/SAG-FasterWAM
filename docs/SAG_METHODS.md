# SAG samplers in Faster-WAM

This repository implements the two alternatives in *Speculative Action
Generation for World Action Models*. Both accelerate action denoising by
verifying several draft states in one action DiT call. Neither requires an
auxiliary model or additional training.

| Paper method | Inference mode | Main implementation | LIBERO settings | RoboTwin settings |
| --- | --- | --- | --- | --- |
| SAG-Residual | `sag_residual` | `src/fasterwam/models/wan22/sag_residual.py` | `M=4`, `delta=0.05` | `M=8`, `delta=0.1` |
| SAG-Coupling | `sag_coupling` | `src/fasterwam/models/wan22/sag_coupling.py` | `M=4`, `lambda=0.1` | `M=4`, `lambda=0.1`, final-step `lambda=0.01` |

SAG-Residual drafts from a recent velocity prediction. The target action DiT
evaluates the draft predecessors together. A candidate is accepted when its
local Euler residual is at most `delta`; the first rejected candidate is
replaced with a target Euler update. This method approximates the original
deterministic Euler trajectory.

SAG-Coupling uses a stochastic target chain with Gaussian transitions. Its
draft velocity comes from a clean-action estimate held fixed within a window.
The target action DiT checks the draft transitions in one batch. On the first
rejection, reflection maximal coupling corrects the state. The correction
preserves the discrete stochastic target distribution, subject to the sampler's
assumptions; it does not claim to reproduce the original deterministic path.

The public parameters are `sag_residual_threshold`,
`sag_residual_window_size`, `sag_coupling_lambda`,
`sag_coupling_window_size`, and, for RoboTwin,
`sag_coupling_lambda_last_step`. Model outputs contain
`sag_residual_stats` or `sag_coupling_stats`.

For installation and evaluation entry points, see [SAG_RELEASE.md](SAG_RELEASE.md).
The paper and supplementary material provide the full algorithms and proofs.

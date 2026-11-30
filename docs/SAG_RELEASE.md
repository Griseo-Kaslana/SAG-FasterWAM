# SAG in Faster-WAM

SAG changes action sampling while retaining Faster-WAM's SparseActionDiT,
sparse conditioning layers, and cached future features. It uses the original
pretrained checkpoints without additional training.

## Usage

- [Installation](../README.md#1-installation): direct or separate server/client environments.
- [Pretrained checkpoints](../README.md#2-pretrained-checkpoints): Faster-WAM weights and normalization statistics.
- [Task evaluation](../README.md#3-task-performance-evaluation): LIBERO, LIBERO-Plus, and RoboTwin 2.0.
- [Latency evaluation](../README.md#4-inference-latency-evaluation): capture observations and measure model inference.
- [Training](../README.md#5-training): the upstream Faster-WAM training pipeline.

The `base` inference mode selects the original `one_pass_future_cache` path.
The upstream name `one_pass_future_cache` is also accepted for task evaluation.
Faster-WAM predicts 32 actions per chunk and executes 10 on LIBERO/LIBERO-Plus
or 28 on RoboTwin before replanning.

## Methods and ablations

See [SAG_METHODS.md](SAG_METHODS.md) for the sampler implementations and paper
defaults. SAG-Coupling uses FP32 sampler state. `sag_coupling_serial` provides
the corresponding serial stochastic reference.

The component-ablation settings remain available through the evaluation
configuration and model API:

| Ablation | Setting |
| --- | --- |
| Residual without screening | `sag_residual_disable_residual_screen=true` |
| Residual without Euler correction | `sag_residual_disable_euler_correction=true` |
| Coupling with a frozen velocity draft | `sag_coupling_draft_mode=frozen_velocity`, `sag_coupling_reuse_rejected_clean_action=false` |
| Coupling without reference reuse | `sag_coupling_reuse_rejected_clean_action=false` |

Paper settings and the six-task RoboTwin ablation subset are listed in
[sag_paper_experiment.yaml](../configs/sag_paper_experiment.yaml) and
[sag_paper_robotwin_tasks.yaml](../configs/sag_paper_robotwin_tasks.yaml).
These reference files do not replace the normal full-benchmark task lists.

Upstream attribution is recorded in [UPSTREAM_PROVENANCE.md](UPSTREAM_PROVENANCE.md).

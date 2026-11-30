# Installation Details

For installation commands, see [Installation](../README.md#1-installation). Activation and launch instructions are in [Task Performance Evaluation](../README.md#3-task-performance-evaluation).

## Environment Paths

`--env` accepts an absolute path or a path relative to the repository root. Without `--env`, the installer uses:

| Arguments | Default directory |
| --- | --- |
| `server` | `.venvs/server` |
| `direct libero` | `.venvs/libero` |
| `direct libero-plus` | `.venvs/libero-plus` |
| `direct robotwin` | `.venvs/robotwin` |
| `direct libero robotwin` | `.venvs/libero-robotwin` |
| `direct libero-plus robotwin` | `.venvs/libero-plus-robotwin` |
| `client libero` | `.venvs/libero-client` |
| `client libero-plus` | `.venvs/libero-plus-client` |
| `client robotwin` | `.venvs/robotwin-client` |

You can add benchmarks to an existing environment by reusing the same `--env` path. For example, after installing LIBERO with this installer, you can add RoboTwin to the same environment. The installer remembers LIBERO and installs dependencies compatible with both benchmarks.

For an environment without an installation record, such as one created manually, specify all benchmarks you need together (`libero robotwin`) so the installer can account for their dependencies.

## Dependencies

| Benchmark | Additional system dependencies |
| --- | --- |
| LIBERO-Plus | ImageMagick tools and libraries. On Ubuntu: `sudo apt install imagemagick libmagickwand-dev`. |
| RoboTwin 2.0 | A compatible CUDA toolkit (`nvcc`) and `g++` to build PyTorch3D and Curobo. |

## Troubleshooting

| Problem | Resolution |
| --- | --- |
| Environment mode or LIBERO package conflict | Use separate directories for direct, server, and client modes. LIBERO and LIBERO-Plus also require separate environments because both provide `libero`. |
| Existing simulator or extension source has a different revision | The installer preserves it and stops. Preserve any local changes, then use the revision specified in the installer. |
| No GPU visible when building RoboTwin extensions | Set `TORCH_CUDA_ARCH_LIST` to the architecture of the GPU that will run evaluation. |
| Extension compilation runs out of memory | Reduce build parallelism, for example with `export MAX_JOBS=2`, then rerun the installer. |

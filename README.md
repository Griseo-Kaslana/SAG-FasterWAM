# SAG-FasterWAM

Implementation of **Speculative Action Generation (SAG)** for [Faster-WAM](https://github.com/hustvl/FasterWAM).

[![Paper arXiv](https://img.shields.io/badge/Paper-arXiv-b31b1b)](https://arxiv.org/abs/2611.36009) [![Project Page](https://img.shields.io/badge/Project-Page-2563eb)](https://sag-wam.github.io/) [![SAG Main Repository](https://img.shields.io/badge/SAG-Main_Repository-24292f)](https://github.com/Griseo-Kaslana/SAG)

## Table of Contents

- [1. Installation](#1-installation)
- [2. Pretrained Checkpoints](#2-pretrained-checkpoints)
- [3. Task Performance Evaluation](#3-task-performance-evaluation)
- [4. Inference Latency Evaluation](#4-inference-latency-evaluation)
- [5. Training](#5-training)
- [6. Acknowledgements and License](#6-acknowledgements-and-license)
- [7. Citation](#7-citation)

## 1. Installation

We support two evaluation modes, each with a corresponding installation setup:

- **Direct:** The model and simulator run in the same process, using one environment containing both model and simulator dependencies.
- **Server–client:** The model runs on a server, while simulator clients send observations and receive actions. The server and clients use separate environments, allowing multiple clients to share one model instance.

Both modes support LIBERO, LIBERO-Plus, and RoboTwin 2.0.

We manage environments with [uv](https://docs.astral.sh/uv/), using Python 3.10 and PyTorch 2.7.1 with CUDA 12.8, following the original Faster-WAM configuration.

First, clone the repository:

```bash
git clone https://github.com/Griseo-Kaslana/SAG-FasterWAM.git
cd SAG-FasterWAM
```

### 1.1 Direct Setup

You can install multiple benchmarks in the same environment, for example LIBERO and RoboTwin:

```bash
# direct: select direct mode. For server–client mode, follow Server–Client Setup below.
# libero robotwin: benchmarks to install. Choose one or more from libero, libero-plus, robotwin.
# --env .venvs/direct: environment directory. Replace with your preferred path.
bash scripts/setup/install.sh direct libero robotwin --env .venvs/direct
```

LIBERO and LIBERO-Plus must use separate environments because both provide the `libero` package.

Alternatively, you can install each benchmark in a separate environment:

```bash
# LIBERO
bash scripts/setup/install.sh direct libero --env .venvs/libero

# LIBERO-Plus
bash scripts/setup/install.sh direct libero-plus --env .venvs/libero-plus

# RoboTwin 2.0
bash scripts/setup/install.sh direct robotwin --env .venvs/robotwin
```

### 1.2 Server–Client Setup

Install a model server environment and a separate client environment for each benchmark.

#### 1.2.1 Server Environment

```bash
bash scripts/setup/install.sh server --env .venvs/server
```

#### 1.2.2 Client Environment

```bash
# LIBERO
bash scripts/setup/install.sh client libero --env .venvs/libero-client

# LIBERO-Plus
bash scripts/setup/install.sh client libero-plus --env .venvs/libero-plus-client

# RoboTwin 2.0
bash scripts/setup/install.sh client robotwin --env .venvs/robotwin-client
```

The commands below use these separate environment paths. If you install benchmarks together, replace their activation lines with your shared environment, for example `source .venvs/direct/activate.sh`.

For more details, see the [installation guide](docs/INSTALLATION.md).

## 2. Pretrained Checkpoints

SAG uses the original [Faster-WAM checkpoints](https://huggingface.co/hustvl/FasterWAM) without additional training.

| Benchmark | Checkpoint |
| --- | --- |
| LIBERO / LIBERO-Plus | `libero/step_021700.pt` |
| RoboTwin 2.0 | `robotwin/step_029355.pt` |

Download the checkpoint and normalization statistics for your benchmark:

```bash
# LIBERO / LIBERO-Plus
uvx --from "huggingface-hub[cli]==0.29.2" huggingface-cli download hustvl/FasterWAM \
  libero/step_021700.pt \
  libero/dataset_stats.json \
  --local-dir ./checkpoints/fasterwam_release

# RoboTwin 2.0
uvx --from "huggingface-hub[cli]==0.29.2" huggingface-cli download hustvl/FasterWAM \
  robotwin/step_029355.pt \
  robotwin/dataset_stats.json \
  --local-dir ./checkpoints/fasterwam_release
```

### 2.1 Wan Components

Faster-WAM uses Wan's VAE to encode camera images and its text encoder and tokenizer to process task instructions. The commands below set `DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"` as the cache directory. Faster-WAM downloads any missing components there when evaluation or a model server starts.

## 3. Task Performance Evaluation

Set `METHOD` to one of the following:

| Method | Inference&nbsp;Mode | Description |
| --- | --- | --- |
| Base | `base` | Original Faster-WAM sampler. |
| [**SAG&#8209;Residual**](src/fasterwam/models/wan22/sag_residual.py) | `sag_residual` | Adapts speculative sampling to deterministic action denoising using a local residual criterion for acceptance and Euler updates for correction. |
| [**SAG&#8209;Coupling**](src/fasterwam/models/wan22/sag_coupling.py) | `sag_coupling` | Reformulates action denoising as a stochastic differential equation to enable probabilistic acceptance and uses reflection maximal coupling for correction. |

Base uses Faster-WAM's original future-cache inference path. Both SAG methods retain its sparse conditioning and cached future features.

See `FasterWAM.infer_action_one_pass_future_cache()` in [jointwam.py](src/fasterwam/models/wan22/jointwam.py) for the sampling implementation.

- **Direct evaluation:** Adjust the GPU count and workers per GPU in the commands below. More workers can speed up evaluation but use more GPU memory, as each worker loads its own model.
- **Server–client evaluation:**

  - **Automatic launch:** Starts the servers and clients on the same machine and stops the servers when evaluation finishes. `NUM_GPUS` sets the GPU count, with one model server per GPU. `CLIENTS_PER_GPU` sets the number of simulator clients per server.
  - **Manual launch:** Start the policy server first, then run the clients in a separate terminal. Use `CUDA_VISIBLE_DEVICES` to select the server GPU and `--workers` to set the number of parallel clients.

### 3.1 Sampling Settings

The defaults below apply to both task and latency evaluation.

<details>
<summary>Default parameters and overrides</summary>

| Parameter | Symbol | LIBERO / Plus | RoboTwin |
| --- | :---: | :---: | :---: |
| `num_inference_steps` | $K$ | 10 | 10 |
| `sigma_shift` | — | 5.0 | 5.0 |
| `sag_residual_window_size` | $M$ | 4 | 8 |
| `sag_residual_threshold` | $\delta$ | 0.05 | 0.1 |
| `sag_coupling_window_size` | $M$ | 4 | 4 |
| `sag_coupling_lambda` | $\lambda$ | 0.1 | 0.1 |
| `sag_coupling_lambda_last_step` | — | none | 0.01 |

Append parameters using the formats below. This example sets the SAG-Residual window to 8:

| Command | Append |
| --- | --- |
| LIBERO / LIBERO-Plus task evaluation | `++EVALUATION.sag_residual_window_size=8` |
| RoboTwin task evaluation | `--sag_residual_window_size 8` |
| Latency evaluation (`run`) | `--sag-residual-window-size 8` |

- For manual server–client evaluation, apply sampling parameters to the model server.
- To disable the final-step lambda override, use `null` in task evaluation or `none` in latency evaluation.
- Use a new output directory when changing settings.

</details>

### 3.2 LIBERO

By default, evaluation covers all four LIBERO suites, with 40 tasks and 50 trials per task. Change `SUITES` to evaluate a subset. `libero_10` corresponds to LIBERO-Long.

<details>
<summary>Direct evaluation</summary>

```bash
source .venvs/libero/activate.sh

METHOD=sag_residual
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"

SUITES='[libero_10,libero_goal,libero_spatial,libero_object]'  # All suites (default)
# Or: SUITES='[libero_spatial,libero_goal]'

# GPUs: MULTIRUN.num_gpus. Workers per GPU: MULTIRUN.max_tasks_per_gpu.
python experiments/libero/run_libero_manager.py \
  task=libero_fasterwam_2cam224_1e-4 \
  seed=42 \
  ckpt="$PWD/checkpoints/fasterwam_release/libero/step_021700.pt" \
  EVALUATION.dataset_stats_path="$PWD/checkpoints/fasterwam_release/libero/dataset_stats.json" \
  EVALUATION.action_infer_mode="$METHOD" \
  EVALUATION.output_dir="outputs/libero/direct/$METHOD" \
  EVALUATION.num_trials=50 \
  MULTIRUN.num_gpus=1 \
  MULTIRUN.max_tasks_per_gpu=1 \
  "MULTIRUN.task_suite_names=$SUITES"
```

</details>

<details>
<summary>Server–client: automatic launch (same machine)</summary>

```bash
source .venvs/libero-client/activate.sh

# Custom environments: update the activation path above, then edit and uncomment below.
# export SERVER_PYTHON="$PWD/.venvs/server/bin/python"
# export CLIENT_PYTHON="$PWD/.venvs/libero-client/bin/python"

METHOD=sag_residual
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"
SUITES='[libero_10,libero_goal,libero_spatial,libero_object]'  # All suites (default)
# Or: SUITES='[libero_spatial,libero_goal]'

CKPT_PATH="$PWD/checkpoints/fasterwam_release/libero/step_021700.pt" \
DATASET_STATS_PATH="$PWD/checkpoints/fasterwam_release/libero/dataset_stats.json" \
NUM_GPUS=1 CLIENTS_PER_GPU=2 \
bash scripts/eval_fasterwam_libero_server_client.sh \
  seed=42 \
  EVALUATION.action_infer_mode="$METHOD" \
  EVALUATION.output_dir="outputs/libero/server-client/$METHOD" \
  EVALUATION.num_trials=50 \
  "MULTIRUN.task_suite_names=$SUITES"
```

</details>

<details>
<summary>Server–client: manual launch</summary>

**Terminal 1 — Start the policy server:**

```bash
source .venvs/server/activate.sh

METHOD=sag_residual
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"
export SAG_RPC_AUTHKEY='replace-with-your-private-shared-key'

CUDA_VISIBLE_DEVICES=0 python experiments/libero/libero_model_server.py \
  --host 127.0.0.1 --port 8000 \
  --config-name sim_libero \
  task=libero_fasterwam_2cam224_1e-4 \
  seed=42 \
  ckpt="$PWD/checkpoints/fasterwam_release/libero/step_021700.pt" \
  EVALUATION.dataset_stats_path="$PWD/checkpoints/fasterwam_release/libero/dataset_stats.json" \
  EVALUATION.action_infer_mode="$METHOD"
```

**Terminal 2 — Run evaluation clients:**

```bash
source .venvs/libero-client/activate.sh
export SAG_RPC_AUTHKEY='replace-with-your-private-shared-key'

SUITES='[libero_10,libero_goal,libero_spatial,libero_object]'  # All suites (default)
# Or: SUITES='[libero_spatial,libero_goal]'

python experiments/libero/libero_remote_client.py \
  --benchmark libero \
  --host 127.0.0.1 --port 8000 \
  --workers 2 \
  EVALUATION.num_trials=50 \
  "MULTIRUN.task_suite_names=$SUITES"
```

</details>

<details>
<summary>Outputs</summary>

- `summary.csv`: Success rates for each suite and the overall average.
- `task_success_rates.csv`: Success rate and description for each task.
- `summary.json`: Detailed task and suite statistics, including trial counts, successes, and evaluation times.

</details>

### 3.3 LIBERO-Plus

By default, evaluation uses a 15% task subset with one trial per task.

<details>
<summary>Direct evaluation</summary>

```bash
source .venvs/libero-plus/activate.sh

METHOD=sag_residual
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"

# GPUs: NUM_GPUS. Workers per GPU: MULTIRUN.max_tasks_per_gpu.
CKPT_PATH="$PWD/checkpoints/fasterwam_release/libero/step_021700.pt" \
DATASET_STATS_PATH="$PWD/checkpoints/fasterwam_release/libero/dataset_stats.json" \
PYTHON_BIN="$VIRTUAL_ENV/bin/python" NUM_GPUS=1 \
bash scripts/eval_fasterwam_libero_plus.sh \
  seed=42 \
  EVALUATION.action_infer_mode="$METHOD" \
  EVALUATION.output_dir="outputs/libero-plus/direct/$METHOD" \
  EVALUATION.num_trials=1 \
  MULTIRUN.task_sample_ratio=0.15 \
  MULTIRUN.max_tasks_per_gpu=1
```

</details>

<details>
<summary>Server–client: automatic launch (same machine)</summary>

```bash
source .venvs/libero-plus-client/activate.sh

# Custom environments: update the activation path above, then edit and uncomment below.
# export SERVER_PYTHON="$PWD/.venvs/server/bin/python"
# export CLIENT_PYTHON="$PWD/.venvs/libero-plus-client/bin/python"

METHOD=sag_residual
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"

CKPT_PATH="$PWD/checkpoints/fasterwam_release/libero/step_021700.pt" \
DATASET_STATS_PATH="$PWD/checkpoints/fasterwam_release/libero/dataset_stats.json" \
NUM_GPUS=1 CLIENTS_PER_GPU=2 \
bash scripts/eval_fasterwam_libero_plus_server_client.sh \
  seed=42 \
  EVALUATION.action_infer_mode="$METHOD" \
  EVALUATION.output_dir="outputs/libero-plus/server-client/$METHOD" \
  MULTIRUN.task_sample_ratio=0.15 \
  EVALUATION.num_trials=1
```

</details>

<details>
<summary>Server–client: manual launch</summary>

**Terminal 1 — Start the policy server:**

```bash
source .venvs/server/activate.sh

METHOD=sag_residual
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"
export SAG_RPC_AUTHKEY='replace-with-your-private-shared-key'

CUDA_VISIBLE_DEVICES=0 python experiments/libero/libero_model_server.py \
  --host 127.0.0.1 --port 8000 \
  --config-name sim_libero_plus \
  task=libero_fasterwam_2cam224_1e-4 \
  seed=42 \
  ckpt="$PWD/checkpoints/fasterwam_release/libero/step_021700.pt" \
  EVALUATION.dataset_stats_path="$PWD/checkpoints/fasterwam_release/libero/dataset_stats.json" \
  EVALUATION.action_infer_mode="$METHOD"
```

**Terminal 2 — Run evaluation clients:**

```bash
source .venvs/libero-plus-client/activate.sh
export SAG_RPC_AUTHKEY='replace-with-your-private-shared-key'

python experiments/libero/libero_remote_client.py \
  --benchmark libero-plus \
  --host 127.0.0.1 --port 8000 \
  --workers 2 \
  MULTIRUN.task_sample_ratio=0.15 \
  EVALUATION.num_trials=1
```

</details>

<details>
<summary>Outputs</summary>

- `libero_plus_summary.csv`: Success rates and task counts for each perturbation category and overall.
- `libero_plus_summary.json`: Detailed category statistics and evaluation subset information.

</details>

### 3.4 RoboTwin 2.0

By default, evaluation covers all 50 tasks under `demo_clean` and `demo_randomized`, with 100 episodes per task and setting using `unseen` instructions.

The examples collect observations only when replanning. Set `--skip_get_obs_within_replan false` to collect them at every step.

<details>
<summary>Direct evaluation</summary>

```bash
source .venvs/robotwin/activate.sh

METHOD=sag_residual
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"

TASKS="all"  # Subset example: TASKS="adjust_bottle beat_block_hammer"
SETTINGS="demo_clean demo_randomized"  # Or: SETTINGS="demo_clean" or SETTINGS="demo_randomized"

# GPUs: --num-gpus. Workers per GPU: --max-tasks-per-gpu.
python experiments/robotwin/run_robotwin_benchmark.py \
  --mode direct --tasks $TASKS --settings $SETTINGS \
  --num-gpus 1 --max-tasks-per-gpu 1 \
  --episode-count 100 --output-dir "outputs/robotwin/direct/$METHOD" \
  -- --config experiments/robotwin/fasterwam_policy/deploy_policy.yml \
  --overrides \
  --ckpt_setting "$PWD/checkpoints/fasterwam_release/robotwin/step_029355.pt" \
  --dataset_stats_path "$PWD/checkpoints/fasterwam_release/robotwin/dataset_stats.json" \
  --action_infer_mode "$METHOD" \
  --seed 42 --instruction_type unseen \
  --skip_get_obs_within_replan true
```

</details>

<details>
<summary>Server–client: automatic launch (same machine)</summary>

```bash
source .venvs/robotwin-client/activate.sh

# Custom environments: update the activation path above, then edit and uncomment below.
# export SERVER_PYTHON="$PWD/.venvs/server/bin/python"
# export CLIENT_PYTHON="$PWD/.venvs/robotwin-client/bin/python"

METHOD=sag_residual
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"

TASKS="all"  # Subset example: TASKS="adjust_bottle beat_block_hammer"
SETTINGS="demo_clean demo_randomized"  # Or: SETTINGS="demo_clean" or SETTINGS="demo_randomized"

NUM_GPUS=1 CLIENTS_PER_GPU=2 SERVER_PORT=8000 \
CKPT_PATH="$PWD/checkpoints/fasterwam_release/robotwin/step_029355.pt" \
DATASET_STATS_PATH="$PWD/checkpoints/fasterwam_release/robotwin/dataset_stats.json" \
TASKS="$TASKS" SETTINGS="$SETTINGS" \
OUTPUT_DIR="$PWD/outputs/robotwin/server-client/$METHOD" \
EPISODE_COUNT=100 \
bash scripts/eval_fasterwam_robotwin_server_client.sh \
  --action_infer_mode "$METHOD" \
  --seed 42 --instruction_type unseen \
  --skip_get_obs_within_replan true
```

</details>

<details>
<summary>Server–client: manual launch</summary>

**Terminal 1 — Start the policy server:**

```bash
source .venvs/server/activate.sh

METHOD=sag_residual
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"

CUDA_VISIBLE_DEVICES=0 python experiments/robotwin/robotwin_model_server.py \
  --host 127.0.0.1 --port 8000 \
  -- --config experiments/robotwin/fasterwam_policy/deploy_policy.yml \
  --overrides \
  --ckpt_setting "$PWD/checkpoints/fasterwam_release/robotwin/step_029355.pt" \
  --dataset_stats_path "$PWD/checkpoints/fasterwam_release/robotwin/dataset_stats.json" \
  --action_infer_mode "$METHOD" --seed 42
```

**Terminal 2 — Run evaluation clients:**

```bash
source .venvs/robotwin-client/activate.sh

METHOD=sag_residual  # Match the server's method
TASKS="all"  # Subset example: TASKS="adjust_bottle beat_block_hammer"
SETTINGS="demo_clean demo_randomized"  # Or: SETTINGS="demo_clean" or SETTINGS="demo_randomized"
SERVER_HOST=127.0.0.1
SERVER_PORT=8000

python experiments/robotwin/run_robotwin_benchmark.py \
  --mode client --tasks $TASKS --settings $SETTINGS \
  --server-host "$SERVER_HOST" --server-port "$SERVER_PORT" \
  --workers 2 \
  --episode-count 100 --output-dir "outputs/robotwin/manual-client/$METHOD" \
  -- --config experiments/robotwin/fasterwam_policy/deploy_policy.yml \
  --overrides --action_infer_mode "$METHOD" \
  --seed 42 --instruction_type unseen \
  --skip_get_obs_within_replan true
```

</details>

<details>
<summary>Outputs and RoboTwin notes</summary>

- `summary.csv`: Per-task and per-setting success rates and `successes/valid` counts.
- `summary.json`: Clean and Randomized summaries, including task-average and pooled rates.
- `episodes.jsonl`: Per-episode seeds, status, outcomes, action counts, and elapsed time.

**Seed preparation:** Scenes are screened using RoboTwin's expert and initialization checks. Seed lists are cached in `outputs/robotwin/seeds/` by task, setting, random seed, instruction type, and episode count. With the same evaluation settings, cached seed/instruction lists are automatically reused across methods and modes.

**Metrics:** Initialization failures are retried up to 3 extra times (with cache clearing). Persistent failures are logged as `env_failed` and excluded from success rates, while normal rollout failures count toward the denominator. Partial runs still report the rate and ratio (for example, `61.22% (60/98)`), or `0/0` with an empty rate when no valid episodes finish.

**Comparison:** When comparing methods, check `episodes.jsonl` to confirm matching valid seeds and episode indices.

**Hangs & resuming:** SAPIEN/TOPP may occasionally hang. After 600 seconds without a new episode record, we automatically restart the worker and retry unfinished episodes, up to 3 restarts per worker. Completed results are preserved. Timeouts are logged separately and excluded from success rates. If the restart limit is reached, rerun the same command to resume.

</details>

## 4. Inference Latency Evaluation

We evaluate the action generation and overall inference latency of Base, SAG-Residual, and SAG-Coupling using the same saved observations. Action latency is measured from action noise initialization to the output action chunk. Overall latency is measured from prepared inputs to the same output.

### 4.1 Evaluation Setup

The examples below use Direct environments. With Server–client setup, run `capture` in the benchmark's client environment and `run` in the server environment.

We measure latency with CUDA events in eager mode, using batch size `1`. By default, each observation and random stream uses 5 warmup runs and 10 timed runs. Timing excludes image preprocessing, text encoding, and action postprocessing.

Append `--warmup` or `--iterations` to `run` to change the measurement counts. For integration steps and SAG parameters, see [Sampling Settings](#31-sampling-settings).

- **Inputs:** `outputs/latency/<benchmark>/inputs/` by default. Override with `--input-dir` in both `capture` and `run`.
- **Outputs:** `outputs/latency/<benchmark>/` by default. Override with `--output-dir` in `run`.

### 4.2 LIBERO

By default, capture 4 observations, one from the first task in each suite at its first official initial state. Change `--tasks` to select other `suite:task_id` entries. Task IDs start at 0.

<details>
<summary>Capture inputs and measure latency</summary>

```bash
source .venvs/libero/activate.sh
# Or: source .venvs/libero-client/activate.sh
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"

# Capture inputs
python scripts/run_latency_evaluation.py capture --benchmark libero \
  --tasks libero_spatial:0 libero_object:0 libero_goal:0 libero_10:0

# For Server–client setup, switch to the server environment:
# source .venvs/server/activate.sh

# Evaluate latency
python scripts/run_latency_evaluation.py run \
  --benchmark libero \
  --methods base sag_residual sag_coupling \
  --gpu 0
```

</details>

### 4.3 LIBERO-Plus

Use the LIBERO-Plus environment and capture a separate set of inputs. Task selection and measurement options follow [LIBERO](#42-libero).

<details>
<summary>Capture inputs and measure latency</summary>

```bash
source .venvs/libero-plus/activate.sh
# Or: source .venvs/libero-plus-client/activate.sh
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"

python scripts/run_latency_evaluation.py capture --benchmark libero-plus

# For Server–client setup, switch to the server environment:
# source .venvs/server/activate.sh

python scripts/run_latency_evaluation.py run --benchmark libero-plus
```

</details>

### 4.4 RoboTwin 2.0

By default, randomly select 9 task entries, six under `demo_clean` and three under `demo_randomized`. `--seed` controls task selection and scene initialization. After RoboTwin's expert and initialization checks, capture the first valid episode's initial observation, before any policy action.

<details>
<summary>Capture inputs and measure latency</summary>

```bash
source .venvs/robotwin/activate.sh
# Or: source .venvs/robotwin-client/activate.sh
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"

# Capture inputs
python scripts/run_latency_evaluation.py capture --benchmark robotwin \
  --seed 42

# For Server–client setup, switch to the server environment:
# source .venvs/server/activate.sh

# Evaluate latency
python scripts/run_latency_evaluation.py run \
  --benchmark robotwin \
  --methods base sag_residual sag_coupling \
  --gpu 0
```

To select tasks explicitly, pass six `--clean-tasks` and three `--randomized-tasks`:

```bash
python scripts/run_latency_evaluation.py capture --benchmark robotwin \
  --clean-tasks adjust_bottle hanging_mug open_laptop turn_switch open_microwave scan_object \
  --randomized-tasks adjust_bottle hanging_mug open_laptop \
  --seed 42
```

</details>

### 4.5 Outputs

- `summary.csv`: Mean and standard deviation of VAE, visual, action, and overall latency in milliseconds.
- `summary.json`: Summary results and evaluation settings.
- `<method>/<input>.json`: Individual timing measurements, means, and standard deviations for each observation.

## 5. Training

SAG requires no additional training. If you want to train your own Faster-WAM model, follow the instructions below, adapted from the original [Faster-WAM training pipeline](https://github.com/hustvl/FasterWAM#training).

<details>
<summary>Faster-WAM training instructions</summary>

Activate your model environment and install the training dependencies:

```bash
source .venvs/libero/activate.sh
# Or: source .venvs/server/activate.sh
uv pip install --python "$VIRTUAL_ENV/bin/python" --torch-backend cu128 -e ".[training]"
```

### 5.1 Dataset Preparation

#### 5.1.1 LIBERO

Download and extract the [Faster-WAM LIBERO dataset](https://huggingface.co/datasets/yuanty/LIBERO-fastwam):

```bash
uvx --from "huggingface-hub[cli]==0.29.2" huggingface-cli download yuanty/LIBERO-fastwam \
  --repo-type dataset \
  --include "*.tar.gz" \
  --local-dir data/libero_mujoco3.3.2

for f in data/libero_mujoco3.3.2/*.tar.gz; do
  tar -xzf "$f" -C data/libero_mujoco3.3.2
done
```

The extracted directory structure should be:

```text
data/libero_mujoco3.3.2/
├── libero_10_no_noops_lerobot/
├── libero_goal_no_noops_lerobot/
├── libero_object_no_noops_lerobot/
└── libero_spatial_no_noops_lerobot/
```

#### 5.1.2 RoboTwin 2.0

Download and extract the [Faster-WAM RoboTwin dataset](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam):

```bash
uvx --from "huggingface-hub[cli]==0.29.2" huggingface-cli download yuanty/robotwin2.0-fastwam \
  --repo-type dataset \
  --include "robotwin2.0.tar.gz.part-*" "dataset_stats.json" \
  --local-dir data/robotwin2.0

cat data/robotwin2.0/robotwin2.0.tar.gz.part-* \
  | tar -xzf - -C data/robotwin2.0
```

The extracted directory structure should be:

```text
data/robotwin2.0/
├── dataset_stats.json
└── robotwin2.0/
    ├── data/
    ├── meta/
    └── videos/
```

### 5.2 SparseActionDiT Initialization

Initialize SparseActionDiT weights from the Wan backbone before training:

```bash
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"

python scripts/preprocess_sparse_action_dit_backbone.py \
  --model-config configs/model/fasterwam.yaml \
  --output checkpoints/SparseActionDiT_cond_0_4_8_12_16_20_24_28_Wan22_alphascale_1024hdim.pt \
  --device cuda \
  --dtype bfloat16
```

### 5.3 Text Embedding Precomputation

Precompute text embeddings for the training tasks:

```bash
# LIBERO
python scripts/precompute_text_embeds.py task=libero_fasterwam_2cam224_1e-4

# RoboTwin
python scripts/precompute_text_embeds.py task=robotwin_fasterwam_3cam_384_1e-4
```

For multi-GPU:

```bash
torchrun --standalone --nproc_per_node=8 scripts/precompute_text_embeds.py task=libero_fasterwam_2cam224_1e-4
```

### 5.4 Model Training

For a new dataset, set any `pretrained_norm_stats` entries in the corresponding `configs/data/*.yaml` to `null` to compute normalization statistics. The statistics are saved to `runs/{task_name}/{run_id}/dataset_stats.json`. Set `pretrained_norm_stats` to this path to reuse them in subsequent runs.

```bash
# LIBERO
NPROC_PER_NODE=8 bash scripts/train_fasterwam_libero.sh

# RoboTwin
NPROC_PER_NODE=8 bash scripts/train_fasterwam_robotwin.sh
```

`NPROC_PER_NODE` sets the GPU count for single-node training.

### 5.5 Checkpoint Evaluation

Follow [Evaluation](#3-task-performance-evaluation), replacing the checkpoint and dataset statistics paths with your trained checkpoint and the corresponding `dataset_stats.json`.

</details>

## 6. Acknowledgements and License

- Faster-WAM: [https://github.com/hustvl/FasterWAM](https://github.com/hustvl/FasterWAM)
- Fast-WAM: [https://github.com/yuantianyuan01/FastWAM](https://github.com/yuantianyuan01/FastWAM)
- Wan2.2: [https://github.com/Wan-Video/Wan2.2](https://github.com/Wan-Video/Wan2.2)
- LIBERO: [https://github.com/Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
- LIBERO-Plus: [https://github.com/sylvestf/LIBERO-plus](https://github.com/sylvestf/LIBERO-plus)
- RoboTwin: [https://github.com/RoboTwin-Platform/RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)

We thank these teams for sharing their work with the community.

The code is distributed under the [Apache License 2.0](LICENSE). Third-party files retain their original license terms.

## 7. Citation

If you find SAG useful for your research, please cite:

```bibtex
@misc{xiu2026speculative,
  title         = {Speculative Action Generation for World Action Models},
  author        = {Xiu, Lingkun and Wang, Xiaobo and Wei, Bingwen and Zhao, Ruoyu and Ning, Jiahong and Li, Maoqing and Wan, Renquan and Zhang, Xiao-Ping and Yu, Jincheng and Chen, Xinlei},
  year          = {2026},
  eprint        = {2611.36009},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.36009}
}
```

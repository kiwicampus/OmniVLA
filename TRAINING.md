# OmniVLA Training

This is the only supported training path in this repo. Local runs and Vertex AI use the same trainer and the same YAML:

- `vla-scripts/train_omnivla.py`: runs the fine-tuning.
- `config_nav/train_omnivla.yaml`: defines dataset, model, optimization, checkpoints and logging.
- `scripts/omnivla_training.sh`: the single local helper, with subcommands `setup`, `check`, `doctor`, `inspect`, `smoke` and `train`.
- `vla-scripts/inspect_training_dataset.py`: builds the dataset from the same YAML and prints one sample.
- `omnivla_training/vertex/submit_training_job.py`: uploads the YAML and launches the same trainer inside the Vertex container.

The upstream scripts `vla-scripts/train_omnivla_dataset.py`, `vla-scripts/train_omnivla_single_dataset.py` and the MBRA/multi-dataset configs are removed, so there is only one way to train.

## Quick setup

On a fresh machine without conda, install Miniconda first:

```bash
curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p ~/miniconda3
export PATH="$HOME/miniconda3/bin:$PATH"
```

Recent conda versions (26+) require accepting the Terms of Service before creating
an environment for the first time:

```bash
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
```

Then:

```bash
bash scripts/omnivla_training.sh setup
conda activate omnivla
bash scripts/omnivla_training.sh doctor
```

`setup` creates (or reuses) the conda env `omnivla` with Python 3.10, installs the
PyTorch CUDA wheels, installs this repo as an editable package (`pip install -e .`)
and installs `lerobot==0.4.3` with `--no-deps`. Override the defaults with
`ENV_NAME`, `PYTHON_VERSION` and `LEROBOT_VERSION`.

By default it installs PyTorch 2.7.0 with CUDA 12.8, which supports Blackwell/RTX 50
GPUs such as the RTX 5090. For older GPUs or drivers, pin a legacy CUDA 12.1 build:

```bash
TORCH_VERSION=2.2.0 \
TORCHVISION_VERSION=0.17.0 \
TORCHAUDIO_VERSION=2.2.0 \
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 \
bash scripts/omnivla_training.sh setup
```

The other helper subcommands:

```bash
bash scripts/omnivla_training.sh check
bash scripts/omnivla_training.sh inspect
bash scripts/omnivla_training.sh smoke
bash scripts/omnivla_training.sh train
```

## Local path in 6 steps

1. Create the environment (install Miniconda first if needed; see
   "Quick setup" above):

```bash
bash scripts/omnivla_training.sh setup
conda activate omnivla
```

2. Edit `config_nav/train_omnivla.yaml`. For a new dataset, change only
   `dataset.name`, `dataset.root` or `dataset.repo_id`, and `dataset.action_key`.

3. Check the machine:

```bash
bash scripts/omnivla_training.sh doctor
```

4. Inspect a real sample:

```bash
bash scripts/omnivla_training.sh inspect
```

5. Run one training step:

```bash
bash scripts/omnivla_training.sh smoke
```

6. Launch the run:

```bash
bash scripts/omnivla_training.sh train
```

## Vertex path in 6 steps

1. Create an environment used only to submit jobs:

```bash
conda create -n omnivla-vertex-submit python=3.10 -y
conda activate omnivla-vertex-submit
pip install -r omnivla_training/requirements_vertex_submit.txt
```

2. Authenticate with Google Cloud:

```bash
gcloud auth login
gcloud auth application-default login
gcloud config set project <GCP_PROJECT_ID>
```

3. Set the project, buckets and image:

```bash
export VERTEX_PROJECT_ID=<GCP_PROJECT_ID>
export VERTEX_OMNIVLA_IMAGE_URI=gcr.io/$VERTEX_PROJECT_ID/omnivla-training:latest
export VERTEX_OMNIVLA_STAGING_BUCKET=gs://<STAGING_BUCKET>/omnivla
export VERTEX_OMNIVLA_TRAIN_BUCKET=gs://<TRAINING_BUCKET>/omnivla
```

4. Build the image:

```bash
gcloud builds submit \
  --config omnivla_training/cloudbuild.yaml \
  --substitutions=_IMAGE_URI=$VERTEX_OMNIVLA_IMAGE_URI \
  .
```

5. Launch a smoke test:

```bash
python omnivla_training/vertex/submit_training_job.py \
  --config-path config_nav/train_omnivla.yaml \
  --smoke-test \
  --sync
```

6. Launch the full run:

```bash
python omnivla_training/vertex/submit_training_job.py \
  --config-path config_nav/train_omnivla.yaml \
  --steps 12000 \
  --batch-size 1 \
  --grad-accumulation-steps 8 \
  --save-freq 500
```

Do not put secrets in files. For Hugging Face or W&B, use environment variables
(`HF_TOKEN`, `WANDB_API_KEY`) or Secret Manager.

## Repo hygiene

By default the repo ignores:

- `.env`, `.env.*`, `.claude/`, `*.pem`, `*.key`, `*.p12` keys
- `runs/`, `checkpoints/`, `wandb/`, `lerobot_models/`
- local datasets, caches and generated manifests in `config_nav/episode_manifests/*.yaml`

The Vertex files contain no real project IDs, buckets or secret names. The submitter
requires you to set them through environment variables before launching a job.

## What gets trained

Fine-tuning starts from `model.vla_path`, which defaults to `NHirose/omnivla-original`.

So the default base checkpoint is OmniVLA, not plain OpenVLA. For an ablation from OpenVLA, set it explicitly:

```yaml
model:
  vla_path: openvla/openvla-7b
```

For navigation, keep `NHirose/omnivla-original`, since it is already pretrained on navigation. Plain OpenVLA is a more general starting point and usually needs more data to reach the same behavior.

Three things are trained:

- LoRA adapters inserted into the VLA linear layers. The base weights stay frozen; the new LoRA parameters capture the domain adaptation.
- `pose_projector`: an MLP that projects `goal_pose` into the LLM space when a goal pose is available.
- `action_head`: an MLP that reads the hidden states of the action tokens and predicts continuous actions.

MBRA is not trained, and neither is a dataset mixture. The canonical path takes one LeRobot dataset per run.

## Which YAML is used

OmniVLA uses only this YAML:

```text
config_nav/train_omnivla.yaml
```

The trainer reads these sections:

- `dataset`
- `model`
- `training`
- `checkpoint`
- `logging`

It does not read ACT/LeRobot configs with sections such as `policy`, `job`, `optimizer`, top-level `num_workers` or top-level `wandb`. Those YAMLs belong to a different pipeline; if you paste an ACT YAML into this trainer, most fields mean nothing to OmniVLA.

The remaining YAMLs serve other purposes:

- `omnivla_training/cloudbuild.yaml`: builds the Vertex container.
- `prismatic/vla/datasets/data_config.yaml`: config inherited from the Prismatic/RLDS package; not part of the canonical training path.

Manifests from past runs are not versioned. If a new dataset needs to filter out
corrupt episodes, generate a new manifest with
`omnivla_training/training_scripts/curate_episodes.py` and point
`dataset.episodes_file` to it.

## What the model predicts

The dataset provides raw robot actions, usually linear and angular velocity. The adapter converts them into a chunk of `NUM_ACTIONS_CHUNK` waypoints. In this repo the chunk is 8 steps and each action has 4 dimensions:

```text
[x_normalized, y_normalized, cos(theta), sin(theta)]
```

`x` and `y` are normalized by `dataset.metric_waypoint_spacing`. The default `0.1` means one unit equals 10 cm.

The model receives:

- the current image
- the goal image
- a language prompt: `What action should the robot take to <instruction>?`
- optionally `goal_pose`, if the dataset has enough GPS/UTM waypoints

The model produces hidden states for the action tokens. `action_head` turns them into continuous actions, and the loss compares them against the dataset waypoints.

## Losses

The main loss is the MSE between predicted and target actions:

```text
loss = action_loss
     + smoothness_loss_weight * smoothness_loss
     + object_loss_weight * object_loss
```

- `action_loss`: MSE over the full action chunk.
- `smoothness_loss`: penalizes abrupt changes between consecutive predicted actions. Active when `training.smoothness_loss_weight > 0`.
- `object_loss`: optional supervision of the last waypoint against `obj_pose_norm`. Applied only when the sample has a valid pose and the goal falls within the chunk horizon.

The canonical config sets `object_loss_weight: 0.0`, because not every dataset has a reliable pose, and `smoothness_loss_weight: 0.02`.

## Dataset contract

The trainer expects a dataset in LeRobot format. It must be loadable with `LeRobotDataset("", root, episodes=[...], video_backend="pyav")`.

Expected fields:

- `observation.image.main`, or an equivalent parsed as the main RGB image.
- `action`, with at least linear and angular velocity.
- `episode_index` and `frame_index`.
- `language_instruction`, optional. If missing, `dataset.default_language_instruction` is used.
- `observation.state.waypoints`, optional. If present, it is used to build `goal_pose`.

The goal image is the last frame of the episode. This makes training goal-conditioned: the model learns to move from the current frame toward the final visual state of the episode.

If there are valid waypoints, the sample uses `modality_id_with_pose` (default `8`). Without a pose it uses `modality_id_without_pose` (default `6`) and trains on goal image + language.

## Clean episodes

`dataset.episodes_file` points to a compact episode manifest. The recommended format is YAML with ranges:

```yaml
kind: omnivla_episode_manifest
schema_version: 1
repo_id: my_org/my_dataset
video_key: observation.image.main
summary:
  total_episode_count: 12
  clean_episode_count: 10
  excluded_episode_count: 2
clean_episode_ranges:
  - [0, 4]
  - [7, 11]
excluded_episode_ranges:
  - [5, 6]
```

For small cases the trainer also accepts simple formats:

```json
[0, 1, 2, 3]
```

```json
{"clean_episodes": [0, 1, 2, 3]}
```

When `episodes_file` is set, the trainer uses only those episodes. If `val_ratio > 0` as well, it holds out a fraction. Note: this holdout is not evaluated during training; it is only excluded from optimization. To train on the whole clean subset, leave `val_ratio: 0.0`.

## Curating corrupt episodes

The only supported tool for curating episodes is:

```bash
python omnivla_training/training_scripts/curate_episodes.py
```

It does three things in a single pass:

- reads `meta/episodes/**/*.parquet`
- applies manual exclusions of episodes, ranges or video files
- optionally opens the MP4s and excludes episodes whose `to_timestamp` falls outside the real video duration

Example that generates a new manifest from a remote dataset:

```bash
python omnivla_training/training_scripts/curate_episodes.py \
  --repo-id my_org/my_dataset \
  --check-video-duration \
  --overflow-threshold-s 0.5 \
  --output config_nav/episode_manifests/my_dataset.yaml
```

Example with a local dataset and manual exclusions:

```bash
python omnivla_training/training_scripts/curate_episodes.py \
  --root /mnt/datasets/my_dataset \
  --exclude-episode-range 720 829 \
  --exclude-video chunk-000:33 \
  --output config_nav/episode_manifests/my_dataset.yaml
```

For a quick pass that does not download or open videos, omit `--check-video-duration`; in that mode only manual exclusions apply. For remote datasets, `--check-video-duration` may download many MP4s, so run it once, review the manifest and version only the compact YAML.

## Canonical config

Edit `config_nav/train_omnivla.yaml`. Every field in it is documented with comments, valid options and commented presets for common cases such as the full `robotcom/R-KNav_dataset`, a local dataset, episode curation and an OpenVLA ablation.

The effective sections are:

```yaml
dataset:
  root: null
  repo_id: robotcom/R-KNav_dataset
  first_file_only: true

model:
  vla_path: NHirose/omnivla-original

training:
  batch_size: 1
  grad_accumulation_steps: 8

checkpoint:
  run_root_dir: runs/omnivla_train

logging:
  wandb:
    enable: false
```

Use one of these two forms for the dataset:

- `dataset.root: /path/to/local/snapshot`
- `dataset.root: null` and `dataset.repo_id: owner/dataset`

For private Hugging Face datasets, export `HF_TOKEN` before training.

Do not add ACT sections such as `policy`, `job`, `optimizer` or top-level `wandb`: they belong to a different pipeline and this trainer does not read them.

## Inspect before training

Always inspect the dataset with the same YAML you will train with:

```bash
bash scripts/omnivla_training.sh inspect
```

This downloads or resolves the dataset, applies the episode subset, loads the processor/tokenizer and prints the shapes of one sample. If this fails, training will fail too.

To inspect another sample:

```bash
bash scripts/omnivla_training.sh inspect --sample-idx 100
```

## Local smoke test

Before training, run the doctor:

```bash
bash scripts/omnivla_training.sh doctor
```

It checks the config, manifest, main imports, `torchrun`, `lerobot` and CUDA. To check only files and config without requiring a GPU:

```bash
bash scripts/omnivla_training.sh doctor --static-only
```

Run one optimization step:

```bash
bash scripts/omnivla_training.sh smoke
```

The smoke test needs CUDA. Without a GPU, the trainer fails early with `CUDA is required for OmniVLA training`.

For RTX 50 / Blackwell, use PyTorch with CUDA 12.8 or newer. The canonical setup
already uses `torch==2.7.0` with `cu128` by default. Older wheels such as
`torch==2.2.0+cu121` may report that CUDA is available, but fail when running
kernels on `sm_120`.

The repo's static unit tests run with:

```bash
bash scripts/omnivla_training.sh check
```

## Full local training

Single GPU:

```bash
bash scripts/omnivla_training.sh train
```

Multiple GPUs on the same machine:

```bash
NPROC_PER_NODE=2 bash scripts/omnivla_training.sh train
```

The effective batch size is:

```text
training.batch_size * num_gpus * training.grad_accumulation_steps
```

With the defaults, `1 * 1 * 8 = 8`.

## W&B logging

Enable W&B in the YAML:

```yaml
logging:
  wandb:
    enable: true
    entity: your_entity
    project: omnivla-training
```

Then:

```bash
export WANDB_API_KEY=...
```

With W&B disabled, the trainer prints metrics to stdout.

## Checkpoints

Checkpoints are saved under `checkpoint.run_root_dir`, with a name derived from the model, dataset, batch size and learning rate.

Each checkpoint contains:

- `lora_adapter/`: LoRA weights and `adapter_config.json`.
- `action_head--{step}_checkpoint.pt`: the continuous action head.
- `pose_projector--{step}_checkpoint.pt`: the pose projector.
- `training_state--{step}_checkpoint.pt`: optimizer state, scheduler state and `global_step`.
- `resolved_config.yaml`: the final config, including the requested base model and its resolved path.
- `_CHECKPOINT_COMPLETE`: an empty marker written last, after everything above is on disk. A checkpoint without it is incomplete (for example, interrupted mid save by a Spot preemption) and must not be used to resume.
- tokenizer/processor files.

`merge_lora_during_training` defaults to `false`, which avoids an expensive merge during training. Inference merges LoRA at load time.

### Resuming an interrupted run

```bash
python vla-scripts/train_omnivla.py --config config_nav/train_omnivla.yaml \
  --resume-from runs/omnivla_train/omnivla-original+my_dataset+b8+lr-2e-05--5000_chkpt
```

This reloads the LoRA adapter, `pose_projector`, `action_head` and the
optimizer/scheduler state from that checkpoint, and continues the step count from
there instead of resetting `global_step` to 0. The trainer refuses to resume from
a checkpoint without `_CHECKPOINT_COMPLETE`.

## Inference from a checkpoint

Configure `inference/run_omnivla.py`:

```python
class InferenceConfig:
    base_model_path: Optional[str] = None
    checkpoint_dir: str = "./checkpoints/<checkpoint_dir>"
    resume_step: int = 23500
```

With `base_model_path = None`, inference looks up the base model in `resolved_config.yaml`, then in `lora_adapter/adapter_config.json`.

## Vertex AI

Vertex AI does not use a separate trainer. The submitter only prepares the job, and the wrapper runs:

```bash
python -m torch.distributed.run --standalone --nnodes 1 --nproc-per-node N \
  /app/vla-scripts/train_omnivla.py \
  --config /tmp/omnivla_output/runtime_config.yaml
```

### Submit environment

Use a separate environment to submit jobs; CUDA is not needed here:

```bash
conda create -n omnivla-vertex-submit python=3.10 -y
conda activate omnivla-vertex-submit
pip install -r omnivla_training/requirements_vertex_submit.txt

gcloud auth login
gcloud auth application-default login
gcloud config set project <GCP_PROJECT_ID>
```

### Required variables

The repo ships no real project IDs, buckets or secret names. Set everything
through environment variables:

```bash
export VERTEX_PROJECT_ID=<GCP_PROJECT_ID>
export VERTEX_REGION=us-central1
export VERTEX_OMNIVLA_IMAGE_URI=gcr.io/$VERTEX_PROJECT_ID/omnivla-training:latest
export VERTEX_OMNIVLA_STAGING_BUCKET=gs://<STAGING_BUCKET>/omnivla
export VERTEX_OMNIVLA_TRAIN_BUCKET=gs://<TRAINING_BUCKET>/omnivla
export VERTEX_OMNIVLA_MACHINE_TYPE=a2-highgpu-1g
export VERTEX_OMNIVLA_ACCELERATOR_TYPE=NVIDIA_TESLA_A100
export VERTEX_OMNIVLA_ACCELERATOR_COUNT=1
export VERTEX_OMNIVLA_BOOT_DISK_SIZE_GB=500
```

`submit_training_job.py` fails early if any of these required variables is
missing:

- `VERTEX_PROJECT_ID`
- `VERTEX_OMNIVLA_IMAGE_URI`
- `VERTEX_OMNIVLA_STAGING_BUCKET`
- `VERTEX_OMNIVLA_TRAIN_BUCKET`

### Tokens and secrets

Do not store tokens in the repo. For private datasets or models, use one of two
options:

```bash
export HF_TOKEN=...
export WANDB_API_KEY=...
```

or store the values in Secret Manager and pass only their names:

```bash
export VERTEX_HF_TOKEN_SECRET=<secret-name>
export VERTEX_HF_TOKEN_SECRET_VERSION=latest
export VERTEX_WANDB_SECRET=<secret-name>
export VERTEX_WANDB_SECRET_VERSION=latest
```

If you do not use W&B, leave `logging.wandb.enable: false` in the YAML.

For `us-east4`, use A100 80GB:

```bash
export VERTEX_REGION=us-east4
export VERTEX_OMNIVLA_MACHINE_TYPE=a2-ultragpu-1g
export VERTEX_OMNIVLA_ACCELERATOR_TYPE=NVIDIA_A100_80GB
export VERTEX_OMNIVLA_ACCELERATOR_COUNT=1
```

### Build the image

```bash
gcloud builds submit --config omnivla_training/cloudbuild.yaml .
```

The image uses PyTorch 2.7.0 + CUDA 12.8 by default. If your project needs another
version, pass it to the build:

```bash
gcloud builds submit \
  --config omnivla_training/cloudbuild.yaml \
  --substitutions=_IMAGE_URI=$VERTEX_OMNIVLA_IMAGE_URI,_TORCH_VERSION=2.7.0,_TORCHVISION_VERSION=0.22.0,_TORCHAUDIO_VERSION=2.7.0,_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 \
  .
```

### Vertex smoke test

```bash
python omnivla_training/vertex/submit_training_job.py \
  --config-path config_nav/train_omnivla.yaml \
  --smoke-test \
  --sync
```

### Full Vertex run

```bash
python omnivla_training/vertex/submit_training_job.py \
  --config-path config_nav/train_omnivla.yaml \
  --steps 12000 \
  --batch-size 1 \
  --grad-accumulation-steps 8 \
  --save-freq 500
```

The wrapper downloads datasets and models from `gs://` if you pass them as overrides, writes outputs to local disk and periodically syncs them to `VERTEX_OMNIVLA_TRAIN_BUCKET`.

### Vertex checklist

Before launching a long run:

1. `bash scripts/omnivla_training.sh check`
2. Edit `config_nav/train_omnivla.yaml`.
3. Set the `VERTEX_*` variables.
4. Build the image with `gcloud builds submit`.
5. Launch `--smoke-test --sync` first.
6. Launch the full run once the smoke test passes.

## Switching datasets

To train on another dataset, change only the YAML:

```yaml
dataset:
  name: my_dataset
  root: /mnt/datasets/my_dataset
  repo_id: null
  episodes_file: null
```

or:

```yaml
dataset:
  name: my_dataset
  root: null
  repo_id: my_org/my_dataset
  revision: main
  episodes_file: null
```

To exclude corrupt episodes, generate a manifest for that dataset and set
`episodes_file` to its path. Then run the inspection and the smoke test before
the long run.

## Example: `robotcom/R-KNav_dataset`

The default config trains on the gated [R-KNav](https://huggingface.co/datasets/robotcom/R-KNav_dataset) dataset (request access on that page, then run `hf auth login`) with `first_file_only: true`: it downloads metadata plus the first data and video files (about 1.6 GB, 23 episodes) instead of the full 720 GB. That is enough for:

```bash
bash scripts/omnivla_training.sh inspect
bash scripts/omnivla_training.sh smoke
```

For a full run set `first_file_only: false`, or download the dataset once and point `dataset.root` at it. The settings of our R-KNav fine-tune are in the README.

R-KNav stores `[linear, angular]` velocity commands in `action`, so `action_key: action`. Datasets that keep GPS targets in `action` and robot twist in `observation.state` need `action_key: observation.state`; the trainer integrates these velocities into the OmniVLA waypoint chunk.

Note: OmniVLA is a 7B model. Expect to need a large GPU such as an A100, or Vertex.

## Key settings

- `training.vla_learning_rate`: LR for LoRA. Keep it low when starting from `NHirose/omnivla-original`.
- `training.head_learning_rate`: LR for `action_head` and `pose_projector`, which start from scratch.
- `training.max_steps`: number of optimizer steps, not number of samples.
- `checkpoint.save_freq`: checkpoint frequency in optimizer steps.
- `dataset.num_workers`: raise on large machines; lower if you hit memory or video decoding problems.
- `dataset.context_size`: how many past frames are loaded for the auxiliary `cur_image` tensors.
- `dataset.action_spacing`: spacing between future actions within the chunk.
- `dataset.tolerance_s`: LeRobot video timestamp tolerance. If the decoder raises errors, review or curate the episodes.

## Troubleshooting

`Unable to import LeRobot dataset classes`

Install a compatible LeRobot:

```bash
pip install --no-deps lerobot==0.4.3
```

`CUDA is required for OmniVLA training`

The trainer has no CPU mode. Use a local GPU or Vertex.

Video decoding or timestamp tolerance errors

First lower `dataset.num_workers` to diagnose. If the episode is corrupt, generate a new manifest with `omnivla_training/training_scripts/curate_episodes.py` and point `dataset.episodes_file` to that YAML.

OOM

Lower `training.batch_size` to `1`, raise `grad_accumulation_steps` to keep the effective batch size, reduce `dataset.num_workers`, or use a GPU with more memory. For a 7B model, an A100 is the practical target.

W&B asks for login during a non-interactive run

Leave `logging.wandb.enable: false` or export `WANDB_API_KEY`.

## Validation status

The trainer logs training metrics: `loss`, `action_loss`, `action_l1`, `final_xy_l1`, `smoothness_loss`, `object_loss`, `grad_norm` and learning rates. It does not yet run periodic holdout evaluation. To compare checkpoints, hold out episodes and score them with `omnivla_training/offline_eval.py` (see the README).

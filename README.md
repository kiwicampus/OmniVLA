# OmniVLA: An Omni-Modal Vision-Language-Action Model for Robot Navigation
[![Python](https://img.shields.io/badge/python-3.10-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Static Badge](https://img.shields.io/badge/Project-Page-a)](https://omnivla-nav.github.io)


[Noriaki Hirose](https://sites.google.com/view/noriaki-hirose/)<sup>1, 2</sup>, [Catherine Glossop](https://catglossop.github.io/)<sup>1</sup>, [Dhruv Shah](https://robodhruv.github.io/)<sup>3</sup>, [Sergey Levine](https://people.eecs.berkeley.edu/~svlevine/)<sup>1</sup>

<sup>1</sup> UC Berkeley (_Berkeley AI Research_),  <sup>2</sup> Toyota Motor North America, ,  <sup>3</sup> Princeton University

IEEE International Conference on Robotics and Automation (ICRA) 2026

> **About this fork.** This is Robot.com's fork of [NHirose/OmniVLA](https://github.com/NHirose/OmniVLA). It adds a single GPU recipe to fine-tune OmniVLA on any LeRobot navigation dataset, used to fine-tune on [R-KNav](https://huggingface.co/datasets/robotcom/R-KNav_dataset), plus offline evaluation tools. See [Fine-tuning on LeRobot navigation data](#fine-tuning-on-lerobot-navigation-data-this-fork). `vla-scripts/train_omnivla.py` is replaced by this fork's trainer; upstream's multi-dataset training (GNM, LeLaN, Frodobots, BDD, CAST) is kept unchanged.

### Installation
Please set up a conda environment (see instructions in [SETUP.md](SETUP.md)).

### Inference
1. Download our checkpoints and place them in our directory. "omnivla-original" is the trained checkpoints of the OmniVLA for paper submission. "omnivla-original-balance" contains the trained checkpoints of OmniVLA that account for the data balance in the LeLaN dataset. And "omnivla-finetuned-cast" is finetuned checkpoints with the [CAST](https://huggingface.co/datasets/catglossop/CAST-dataset) dataset.
    ```
    git clone https://huggingface.co/NHirose/omnivla-original
    git clone https://huggingface.co/NHirose/omnivla-original-balance    
    git clone https://huggingface.co/NHirose/omnivla-finetuned-cast
    ```
2. Run OmniVLA using a sample current image, goal images, GPS pose, and language prompt. You can view the generated trajectory in the output figure 1_ex.jpg.
    ```
    python inference/run_omnivla.py
    ```
3. Change the goal modality: by default, our code generates actions based on the language prompt. To use a different modality, change the `lan_prompt`, `pose_goal`, `image_goal` and `satellite` flags near the end of the file.
    
4. Run OmniVLA to control the real robot. Modify "run_omnivla.py" to update the robot’s state (camera image, GPS signal) and adjust the goal information accordingly. Then, feed the generated velocity commands to your robot.

5. To try the finetuned checkpoints with the CAST dataset, update the path and step number in "InferenceConfig" within "run_omnivla.py".

### Inference: OmniVLA-edge
1. Download our checkpoints and place them in our directory. 
    ```
    git clone https://huggingface.co/NHirose/omnivla-edge
    ```
2. Run OmniVLA-edge using a sample current image, goal images, GPS pose, and language prompt. You can view the generated trajectory in the output figure 1_ex_omnivla_edge.jpg.
    ```
    python inference/run_omnivla_edge.py
    ```
3. Change the goal modality: by default, our code generates actions based on the language prompt. To use a different modality, you can modify the settings around line 425. 
    
4. Run OmniVLA to control the real robot. Modify "run_omnivla_edge.py" to update the robot’s state (camera image, GPS signal) and adjust the goal information accordingly. Then, feed the generated velocity commands to your robot.

### Fine-tuning on LeRobot navigation data (this fork)
The full guide is [TRAINING.md](TRAINING.md). The default config trains on R-KNav, which is gated: request access on its [Hugging Face page](https://huggingface.co/datasets/robotcom/R-KNav_dataset), then run `hf auth login`. The short path, on one GPU:
```bash 
bash scripts/omnivla_training.sh setup      # conda env
conda activate omnivla
# edit config_nav/train_omnivla.yaml: dataset.root or dataset.repo_id, dataset.action_key
bash scripts/omnivla_training.sh doctor     # check the machine
bash scripts/omnivla_training.sh inspect    # load and print one real sample
bash scripts/omnivla_training.sh smoke      # one training step
bash scripts/omnivla_training.sh train
```

What this fork adds on top of upstream:
- **LeRobot dataset loader** (`KiwiBotDatasetComplete` in `prismatic/vla/datasets/datasets.py`): reads LeRobot v3 datasets with a front camera, GPS and velocity commands; turns velocity chunks into waypoints and skips undecodable video.
- **Heading and goal inputs** (`omnivla_training/gps_course.py`): heading from the GPS track (`gps_heading`) or a recorded odometry yaw (`odom_heading`), and a GPS goal a few seconds ahead (`goal_ahead`) instead of the episode's last frame.
- **Sampling** (`omnivla_training/turn_sampling.py`): oversample turns and U-turns, use the next stop as the goal (`goal_stop`), and weight the sideways loss.
- **Per-frame text labels** (`omnivla_training/text_relabel.py`) built from the turn ahead of each frame.
- **Paper style modality mix** (`omnivla_training/modality_mix.py`) and **held-out episodes** (`omnivla_training/episode_manifest.py`).
- **Trainer**: one YAML config, checkpoint resume, gradient checkpointing, action and pose heads seeded from the pretrained model, LoRA checkpoint loading at inference.
- **Offline evaluation** (`omnivla_training/offline_eval.py`) against dataset ground truth, below.

**Lesson learned.** With the robot heading fixed at 0 and the goal at the last frame of a long episode, the GPS goal carries no left or right information; the fine-tuned model drove straight and could not learn turns. A real heading and a goal 3 to 15 s ahead (`goal_ahead: [30, 150]` at 10 Hz) fixed it. Run `offline_eval.py goal-check` on a new dataset before training to confirm its goals predict the turns.

**R-KNav recipe.** Our final model used these settings on top of `config_nav/train_omnivla.yaml` (batch 1, 8 accumulation steps, LoRA, about 8 h on one GPU):
```yaml
dataset:
  repo_id: robotcom/R-KNav_dataset
  first_file_only: false      # the default config trains on the first file only
  action_key: action
  context_size: 5
  action_spacing: 3            # 8 waypoints over 2.4 s at 10 Hz, as in the OmniVLA paper
  goal_ahead_frames: [30, 150]
  gps_heading: true
  goal_stop: true
  text_relabel: 0.5
  modality_mix: true
  holdout_file: holdout.json   # from offline_eval.py holdout
  num_workers: 10
model:
  init_from: ./omnivla-original  # seed LoRA and heads from the released checkpoint
  init_step: 120000
  enable_gradient_checkpointing: true
training:
  max_steps: 3000
  turn_oversample: 5
  uturn_oversample: 5
  action_dim_weights: [1.0, 4.0, 1.0, 4.0]  # x, y, cos, sin: weight the sideways terms
```

### Offline evaluation
`omnivla_training/offline_eval.py` scores a checkpoint on dataset frames and checks the dataset itself:
```bash
# CPU: do the goal inputs predict the turns? do text labels match the turns?
python omnivla_training/offline_eval.py goal-check --dataset-root <dataset> --num-episodes 300
python omnivla_training/offline_eval.py text-check --dataset-root <dataset> --min-deg 90

# CPU: hold out whole areas (500 m grid cells) for evaluation; pass the file to training and eval
python omnivla_training/offline_eval.py holdout --dataset-root <dataset> --cell-m 500 --output holdout.json

# GPU: score a checkpoint on held-out frames in every goal modality
python omnivla_training/offline_eval.py eval --checkpoint-dir <checkpoint> --dataset-root <dataset> \
  --episodes-file holdout.json --num-samples 100 --seed 0 --turning-share 0.5 --turn-rate 0.3 \
  --modes as_trained pose image pose_image language language_pose --text-swap --output result.json
```
It reports L1 error against a constant "mean chunk" baseline, turn side agreement, correlations of the final waypoint, goal sensitivity and the effect of swapping left, right and straight instructions. Heading, goal and action spacing default to the checkpoint's saved config; for `omnivla-original` pass `--step 120000 --action-spacing 3`.

### Training with GNM, LeLaN, Frodobots, BDD and CAST datasets
We provide training code that supports multiple public datasets. Before following the full training process, please first ensure that you can run the example training with the sample dataloader.

1. Downloading all datasets from the original website. ([GNM](https://github.com/robodhruv/visualnav-transformer), [LeLaN](https://github.com/NHirose/learning-language-navigation), [Frodobots](https://github.com/NHirose/Learning-to-Drive-Anywhere-with-MBRA), [CAST](https://openvla-oft.github.io/)) Please verify that the downloaded datasets work properly in their original codebase, except BDD dataset. Note that please download the LeLaN dataset from [this link](https://huggingface.co/datasets/NHirose/LeLaN_dataset_NoMaD_traj/tree/main) instead of [the original link](https://drive.google.com/file/d/1IazHcIyPGO7ENswz8_sGCIGBXF8_sZJK/view). The updated dataset already includes the NoMaD trajectories used for collision-avoidance supervision, you no longer need to compute the NoMaD policy during training. Please carefully follow the usage procedure described in the [LeLaN codebase](https://github.com/NHirose/learning-language-navigation) when working with the dataset.
 
2. Downloading the modified BDD dataset with MBRA annotations from [here](https://huggingface.co/datasets/NHirose/BDD_OmniVLA) and extract it. The image sequences in the modified dataset remain subject to the [original BDD license](http://bdd-data.berkeley.edu/download.html), while the additional MBRA annotations are released under the MIT license.

3. Downloading the lerobot code base for the Frodobots dataset dataloader:
    ```
    git clone https://github.com/huggingface/lerobot.git 
    ```
4. Edit the data path in config_nav/mbra_and_dataset_config.yaml:

5. Training our policy from OpenVLA checkpoints (Please fill X):
    ```
    torchrun --standalone --nnodes 1 --nproc-per-node X vla-scripts/train_omnivla_dataset.py  --vla_path ./omnivla-original --dataset_name omnivla --wandb_entity "X"   --wandb_project "omnivla"
    ```
       
In our training setup, we use 8 Nvidia H100 GPUs (80 GB each) across 8 nodes. The batch sizes are configured as [LeLaN, GNM, Frodobots, BDD] = [4, 1, 1, 1], with gradient accumulation set to 4 steps. When finetuning with CAST dataset, we set the batch size as [LeLaN, CAST, GNM, Frodobots, BDD] = [2, 2, 1, 1, 1]. To do so, you need to directly edit train_omnivla_dataset.py.
    
### Acknowledgement
We implement our ideas and design choices on top of the pretrained checkpoints. Our work builds upon the [OpenVLA-OFT](https://openvla-oft.github.io/) codebase, with additional code added to create OmniVLA. As such, our implementation leverages many components of the OpenVLA-OFT codebase. We sincerely appreciate the effort and contributions of the OpenVLA-OFT team!

## Citing
```
@misc{hirose2025omnivla,
      title={OmniVLA: An Omni-Modal Vision-Language-Action Model for Robot Navigation}, 
      author={Noriaki Hirose and Catherine Glossop and Dhruv Shah and Sergey Levine},
      year={2025},
      eprint={2509.19480},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2509.19480}, 
}

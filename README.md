# ACE-VLA: Adaptive Confidence-weighted Elimination for Efficient Vision-Language-Action Models

> **ACE** is a training-free token selection method that accelerates Vision-Language-Action (VLA) models by adaptively pruning less important visual tokens during inference, based on gradient-weighted attention scores.

## Architecture

<p align="center">
  <img src="assets/overall.png" alt="ACE-VLA Architecture" width="100%">
</p>

*ACE integrates into existing VLA models by adding a gradient-weighted token selection module between the vision encoder and language model.*

## Demo Videos

### LIBERO-Object Task Suite

<table>
<tr>
<td align="center"><b>Task 1</b></td>
<td align="center"><b>Task 2</b></td>
<td align="center"><b>Task 3</b></td>
<td align="center"><b>Task 4</b></td>
</tr>
<tr>
<td><img src="assets/libero_object_0.gif" width="100%"></td>
<td><img src="assets/libero_object_1.gif" width="100%"></td>
<td><img src="assets/libero_object_2.gif" width="100%"></td>
<td><img src="assets/libero_long_0.gif" width="100%"></td>
</tr>
</table>

### Real-World Task
<table>
<tr>
<td align="left"><b>Clear green set.</b></td>
<td align="left"><b>Put banana in blue bowl.</b></td>
<td align="left"><b>Place blue bowl on blue plate.</b></td>
<td align="left"><b>Place blue cup on blue plate.</b></td>
</tr>
<tr>
<td><img src="assets/clear-green-set.gif" width="100%"></td>
<td><img src="assets/put_banana_in_blue_bowl.gif" width="100%"></td>
<td><img src="assets/place_blue_bowl_on_blue_plate.gif" width="100%"></td>
<td><img src="assets/place_blue_cup_on_blue_plate.gif" width="100%"></td>
</tr>
</table>

> **Note**: Videos show the robot performing tasks with ACE-enabled VLA models. ACE reduces inference latency while maintaining task success rates.

## Overview

Large Vision-Language-Action (VLA) models achieve strong robotic manipulation performance but suffer from high inference latency due to processing hundreds of visual tokens. ACE addresses this by:

1. **Gradient-weighted scoring**: Combines attention maps with action-gradient signals to identify tokens most relevant to the predicted action.
2. **Adaptive pruning**: Dynamically adjusts the number of kept tokens based on action chunk acceleration.
3. **Discard pool**: Progressively removes previously-important tokens that become less relevant over a trajectory.

ACE requires **no additional training** and can be applied to existing VLA models at inference time.

## Supported Models

This repository provides ACE implementations for two VLA architectures:

### 1. PI0/PI0.5 (LeRobot-based)

- **Location**: [`pi/`](pi/)
- **Models**: PI0 and PI0.5 from Physical Intelligence
- **Framework**: LeRobot
- **Details**: See [pi/README.md](pi/README.md)

### 2. OpenVLA-OFT

- **Location**: [`openvla-oft/`](openvla-oft/)
- **Models**: OpenVLA-7B with OFT fine-tuning
- **Framework**: Prismatic VLM
- **Details**: See [openvla-oft/README.md](openvla-oft/README.md)

## Key Features

- **Training-free**: No additional training required; works with existing pretrained models
- **Adaptive pruning**: Dynamically adjusts token count based on action acceleration
- **Significant speedup**: Reduces inference latency while maintaining task performance
- **Consistent implementation**: Same ACE algorithm across different VLA architectures

## Quick Start

### Installation

```bash
git clone https://github.com/PeihuanNi/ACE-VLA.git
cd ACE-VLA
```

For PI0/PI0.5:
```bash
cd pi
pip install -e ".[libero]"
```

For OpenVLA-OFT:
```bash
cd openvla-oft
pip install -e .
```

### Evaluation

**PI0/PI0.5 on LIBERO:**
```bash
cd pi
CUDA_VISIBLE_DEVICES=0 POLICY_PATH=./models/pi05-libero bash scripts/eval_libero.sh
```

**OpenVLA-OFT on LIBERO:**
```bash
cd openvla-oft
CUDA_VISIBLE_DEVICES=0 PRETRAINED_CHECKPOINT=./models/openvla-oft-libero-spatial bash eval_libero.sh
```

## Configuration

### Core ACE Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ace_enabled` | `true` | Enable ACE token selection |
| `ace_prune_enabled` | `true` | Enable token pruning (reduces compute) |
| `min_kept_tokens` / `ace_min_kept_tokens` | `64` | Minimum tokens to keep |
| `max_kept_tokens` / `ace_max_kept_tokens` | `96` | Maximum tokens to keep |
| `region_eval_interval` / `ace_eval_interval` | `3` | Score tokens every N inference steps |

### Scoring Method

ACE uses a fixed scoring method:
- **Gradient x Attention**: Combines action gradients with attention maps using absolute head-wise multiplication
- **Objective**: L1 norm of the predicted action sample

### Dynamic Pruning

ACE uses acceleration-based dynamic pruning (`accel` mode):
- Computes chunk-internal acceleration for xyz and rotation dimensions
- Maps acceleration deviation (via EMA) to token count using sigmoid scaling
- Independently controls xyz and rotation token allocation

## Project Structure

```
ACE-VLA/
├── pi/                          # PI0/PI0.5 implementation
│   ├── src/lerobot/
│   │   ├── policies/
│   │   │   ├── pi0/             # PI0 model + ACE
│   │   │   ├── pi05/            # PI0.5 model + ACE
│   │   │   └── token_selection_utils.py
│   │   └── ace/                 # ACE runner
│   └── scripts/
│       └── eval_libero.sh       # Evaluation script
│
├── openvla-oft/                 # OpenVLA-OFT implementation
│   ├── openvla_oft/ace/         # ACE runtime
│   ├── prismatic/extern/hf/     # Model with ACE integration
│   ├── experiments/robot/       # Evaluation code
│   └── eval_libero.sh           # Evaluation script
│
├── assets/                      # Images and demo GIFs
└── README.md                    # This file
```

## How ACE Works

### 1. Gradient-weighted Attention Scoring

For each inference step, ACE computes token importance scores:

```
score = |gradient(action, attention) × attention|
```

- Uses the last transformer layer's attention maps
- Computes gradients of the action objective (L1 norm) w.r.t. attention
- Takes absolute value of head-wise multiplication

### 2. Adaptive Token Pruning

ACE dynamically adjusts the number of kept tokens:

- **Evaluation frames** (every N steps): Compute all active scores and update token masks
- **Pruning frames** (in-between): Reuse previous scores to select tokens
- **Acceleration-based**: Adjusts token count based on action chunk dynamics

### 3. Discard Pool

To avoid keeping stale tokens:
- Maintains a global pool of active regions
- Progressively discards previously-kept tokens that become less relevant
- Uses "middle" discard mode to remove tokens from the middle of the score distribution

## Benchmark Results

ACE achieves significant speedup with minimal performance degradation:

| Model | Baseline Success | ACE Success | Speedup |
|-------|------------------|-------------|---------|
| PI0.5 | 92.7% | 94.4% | 1.33x |
| OpenVLA-OFT | 94.3% | 94.0% | 1.57x |

*Results on LIBERO benchmark, actual numbers may vary by task suite.*

## Acknowledgements

- Built on [LeRobot](https://github.com/huggingface/lerobot) by HuggingFace
- Built on [OpenVLA-OFT](https://github.com/moojink/openvla-oft) by Moo Jin Kim et al.
- Evaluated on [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) benchmark
- PI0/PI0.5 architectures from [Physical Intelligence](https://github.com/Physical-Intelligence/openpi)

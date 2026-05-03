# OpenVLA-OFT with ACE Token Selection

> **ACE** is a training-free token selection method that accelerates Vision-Language-Action (VLA) models by adaptively pruning less important visual tokens during inference.

## Overview

This repository extends OpenVLA-OFT with ACE (Adaptive Confidence-weighted Elimination) token selection for efficient inference. ACE reduces computation by selectively processing only the most important visual tokens based on gradient-weighted attention scores.

### Key Features

- **Training-free**: No additional training required; works with existing pretrained models
- **Adaptive pruning**: Dynamically adjusts token count based on action acceleration
- **Significant speedup**: Reduces inference latency while maintaining task performance

## Installation

### Prerequisites

- Python 3.10+
- CUDA 11.8+ (for GPU inference)
- MuJoCo (for LIBERO simulation)

### Install the package

```bash
git clone <repository-url>
cd openvla-oft
pip install -e .
```

### Download pretrained models

Download OpenVLA-OFT pretrained weights from HuggingFace:

```bash
# LIBERO-Spatial
huggingface-cli download moojink/openvla-7b-oft-finetuned-libero-spatial --local-dir ./models/openvla-oft-libero-spatial

# LIBERO-Object
huggingface-cli download moojink/openvla-7b-oft-finetuned-libero-object --local-dir ./models/openvla-oft-libero-object
```

## Quick Start

### Evaluate with ACE

```bash
# Evaluate on LIBERO-Spatial with ACE
CUDA_VISIBLE_DEVICES=0 PRETRAINED_CHECKPOINT=./models/openvla-oft-libero-spatial bash eval_libero.sh

# Evaluate on LIBERO-Object
CUDA_VISIBLE_DEVICES=0 PRETRAINED_CHECKPOINT=./models/openvla-oft-libero-object TASK_SUITE=libero_object bash eval_libero.sh
```

### Evaluate baseline (no token selection)

```bash
CUDA_VISIBLE_DEVICES=0 PRETRAINED_CHECKPOINT=./models/openvla-oft-libero-spatial ACE_ENABLED=false bash eval_libero.sh
```

### Deploy as API server

```bash
python vla-scripts/deploy.py \
    --pretrained_checkpoint ./models/openvla-oft-libero-spatial \
    --ace_enabled true \
    --ace_prune_enabled true
```

## Configuration

### Core ACE Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ace_enabled` | `false` | Enable ACE token selection |
| `ace_prune_enabled` | `true` | Enable token pruning (reduces compute) |
| `ace_min_kept_tokens` | `64` | Minimum tokens to keep |
| `ace_max_kept_tokens` | `96` | Maximum tokens to keep |
| `ace_eval_interval` | `3` | Score tokens every N inference steps |
| `ace_dynamic_prune_mode` | `accel` | Dynamic pruning mode (acceleration-based) |

### Scoring Method

ACE uses a fixed scoring method:
- **Gradient x Attention**: Combines action gradients with attention maps using absolute head-wise multiplication
- **Objective**: L1 norm of the predicted action sample

### Dynamic Pruning

ACE uses acceleration-based dynamic pruning:
- Computes chunk-internal acceleration for xyz and rotation dimensions
- Maps acceleration deviation (via EMA) to token count using sigmoid scaling
- Independently controls xyz and rotation token allocation

## Project Structure

```
openvla-oft/
├── openvla_oft/
│   └── ace/
│       ├── config.py          # ACE configuration helpers
│       └── runtime.py         # Standalone ACE inference runtime
├── prismatic/
│   └── extern/hf/
│       ├── configuration_prismatic.py  # Model configuration
│       └── modeling_prismatic.py       # Model implementation with ACE
├── experiments/
│   └── robot/
│       ├── libero/
│       │   └── run_libero_eval.py      # LIBERO evaluation
│       └── openvla_utils.py            # Utility functions
├── vla-scripts/
│   └── deploy.py              # API server deployment
├── eval_libero.sh             # LIBERO evaluation script
└── README.md
```

## Acknowledgements

- Built on [OpenVLA-OFT](https://github.com/moojink/openvla-oft) by Moo Jin Kim et al.
- Evaluated on [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) benchmark
- ACE token selection method for efficient VLA inference

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

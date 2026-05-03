# ACE-VLA: Adaptive Confidence-weighted Elimination for Efficient Vision-Language-Action Models

> **ACE** is a training-free token selection method that accelerates Vision-Language-Action (VLA) models by adaptively pruning less important visual tokens during inference, based on gradient-weighted attention scores.

## Overview

Large Vision-Language-Action (VLA) models achieve strong robotic manipulation performance but suffer from high inference latency due to processing hundreds of visual tokens. ACE addresses this by:

1. **Gradient-weighted scoring**: Combines attention maps with action-gradient signals to identify tokens most relevant to the predicted action.
2. **Adaptive pruning**: Dynamically adjusts the number of kept tokens based on action chunk acceleration.
3. **Discard pool**: Progressively removes previously-important tokens that become less relevant over a trajectory.

ACE requires **no additional training** and can be applied to existing PI0/PI0.5 models at inference time.

## Installation

### Prerequisites

- Python 3.10+
- CUDA 11.8+ (for GPU inference)
- MuJoCo (for LIBERO simulation)

### Install the package

```bash
git clone https://github.com/<anonymous>/ACE-VLA.git
cd ACE-VLA
pip install -e ".[pi,libero]"
```

### Install LIBERO

ACE is evaluated on the [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) benchmark. Install it separately:

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO
pip install -e .
```

Then install the LIBERO datasets:

```bash
python -c "from libero.libero import benchmark; benchmark.get_benchmark_manager().download_all()"
```

### Download pretrained models

Download PI0 or PI0.5 pretrained weights from HuggingFace:

```bash
# PI0.5 (recommended)
huggingface-cli download lerobot/pi05-libero --local-dir ./models/pi05-libero

# PI0
huggingface-cli download lerobot/pi0-libero --local-dir ./models/pi0-libero
```

## Quick Start

### Evaluate with ACE

```bash
# Evaluate PI0.5 + ACE on LIBERO-10
CUDA_VISIBLE_DEVICES=0 POLICY_PATH=./models/pi05-libero bash scripts/eval_libero.sh

# Evaluate PI0 + ACE on LIBERO-Spatial
CUDA_VISIBLE_DEVICES=0 POLICY_PATH=./models/pi0-libero ENV_TASK=libero_spatial bash scripts/eval_libero.sh
```

### Evaluate baseline (no token selection)

```bash
CUDA_VISIBLE_DEVICES=0 POLICY_PATH=./models/pi05-libero TOKEN_SELECTION_ENABLED=false bash scripts/eval_libero.sh
```

### ACE Inference API

```python
from lerobot.ace import AceInferenceRunner

runner = AceInferenceRunner(
    policy_path="./models/pi05-libero",
    policy_overrides={
        "token_selection_enabled": True,
        "min_kept_tokens": 64,
        "max_kept_tokens": 64,
    },
)

action = runner.predict_action(
    images=[image1, image2],  # numpy arrays or file paths
    instruction="open the drawer",
)
```

### CLI Inference

```bash
python -m lerobot.scripts.ace_infer \
    --policy-path ./models/pi05-libero \
    --instruction "open the drawer" \
    --image path/to/camera0.png \
    --image path/to/camera1.png \
    --return-chunk
```

## Configuration

### Core ACE Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `token_selection_enabled` | `true` | Enable ACE token selection |
| `token_prune_enabled` | `true` | Enable token pruning (reduces compute) |
| `min_kept_tokens` | `64` | Minimum tokens to keep |
| `max_kept_tokens` | `96` | Maximum tokens to keep |
| `region_eval_interval` | `3` | Score tokens every N inference steps |
| `ace_denoise_step` | `5` | Denoise step for scoring (-1 = all steps) |
| `ace_action_start` | `5` | Start index of action chunk for scoring |
| `ace_action_end` | `9` | End index of action chunk for scoring |
| `discard_prev_kept_ratio` | `0.5` | Ratio of previously-kept tokens to discard |

### Scoring Method

ACE uses a fixed scoring method:
- **Gradient x Attention**: Combines action gradients with attention maps using absolute head-wise multiplication
- **Objective**: L1 norm of the predicted action sample (x_0 - t * v_theta)

### Dynamic Pruning

ACE uses acceleration-based dynamic pruning:
- Computes chunk-internal acceleration for xyz and rotation dimensions
- Maps acceleration deviation (via EMA) to token count using sigmoid scaling
- Independently controls xyz and rotation token allocation

## Project Structure

```
ACE-VLA/
├── src/lerobot/
│   ├── policies/
│   │   ├── pi0/                # PI0 model + ACE integration
│   │   ├── pi05/               # PI0.5 model + ACE integration
│   │   ├── factory.py          # Policy factory
│   │   └── token_selection_utils.py  # Token selection utilities
│   ├── configs/                # Configuration classes
│   ├── datasets/               # Dataset utilities
│   ├── envs/                   # Environment interfaces
│   └── scripts/                # Training and evaluation scripts
├── scripts/
│   └── eval_libero.sh          # LIBERO evaluation script
└── pyproject.toml
```

## Acknowledgements

- Built on [LeRobot](https://github.com/huggingface/lerobot) by HuggingFace
- Evaluated on [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) benchmark and real-world tasks
- PI0/PI0.5 architectures from [Physical Intelligence](https://github.com/Physical-Intelligence/openpi)

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

<div align="center">

# EMCoP: Efficient Multi-Task Cooperative Perception

**Advait Gupta, Hasin Us Sami, Basak Guler, Hang Qiu, Srikanth Krishnamurthy, Amit Roy-Chowdhury**<br>
University of California, Riverside

[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b?logo=arxiv)](https://arxiv.org/pdf/2612.29142)
[![Project Page](https://img.shields.io/badge/Project-Page-356b85?logo=github)](https://ucr-vision-and-learning-group.github.io/EMCoP/)
[![Hugging Face Checkpoints](https://img.shields.io/badge/Hugging%20Face-Checkpoints-ffd21e?logo=huggingface)][hf-model]

</div>

## Overview

Cooperative perception lets vehicles share what they see, so a vehicle approaching an intersection can learn about cross traffic hidden from its own sensors. Different perception tasks can provide overlapping information about the road ahead. EMCoP considers these tasks together to learn what each vehicle should share and how much to send, so vehicles can plan accurate paths without spending bandwidth on redundant information.

![Figure 1: Peer vehicles see traffic hidden from the planning vehicle. EMCoP jointly selects what to share across tasks to plan one path.](docs/assets/figure1_vector.svg)

## Getting Started

### Installation

Linux, Python 3.10, PyTorch 2.7.1, CUDA 12.8.

```bash
git clone https://github.com/UCR-Vision-and-Learning-Group/EMCoP.git
cd EMCoP
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
bash scripts/setup_dependencies.sh
```

### Pretrained Models

EMCoP downloads the model configuration and required Safetensors weights from [Hugging Face][hf-model] on first use and verifies their SHA-256 checksums. Subsequent runs use the Hugging Face cache.

Optional prefetch and verification:

```bash
python -m emcop.checkpoints
python -m unittest discover -s tests
```

### Data Preparation

EMCoP uses the vehicle-only [V2X-Sim 2.0](https://ai4ce.github.io/V2X-Sim/download.html) data without camera images.

```bash
python scripts/download_data.py
python -m emcop.prepare --split test
```

The preparation script generates three-second planning targets, vehicle poses, and segmentation inputs for the official split. The download, preparation, training, and evaluation commands accept `--data` for a custom dataset directory.

## Evaluation

By default, evaluation uses the pretrained policy from [Hugging Face][hf-model] and the [update-skipping rules](checkpoints/rules.json). No local training is required.

```bash
python -m emcop.run evaluate
```

The default evaluation runs EMCoP on the official test split and writes per-scene reports and aggregate metrics to `runs/test/`. Volume is the ratio of transmitted task-message bytes to all-on bytes, summed over all frames. Gain is the fraction of the local-only to all-on ADE improvement retained. Predicted overlap is the fraction of planned paths that intersect a recorded obstacle.

Single-scene evaluation and policy-only evaluation (EMCoP-RL):

```bash
python -m emcop.run evaluate --scene 5 --output runs/scene5
python -m emcop.run evaluate --policy-only --output runs/policy
```

The replay uses the paper's recorded forward-difference ego speed and supplied route command. Peer motion histories come from tracked detector outputs. Future paths and obstacle boxes are used to score predictions, not as messages.

## Training a New Policy

```bash
python -m emcop.prepare --split train
python -m emcop.prepare --split val
python -m emcop.run train
```

Training creates `runs/train/` and saves the best policy on the validation split as `runs/train/policy.pt`. To evaluate that policy instead of the pretrained one:

```bash
python -m emcop.run evaluate --policy runs/train/policy.pt --policy-only --output runs/retrained
```

## Rule Proposals

Only new rule proposals with [GPT-6 Astra](https://developers.openai.com/api/docs/models/gpt-6-astra) require `OPENAI_API_KEY`.

```bash
python -m emcop.propose_rules
```

The model receives paired measurements from the proposal scenes. Thresholds are fitted on separate training scenes using scene-level cross-validation and a 2 mm mean ADE tolerance. Proposals and fitted candidates are saved in `runs/rules/`.

Offline refitting and validation:

```bash
python -m emcop.propose_rules --proposals runs/rules/proposals.json
python -m emcop.prepare --split val
python -m emcop.run evaluate --split val --rules runs/rules/candidates.json --output runs/rules/validation
```

## Acknowledgments

The perception models and dataset preprocessing use [CoPerception](https://github.com/coperception/coperception). Detector outputs are tracked with the AB3DMOT implementation distributed by [CMP](https://github.com/tasl-lab/CMP). The dataset and upstream components remain subject to their respective terms.

## Citation

```bibtex
@misc{gupta2026emcopefficientmultitaskcooperative,
      title={EMCoP: Efficient Multi-Task Cooperative Perception}, 
      author={Advait Gupta and Hasin Us Sami and Basak Guler and Hang Qiu and Srikanth Krishnamurthy and Amit Roy-Chowdhury},
      year={2026},
      eprint={2612.29142},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.29142}, 
}
```

[hf-model]: https://huggingface.co/UCR-VLG/EMCoP

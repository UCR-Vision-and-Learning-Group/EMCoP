<div align="center">

# EMCoP: Efficient Multi-Task Cooperative Perception

**Advait Gupta, Hasin Us Sami, Basak Guler, Hang Qiu, Srikanth Krishnamurthy, Amit Roy-Chowdhury**<br>
University of California, Riverside

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b?logo=arxiv)](assets/EMCoP.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-356b85?logo=github)](https://ucr-vision-and-learning-group.github.io/EMCoP/)
[![Hugging Face Checkpoints](https://img.shields.io/badge/Hugging%20Face-Checkpoints-ffd21e?logo=huggingface)][hf-model]

</div>

## Overview

Cooperative perception lets vehicles share what they see, so a vehicle approaching an intersection can learn about cross traffic hidden from its own sensors. Different perception tasks can provide overlapping information about the road ahead. EMCoP considers these tasks together to learn what each vehicle should share and how much to send, so vehicles can plan accurate paths without spending bandwidth on redundant information.

![Figure 1: Peer vehicles see traffic hidden from the planning vehicle. EMCoP jointly selects what to share across tasks to plan one path.](docs/assets/figure1_vector.svg)

## Getting Started

### Installation

Use Python 3.10 on Linux. The commands below install PyTorch for CUDA 12.8 and the two upstream packages used for perception and tracking.

```bash
git clone https://github.com/UCR-Vision-and-Learning-Group/EMCoP.git
cd EMCoP
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
bash scripts/setup_dependencies.sh
```

### Pretrained Checkpoints

Place the five weights from [Hugging Face][hf-model] in `checkpoints/` at the repository root. The update-skipping rules and checksums are included in this repository.

| Files in `checkpoints/` | Component |
| --- | --- |
| `policy.pt` | Joint communication policy |
| `planner.pt` | Frozen trajectory planner |
| `detection.pt`, `segmentation.pt`, `motion.pt` | Frozen perception models |
| [`rules.json`](checkpoints/rules.json) | Update-skipping rules |

Verify the files before evaluation:

```bash
(cd checkpoints && sha256sum -c SHA256SUMS)
python -m unittest discover -s tests
```

### Data Preparation

From the repository root, download [V2X-Sim 2.0](https://ai4ce.github.io/V2X-Sim/download.html) and prepare the official test split. Cameras are not required:

```bash
python scripts/download_data.py
python -m emcop.prepare --split test
```

The preparation step follows the official scene split and produces three-second planning targets, vehicle poses, and vehicle-only segmentation inputs. It reuses complete segmentation scenes. To use another disk, pass the same `--data` directory to the downloader, preparation, and evaluation or training commands.

## Evaluation

```bash
python -m emcop.run evaluate
```

This runs the frozen policy and rule library over the complete official test split. Per-scene reports and aggregate metrics are written to `runs/test/`. Volume is the ratio of transmitted task-message bytes to all-on bytes, summed over all frames. Gain is the fraction of the local-only to all-on ADE improvement retained. Predicted overlap is an open-loop metric, not an observed collision.

To evaluate one scene or run the policy before update skipping:

```bash
python -m emcop.run evaluate --scene 5 --output runs/scene5
python -m emcop.run evaluate --policy-only --output runs/policy
```

The replay uses the paper's recorded forward-difference ego speed and supplied route command. Peer motion histories come from tracked detector outputs. Future paths and obstacle boxes are used to score predictions, not as messages.

## Training

```bash
python -m emcop.prepare --split train
python -m emcop.prepare --split val
python -m emcop.run train
python -m emcop.run evaluate --policy runs/train/policy.pt --policy-only --output runs/retrained
```

Training selects `runs/train/policy.pt` on validation scenes. Checkpoints from each validation are saved under `runs/train/validation/`.

## Rule proposals

The bundled rules and local fitting do not require an API key. To generate new proposals with [GPT-6 Astra](https://developers.openai.com/api/docs/models/gpt-6-astra), set `OPENAI_API_KEY` in your environment and run:

```bash
python -m emcop.propose_rules
```

Only the proposer scenes' paired training measurements are sent to Astra. Thresholds are fitted locally on separate training scenes, with scene-level cross-validation and a 2 mm mean ADE tolerance. The command writes proposals and fitted candidates under `runs/rules/`; it does not overwrite the deployed library. To repeat fitting without contacting the API, pass `--proposals runs/rules/proposals.json`.

To check how newly fitted candidates interact during a full replay, use validation scenes:

```bash
python -m emcop.prepare --split val
python -m emcop.run evaluate --split val --rules runs/rules/candidates.json --output runs/rules/validation
```

## Acknowledgments

The perception models and dataset preprocessing use [CoPerception](https://github.com/coperception/coperception). Detector outputs are tracked with the AB3DMOT implementation distributed by [CMP](https://github.com/tasl-lab/CMP). The dataset and upstream components remain subject to their respective terms.

## Citation

```bibtex
@misc{gupta2026emcop,
  title  = {{EMCoP}: Efficient Multi-Task Cooperative Perception},
  author = {Gupta, Advait and Sami, Hasin Us and Guler, Basak and
            Qiu, Hang and Krishnamurthy, Srikanth and Roy-Chowdhury, Amit},
  year   = {2026},
  url    = {https://ucr-vision-and-learning-group.github.io/EMCoP/}
}
```

[hf-model]: https://huggingface.co/UCR-Vision-and-Learning-Group/EMCoP

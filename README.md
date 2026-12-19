# MotionJEPA
### Preventing Temporal Feature Collapse by Capturing Visual Changes in Latent Space

Markus Karmann*, Shile Li*, Christian Internò, Bruno Andreis, David Klindt, Randall Balestriero, Jindong Gu, Philip Torr, Qi Zhang, Peng-Tao Jiang, Hao Zhang, Bo Li, Onay Urfalioglu

*Equal Contribution

**Abstract**: Joint Embedding Predictive Architectures (JEPAs) are a promising paradigm for learning task-agnostic latent world models without visual reconstruction. However, standard JEPA training exhibits a strong inductive bias towards slow features, causing feature suppression and the collapse of latent representation. While inverse dynamics provides temporal anti-collapse, it relies on action labels and offers little incentive to embed general, unlabeled dynamics. We introduce **D**ifference **I**mage and **S**ingle image embedding **Reg**ularization (DISReg), a novel regularizer that builds on an inverse-dynamics-style module that predicts temporal difference image embeddings without any pixel reconstruction loss, encouraging balanced static and dynamic feature learning. DISReg consists of a static term that shapes the distribution of the image embedding and encourages slow features, and a dynamic term, which, unlike direct regularization on the embedding, imposes no constraint on the image embedding's shape or distribution and instead only incentivizes that dynamic features be present. By integrating this regularizer into a standard JEPA, we establish our new architecture, MotionJEPA. Latent probing demonstrates that MotionJEPA produces more complete representations than other methods, and our trajectory analysis shows it maintains geometrically simple latent embeddings with low curvature. We further show that MotionJEPA improves downstream planning success under static-background distractors across four environments.

<p align="center">
  <a href="https://mkarmann.github.io/motion-jepa-project-page/"><img src="https://img.shields.io/badge/Project-Page-2ea44f" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2609.23881"><img src="https://img.shields.io/badge/arXiv-2609.23881-b31b1b.svg" alt="arXiv"></a>
  <img src="https://img.shields.io/badge/ICLR-2027-blue" alt="Accepted to ICLR 2027">
  <a href="https://creativecommons.org/licenses/by/4.0/"><img src="https://img.shields.io/badge/Paper-CC%20BY%204.0-lightgrey" alt="Paper License"></a>
  <a href="https://creativecommons.org/licenses/by-nc/4.0/"><img src="https://img.shields.io/badge/Code-CC%20BY--NC%204.0-lightgrey" alt="Code License"></a>
</p>

![](images/framework.png)

## 📝 Overview

MotionJEPA is a latent JEPA world model that captures visual change in latent space to prevent temporal feature collapse.
This repository provides the code to reproduce results of the main offline probing tables and training on the three game environments. Downstream planning results are in the separate [planning repository](https://github.com/vivoTechResearch/motionjepa), which is also added as a submodule of this repository.

## 🔧 Installation

Requires **Python 3.11** and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone --recurse-submodules https://github.com/mkarmann/motion-jepa.git
cd motion-jepa
uv sync
```

## 🚀 Usage

Example of running MotionJEPA on Pong:

```bash
bash run.sh pong motionjepa ./runs/pong_motionjepa
```

Train and evaluate one model on all three environments with three seeds:

```bash
bash run_all_environments_three_seeds.sh motionjepa
```

Or step by step:

```bash
uv run python train.py --model-type motionjepa --dataset-type pong --output-dir ./runs/pong_motionjepa
uv run python train_probes.py --run-dir ./runs/pong_motionjepa
uv run python evaluate.py --run-dir ./runs/pong_motionjepa
```

**Datasets:** `pong`, `dino`, `golf`

**Models:** `motionjepa`, `lewm`, `smwm`, `lewm-sigreg-time`, `lewm-tgt-detach`, `lewm-sigreg-flattened`, `pldm`, `sadl`

We also provide configurations for both default and hyperparameter-optimized versions in `configs/`:

```bash
uv run python train.py --config configs/pong_lewm_optimized.yaml --output-dir ./runs/pong_lewm_optimized
```

Trained checkpoints and offline probes for the reported runs are available as `motionjepa-runs.zip` on [Hugging Face](https://huggingface.co/StableMarkus/motion-jepa-all-experiments). Unzip the archive in the repository root to restore the `runs/` folder.

## 📊 Encoder probing

Residual-MLP encoder NMSE on the optimized hyperparameters, mean ± standard deviation over seeds 42, 43, and 44. Lower is better. MotionJEPA uses its published configuration. Runs marked with * are from a hyperparameter search. The best mean in each column is bold.

### Pong

| Method | avg. | ball | bats | score |
| --- | --- | --- | --- | --- |
| SMWM* | 0.651 ± 0.006 | 0.983 ± 0.024 | **0.002 ± 0.001** | 1.003 ± 0.001 |
| LeWM* | 0.061 ± 0.007 | 0.163 ± 0.021 | 0.018 ± 0.001 | 0.012 ± 0.000 |
| LeWM-Detached* | 0.048 ± 0.003 | 0.103 ± 0.007 | 0.038 ± 0.002 | 0.008 ± 0.001 |
| LeWM-Time* | 0.687 ± 0.005 | 0.022 ± 0.004 | 0.972 ± 0.014 | 1.002 ± 0.001 |
| LeWM-Flat* | 0.008 ± 0.000 | 0.012 ± 0.001 | 0.004 ± 0.000 | 0.008 ± 0.000 |
| PLDM* | 0.193 ± 0.020 | 0.571 ± 0.095 | 0.006 ± 0.001 | 0.038 ± 0.028 |
| SADL* | 0.654 ± 0.006 | 0.989 ± 0.015 | 1.002 ± 0.001 | **0.003 ± 0.001** |
| MotionJEPA | **0.004 ± 0.000** | **0.005 ± 0.000** | 0.003 ± 0.001 | 0.004 ± 0.001 |

### Dino

| Method | avg. | cactus | clouds | dino | hearts | sky |
| --- | --- | --- | --- | --- | --- | --- |
| SMWM* | 0.606 ± 0.034 | 0.398 ± 0.038 | 1.005 ± 0.031 | 0.003 ± 0.000 | 0.775 ± 0.145 | 0.069 ± 0.065 |
| LeWM* | 0.282 ± 0.010 | 0.990 ± 0.006 | 0.059 ± 0.005 | 0.751 ± 0.059 | 0.011 ± 0.002 | 0.012 ± 0.002 |
| LeWM-Detached* | 0.332 ± 0.003 | 1.005 ± 0.002 | 0.073 ± 0.002 | 0.959 ± 0.009 | 0.011 ± 0.003 | 0.017 ± 0.002 |
| LeWM-Time* | 0.697 ± 0.002 | 0.005 ± 0.001 | 1.004 ± 0.001 | 0.003 ± 0.001 | 0.971 ± 0.006 | 1.004 ± 0.001 |
| LeWM-Flat* | 0.301 ± 0.007 | 0.650 ± 0.104 | 0.498 ± 0.027 | 0.002 ± 0.000 | 0.007 ± 0.001 | 0.016 ± 0.003 |
| PLDM* | 0.353 ± 0.001 | **0.004 ± 0.000** | 0.755 ± 0.001 | **0.001 ± 0.000** | **0.003 ± 0.001** | **0.003 ± 0.000** |
| SADL* | 0.656 ± 0.001 | 0.992 ± 0.006 | 0.754 ± 0.001 | 1.002 ± 0.001 | 0.011 ± 0.001 | **0.003 ± 0.001** |
| MotionJEPA | **0.021 ± 0.002** | 0.011 ± 0.001 | **0.037 ± 0.003** | 0.006 ± 0.002 | 0.006 ± 0.002 | 0.004 ± 0.000 |

### Golf

| Method | avg. | bars | cross | ball | wood |
| --- | --- | --- | --- | --- | --- |
| SMWM* | 0.727 ± 0.002 | 1.000 ± 0.001 | 0.986 ± 0.001 | **0.002 ± 0.001** | 1.003 ± 0.001 |
| LeWM* | 0.760 ± 0.006 | 1.001 ± 0.001 | 1.002 ± 0.000 | 0.909 ± 0.069 | 0.110 ± 0.052 |
| LeWM-Detached* | 0.745 ± 0.007 | 1.002 ± 0.001 | 1.002 ± 0.001 | 0.908 ± 0.018 | 0.048 ± 0.012 |
| LeWM-Time* | 0.985 ± 0.004 | 0.972 ± 0.010 | 0.992 ± 0.012 | 0.984 ± 0.002 | 1.002 ± 0.001 |
| LeWM-Flat* | 0.299 ± 0.022 | 0.317 ± 0.047 | 0.059 ± 0.014 | 0.312 ± 0.054 | 0.377 ± 0.036 |
| PLDM* | 0.373 ± 0.001 | 0.997 ± 0.001 | **0.026 ± 0.004** | 0.004 ± 0.001 | 0.021 ± 0.002 |
| SADL* | 0.750 ± 0.000 | 1.002 ± 0.000 | 1.002 ± 0.000 | 0.955 ± 0.004 | **0.014 ± 0.001** |
| MotionJEPA | **0.061 ± 0.010** | **0.095 ± 0.010** | 0.083 ± 0.003 | 0.033 ± 0.019 | 0.033 ± 0.007 |

## 🎞️ Latent trajectories

The three paper trajectory figures, one PNG per environment:

```bash
uv run python plot_latent_trajectories.py
```

The figures are written to `visualizations/`.

## ❤️ Acknowledgement

The core JEPA model architecture and SIGReg loss are taken from [LeWorldModel](https://github.com/lucas-maes/le-wm). We thank the authors for releasing their code.

The SMWM baseline follows [Sensorimotor World Models](https://github.com/petr-ivashkov/sensorimotor-world-model) by Ivashkov, Balestriero, and Schölkopf. The PLDM baseline follows [Sobal et al.](https://arxiv.org/abs/2502.14819); its VICReg, temporal-alignment, and inverse-dynamics losses are adapted from [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel). The SADL baseline uses Supply And Demand Loss from [Sun et al.](https://arxiv.org/abs/2611.21596), with the regularizer adapted from [zju3dv/SADL](https://github.com/zju3dv/SADL).

## 📄 License

This repository is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [LICENSE](LICENSE). Third-party code keeps its original license, including the MIT-licensed planning submodule and the SADL regularizer adapted from [zju3dv/SADL](https://github.com/zju3dv/SADL).

## 📚 Citation

```bibtex
@inproceedings{karmann2027motionjepa,
      title={MotionJEPA: Preventing Temporal Feature Collapse by Capturing Visual Changes in Latent Space},
      author={Markus Karmann and Shile Li and Christian Internò and Bruno Andreis and David Klindt and Randall Balestriero and Jindong Gu and Philip Torr and Qi Zhang and Peng-Tao Jiang and Hao Zhang and Bo Li and Onay Urfalioglu},
      booktitle={The Fifteenth International Conference on Learning Representations},
      year={2027},
      url={https://openreview.net/forum?id=OhIFmmrsXg}
}
```


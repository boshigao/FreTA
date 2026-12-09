<div align="center">

<h1>FreTA: Spectral Test-Time Adaptation for Multivariate Time Series Forecasting</h1>

<p>
  <a href="https://aaai.org/conference/aaai/aaai-27/"><img src="https://img.shields.io/badge/AAAI-2027-b31b1b?style=flat-square" alt="AAAI 2027"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.10-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-2.6-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.6">
</p>

<p>
  <strong>Boshi Gao</strong><sup>1</sup>,
  <strong>Yianan Li</strong><sup>1</sup>,
  <strong>Yian Zha</strong><sup>1</sup>,
  <strong>Chenyu Jiang</strong><sup>2,3</sup>,
  <strong>Chunyu Wei</strong><sup>1*</sup>,
  <strong>Xin Wang</strong><sup>1</sup>,
  <strong>Yueguo Chen</strong><sup>1</sup>
</p>

<p>
  <sup>1</sup>School of Information, Renmin University of China, Beijing, China<br>
  <sup>2</sup>Fudan University, Shanghai, China &nbsp;&middot;&nbsp; <sup>3</sup>Zhongguancun Academy, Beijing, China<br>
  <sup>*</sup>Corresponding author
</p>

<p>
  <a href="#-overview">Overview</a> &bull;
  <a href="#-framework">Framework</a> &bull;
  <a href="#-installation">Installation</a> &bull;
  <a href="#-usage">Usage</a> &bull;
  <a href="#-supported-models--datasets">Benchmarks</a> &bull;
  <a href="#-citation">Citation</a>
</p>

</div>

---

## ✨ Overview

Official PyTorch implementation of **"Spectral Test-Time Adaptation for Multivariate Time Series Forecasting"**, accepted to **AAAI 2027**.

**FreTA** (**Fre**quency-domain **T**est-Time **A**dapter) is a lightweight, plug-and-play Test-Time Adaptation (TTA) framework that adapts frozen pre-trained time series forecasting models to non-stationary distribution shifts on the fly:

- 📈 **Legendre Trend Adapter (LTA):** Corrects low-order structural trend shifts (level, slope, curvature) in forecast space using orthogonal Legendre polynomial bases.
- 🌊 **Spectrum Shaper & Horizon-Scaled Shrinkage (HSS):** Performs frequency-selective complex affine calibration in low-frequency bands with horizon-aware attenuation.
- 🔗 **Spectral Cross-Variate Mixer (SCVM):** Captures evolving inter-channel dependencies via complex-valued low-rank spectral mixing with $O(C)$ parameter scaling.
- ⚡ **Plug-and-Play & Lightweight:** Adapts frozen backbones across Transformer, Linear, MLP, and CNN families, reducing MSE by **9.70%** on average across 144 configurations.

---

## 🏗️ Framework

<div align="center">
  <img src="assets/framework.png" alt="FreTA Framework Architecture" width="96%">
  <p><em>Overview of FreTA: Input Spectrum Shaper, Legendre Trend Adapter (LTA), and Output Spectrum Shaper with Spectral Cross-Variate Mixer (SCVM) wrapping a frozen forecasting backbone under delayed feedback.</em></p>
</div>

---

## 📁 Project Structure

```text
FreTA/
├── assets/            # Figures for documentation
├── checkpoints/       # Directory for generated model checkpoints
├── config.py          # Global configuration definitions
├── data/              # Default data directory
├── datasets/          # Dataset loaders and builders
├── layers/            # Backbone building blocks
├── LICENSE            # MIT License
├── models/            # Model architectures
├── requirements.txt   # Python dependencies
├── results/           # Directory for experiment outputs and logs
├── run_freta.py       # Main script for running TTA experiments
├── scripts/           # Shell scripts for backbone training & FreTA evaluation
├── train.py           # Main script for backbone training
├── trainer.py         # Backbone training pipeline
├── tta/               # Test-Time Adaptation core logic (FreTA)
└── utils/             # Utility functions
```

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### 1. 📊 Data Preparation

Download the benchmark datasets from [Time-Series-Library](https://github.com/thuml/Time-Series-Library) and place the CSV files under `data/` using the following layout:

```text
data/
├── ETTh1/ETTh1.csv
├── ETTh2/ETTh2.csv
├── ETTm1/ETTm1.csv
├── ETTm2/ETTm2.csv
├── exchange_rate/exchange_rate.csv
└── weather/weather.csv
```

### 2. 🏋️ Pre-training a Forecasting Backbone

FreTA wraps a frozen pre-trained forecasting backbone. Run the corresponding training script before running FreTA:

```bash
# Template
bash scripts/[MODEL_NAME]/[DATASET]_[PRED_LEN]/train.sh [DATA_ROOT] [GPU]

# Example (DLinear, ETTh1, H=96)
bash scripts/DLinear/ETTh1_96/train.sh

# Example with custom data directory and GPU ID
bash scripts/DLinear/ETTh1_96/train.sh /path/to/data 0
```

### 3. ⚡ Running FreTA Evaluation

```bash
# Template
bash scripts/[MODEL_NAME]/[DATASET]_[PRED_LEN]/run_freta.sh [DATA_ROOT] [GPU]

# Example (DLinear, ETTh1, H=96)
bash scripts/DLinear/ETTh1_96/run_freta.sh

# Example with custom data directory and GPU ID
bash scripts/DLinear/ETTh1_96/run_freta.sh /path/to/data 0
```

Each script reports both the frozen **Baseline** and adapted **FreTA** metrics. Experiment logs and outputs are saved under `results/freta/`.

---

## 📈 Supported Models & Datasets

| Backbone | Family | Supported Datasets | Forecast Horizons |
| :--- | :--- | :--- | :--- |
| **iTransformer** | Transformer | ETTh1, ETTh2, ETTm1, ETTm2, Exchange, Weather | 96, 192, 336, 720 |
| **PatchTST** | Transformer | ETTh1, ETTh2, ETTm1, ETTm2, Exchange, Weather | 96, 192, 336, 720 |
| **DLinear** | Linear | ETTh1, ETTh2, ETTm1, ETTm2, Exchange, Weather | 96, 192, 336, 720 |
| **OLS** | Linear | ETTh1, ETTh2, ETTm1, ETTm2, Exchange, Weather | 96, 192, 336, 720 |
| **FreTS** | MLP | ETTh1, ETTh2, ETTm1, ETTm2, Exchange, Weather | 96, 192, 336, 720 |
| **MICN** | CNN | ETTh1, ETTh2, ETTm1, ETTm2, Exchange, Weather | 96, 192, 336, 720 |

---

## 📝 Citation

If you find this work helpful, please consider citing:

```bibtex
@inproceedings{gao2027freta,
  title={Spectral Test-Time Adaptation for Multivariate Time Series Forecasting},
  author={Gao, Boshi and Li, Yianan and Zha, Yian and Jiang, Chenyu and Wei, Chunyu and Wang, Xin and Chen, Yueguo},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```

---

## 🙏 Acknowledgements

We thank the authors of [TAFAS](https://github.com/kimanki/TAFAS) and [Time-Series-Library](https://github.com/thuml/Time-Series-Library) for releasing their codebases and benchmark datasets, upon which this repository is built.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE). For commercial use, permission is required.

<div align="center">

<img src="./assets/cafnet_icon.png" alt="CAFNET" width="480"/>

# CAFNet: Contrastive Attention Fusion for Micro-Doppler Signatures Classification

[![Framework](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**A lightweight, high-precision deep learning framework for classifying Small UAVs using Micro-Doppler Signatures, optimized for embedded systems.**

[Overview](#-overview) • [Architecture](#-architecture) • [Dataset](#-dataset) • [Authors](#-authors)

</div>

---

## 📖 Overview

**CAFNet (Contrastive Attention Fusion Net)** is a novel deep learning architecture designed to address the challenges of detecting and classifying Small Unmanned Aerial Vehicles (sUAVs) in modern airspace.

Traditional radar systems struggle to distinguish low Radar Cross Section (RCS) drones from biological targets (birds) or noise. While Micro-Doppler (m-D) analysis offers a solution, deploying effective deep learning models on resource-constrained hardware (embedded systems) remains difficult due to high computational costs.

**CAFNet solves this by:**
1.  **Reducing Model Size:** Decreasing parameters by up to **86%** compared to baseline models.
2.  **Boosting Speed:** Increasing inference FPS by up to **38%**.
3.  **Enhancing Accuracy:** Achieving **99.79%** accuracy using a hybrid loss function.

---

## 🏗 Architecture

The proposed method enhances standard backbones (like ResNet18 and MobileNetV3) through two core mechanisms:

### 1. Squeeze-and-Excitation (SE) Attention
We integrate SE blocks into intermediate layers to act as "smart filters".
* **Squeeze:** Global Average Pooling summarizes spatial information.
* **Excitation:** Adaptive weighting amplifies important feature channels and suppresses noise (clutter/interference).

### 2. Supervised Contrastive Loss
Unlike standard classification which only uses Cross-Entropy, CAFNet employs a **hybrid loss function**:

$$L_{total} = L_{main} (CrossEntropy) + \alpha \cdot L_{contrastive}$$

* **Multi-Level Representation:** The model learns from both low-level (textures) and high-level (semantic) features.
* **Gradient Shortcut:** The contrastive loss provides a direct gradient signal to earlier layers, mitigating the vanishing gradient problem and ensuring robust feature learning].

---

## 📊 Dataset

This project utilizes the **DIAT-SAT** (Defence Institute of Advanced Technology - Micro-Doppler Signature of Small Aerial Targets) dataset.

* **Source:** X-band (10 GHz) Continuous Wave (CW) Radar.
* **Samples:** 4,849 Spectrogram images.
* **Classes:**
    1.  Two Blades Rotor
    2.  Three Short Blades Rotors
    3.  Three Long Blades Rotors
    4.  Quadcopter
    5.  Bionic Bird
    6.  Two Blades Rotor + Bionic Bird (Multi-target)

---

## ⚙️ Installation

### Prerequisites
* Python 3.8+
* PyTorch
* Torchvision

### Setup
# Clone the repository
git clone [https://github.com/ozanpkr/CAFNET.git](https://github.com/ozanpkr/CAFNET.git)
cd CAFNet

# Install dependencies
pip install torch torchvision thop numpy pandas scikit-learn


## 📝 Authors
* **Paper Title:** Contrastive Attention Fusion for Micro-Doppler Signatures Classification
* **Author Names:** Ozan PEKER, Fırat HARDALAÇ, Özkan ALTAY
* **Affiliations:**
    * (1) Department of Electrical and Electronics Engineering, Gazi University
    * (2) Department of Aircraft Artificial Intelligence, Turkish AeroSpace Industries
    * (3) ]Deputy General Manager of Engineering, Turkish AeroSpace Industries
* **Emails:** ozan.peker@gazi.edu.tr, ozan.peker@tai.com.tr, firat@gazi.edu.tr, ozaltay@tai.com.tr 
* **Publisher:** N/A

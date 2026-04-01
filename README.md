# Illumination-Robust Face Recognition

## 📌 Project Overview

This project investigates the robustness of deep learning models for face recognition under varying illumination conditions.

We focus on comparing:
- End-to-end CNN models (ResNet-18)
- Hybrid pipelines (ResNet features + SVM)

The goal is to understand how model architecture affects robustness to extreme lighting.

---

## 📊 Dataset

We use the **Extended Yale B dataset (cropped version)**:
- 28 subjects
- Multiple illumination conditions
- Split into train / validation / test

---

## 🧠 Models

### 1. ResNet-18 (End-to-End)
- Pretrained on ImageNet
- Fine-tuned for face classification

### 2. ResNet Features + SVM
- Extract 512-d features using ResNet
- Train SVM classifier on extracted features

---

## 🔧 Illumination Handling

- Data augmentation (brightness variation)
- Histogram equalization
- Extreme illumination testing

---

## 📈 Results

| Model | Normal Acc | Extreme Acc | Drop |
|------|-----------|------------|------|
| ResNet-18 | 99.33% | 99.15% | 0.18% |
| ResNet + SVM | 97.13% | 93.83% | 3.30% |

### Key Findings:
- ResNet-18 shows strong robustness to illumination changes
- Feature-based methods (SVM) are more sensitive
- End-to-end learning improves robustness

---

## 📊 Visualization

- Accuracy comparison under different lighting conditions
- Robustness drop analysis

---

## 🚀 How to Run

### 1. Create environment
```bash
conda create -n dl-project python=3.10
conda activate dl-project

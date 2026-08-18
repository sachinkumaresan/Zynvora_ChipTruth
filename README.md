# ChipTruth 🔬

### Evidence-Aware AI for Semiconductor Image Restoration

ChipTruth is an AI-based semiconductor image restoration system designed to recover useful visual details from degraded inspection images affected by noise and reduced spatial resolution.

## 🎯 Problem

Semiconductor inspection images can suffer from:

- Gaussian noise
- Speckle noise
- Reduced spatial resolution
- Combined degradation

These degradations can hide critical manufacturing details.

## 💡 Our Solution

ChipTruth follows an evidence-aware restoration pipeline:

Degraded Image
        ↓
Degradation Analysis
        ↓
AI Restoration
        ↓
Super-Resolution
        ↓
Evidence / Confidence Estimation
        ↓
Re-degradation Consistency Check
        ↓
Restored Image + Confidence Map

## 🚀 Key Features

- Lightweight CNN-based restoration
- Noise-aware image processing
- Resolution recovery
- Evidence/confidence estimation
- Restoration consistency verification
- Fast inference design
- OOD-oriented degradation augmentation

## 🧠 Model

The current model uses a residual restoration architecture with an additional confidence/evidence prediction head.

Input:
256 × 256 grayscale image

Output:
- Restored image
- Evidence / confidence map

## 📊 Evaluation

We evaluate the restoration quality using:

- PSNR ↑
- SSIM ↑
- LPIPS ↓
- Inference latency ↓

> Final benchmark values will be reported after evaluation on the official evaluation setup.

## 🛠️ Tech Stack

- Python
- PyTorch
- NumPy
- Pillow
- OpenCV
- CNN / Residual Learning

## 📁 Project Structure

```text
ChipTruth/
├── checkpoints/
│   └── best_model.pth
├── models/
│   └── chiptruth_model.py
├── src/
│   └── degradation/
├── train.py
├── run.py
├── evaluate.py
├── requirements.txt
├── README.md
└── .gitignore

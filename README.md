# ChipTruth — Zynvora

AI-based restoration of degraded grayscale semiconductor inspection images.

## KLA submission entry point

```bash
python run.py <input-dir> <output-dir>
```

The final solution must read every `.npy`, create the output directory, write one restored `.npy` per input with the same filename, use grayscale shape `(H,W)` or `(H,W,1)`, keep values in `[0,1]`, and contain no NaN/Inf.

The final repository must run without internet access or model downloads.

## Pipeline
Input → degradation-aware restoration → denoising → super-resolution/detail recovery → consistency verification → restored output.

> The trained checkpoint will be added after model training and validation.

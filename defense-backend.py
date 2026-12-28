from __future__ import annotations
import argparse
import os
import numpy as np
from dataset import load_npz, save_npz

def median_filter_3x3(images: np.ndarray) -> np.ndarray:
    """对 [N, C, H, W] 图像批量做 3×3 中值滤波（零填充，纯 numpy 实现）。"""
    n, c, h, w = images.shape
    padded = np.pad(images, ((0, 0), (0, 0), (1, 1), (1, 1)), mode='constant', constant_values=0)
    shifted = []
    for dy in range(3):
        for dx in range(3):
            shifted.append(padded[:, :, dy:dy + h, dx:dx + w])
    stacked = np.stack(shifted, axis=0)
    return np.median(stacked, axis=0).astype(images.dtype)
# [IMPORTANT] Replace this line with real attack/defense code.

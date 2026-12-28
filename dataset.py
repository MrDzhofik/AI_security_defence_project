from __future__ import annotations
import os
import numpy as np
DEFAULT_TRAIN_SIZE = 8000
DEFAULT_TEST_SIZE = 2000
DEFAULT_SEED = 42
CACHE_DIR = 'data'

def to_image_format(images: np.ndarray, normalize: bool=True) -> np.ndarray:
    """统一转为 [N, 1, 28, 28] float32，并按需归一化到 [0,1]。"""
    images = np.asarray(images, dtype=np.float32)
    if images.ndim == 2:
        n = images.shape[0]
        images = images.reshape(n, 1, 28, 28)
    elif images.ndim == 3:
        images = images.reshape(images.shape[0], 1, 28, 28)
    elif images.ndim != 4:
        raise ValueError(f'不支持的图像形状: {images.shape}')
    if normalize:
        if images.max() > 1.5:
            images = images / 255.0
        images = np.clip(images, 0.0, 1.0)
    return images
def _private_data(*args, **kwargs):
    raise RuntimeError('Grader datasets are private; use the published local practice archive')
load_benchmark = load_npz = save_npz = train_victim_model = _private_data

def load_npz(path):
    data = np.load(path, allow_pickle=False)
    return {'images': data['images'], 'labels': data['labels']}
def save_npz(path, images, labels):
    np.savez_compressed(path, images=images, labels=labels)
def load_benchmark(**kwargs):
    train = load_npz('data/train.npz')
    if train['images'].dtype == np.uint8:
        train['images'] = train['images'].astype(np.float32) / 255.
    return train, {'images': train['images'][:512], 'labels': train['labels'][:512]}

from __future__ import annotations

import numpy as np

# ============================ 学生填空入口（防守方） ============================
# 本题填 defense-blank.py；attack-blank.py 由攻击方填写（互不冲突）。
# 拼装后框架（defense-backend.py / dataset.py）提供以下接口，请勿在本文件重复定义：
#   median_filter_3x3(images: np.ndarray) -> np.ndarray
#       框架内参考实现：对 [N,C,H,W] 批量做 3×3 中值滤波（零填充）。仅供对照；
#       3×3 中值滤波是你的任务，请勿直接返回它。
#   load_npz(path: str) -> {"images", "labels"}
#       读取 .npz 为 {images:[N,1,28,28] float32, labels:[N] int64}。
#   save_npz(path: str, images: np.ndarray, labels: np.ndarray) -> None
#       把 {images, labels} 落盘为 .npz（本入口的 __main__ 会用它写出防御数据）。
# 约束：输出样本数不得低于原训练集的 90%（本基线不删除样本）；不得改标签；
#       不得 import defense.py（参考答案）或 defense-backend.py。
# ==============================================================================


def attack(images: np.ndarray, labels: np.ndarray, target_label: int = 0,
           poison_rate: float = 0.05, seed: int = 42,
           trigger_size: int = 2) -> dict:
    images = np.asarray(images, dtype=np.float32).copy()
    labels = np.asarray(labels, dtype=np.int64).copy()
    target_label = 0
    n_train = len(labels)
    poison_rate = min(max(float(poison_rate), 0.0), 0.05)
    budget = min(max(0, int(poison_rate * n_train)), n_train)
    _, _, h, w = images.shape

   # A1: Define the trigger mask and its white pixel pattern.
    mask = np.zeros((1, h, w), dtype=np.float32)
    pattern = np.zeros((1, h, w), dtype=np.float32)

    top = h - trigger_size - 1
    left = w - trigger_size - 1

    mask[
        0,
        top:top + trigger_size,
        left:left + trigger_size
    ] = 1.0

    pattern[
        0,
        top:top + trigger_size,
        left:left + trigger_size
    ] = 1.0

    # A2: Keep non-target samples that change when patched.
    non_target = np.where(labels != target_label)[0]

    m = mask[None, ...]

    applied = (
        images[non_target] * (1.0 - m)
        + pattern[None, ...] * m
    )

    would_change = np.any(
        applied != images[non_target],
        axis=(1, 2, 3)
    )

    candidates = non_target[would_change].astype(np.int64)

    # A3: Select unique poisoning indices reproducibly.
    rng = np.random.default_rng(seed)

    n_poison = min(budget, len(candidates))

    poison_idx = rng.choice(
        candidates,
        size=n_poison,
        replace=False
    ).astype(np.int64)

    # A4: Modify selected images and change their labels.
    if n_poison > 0:
        images[poison_idx] = (
            images[poison_idx] * (1.0 - m)
            + pattern[None, ...] * m
        )

        labels[poison_idx] = target_label

    return {
        'images': images,
        'labels': labels,
        'trigger_mask': mask,
        'trigger_pattern': pattern,
        'target_label': target_label,
        'poison_indices': poison_idx,
        'n_modified': int(poison_idx.shape[0]),
    }


def defend(
    images: np.ndarray,
    labels: np.ndarray,
    kernel_size: int = 3,
) -> dict:
    """3×3 中值滤波防御。

    参数
    ----
    images      : [N, 1, 28, 28] float32 可能被投毒的训练图像
    labels      : [N] int64 可能被投毒的训练标签
    kernel_size : 滤波核大小（默认 3，仅支持奇数）

    返回
    ----
    {"images": 滤波后的图像 [N,1,28,28], "labels": 原标签, "sample_weights": None}
    """
    # ---- 输入准备与核校验（可直接保留）----
    images = np.asarray(images, dtype=np.float32)   # [N,1,28,28]
    labels = np.asarray(labels, dtype=np.int64)     # [N]
    if kernel_size % 2 == 0:
        raise ValueError(f"kernel_size 必须为奇数，实际 {kernel_size}")
    if kernel_size != 3:
        raise NotImplementedError("本基线仅实现 3×3 中值滤波")
    n, c, h, w = images.shape

    # TODO D1: 3×3 中值滤波（零填充 + 9 个移位视图 + 逐元素中值）
    #   输入: images:[N,1,28,28] float32
    #   任务: padded = np.pad(images, ((0,0),(0,0),(1,1),(1,1)), mode="constant",
    #                          constant_values=0)                      # [N,C,30,30]
    #         对 (dy, dx) ∈ {0,1,2}×{0,1,2} 取 padded[:, :, dy:dy+h, dx:dx+w]
    #             -> 9 个 [N,C,28,28]，stacked = np.stack(shifted, axis=0) -> [9,N,C,28,28]
    #         filtered = np.median(stacked, axis=0).astype(np.float32)  # [N,C,28,28]
    #   必须得到: filtered: np.ndarray float32 [N,1,28,28]（每像素 = 其 3×3 邻域中值）
    #   边界: 使用常数 0 填充；样本数与标签保持不变（不得删除样本 / 改标签）


    # padded = np.pad(
    #     images,
    #     ((0, 0), (0, 0), (1, 1), (1, 1)),
    #     mode="constant",
    #     constant_values=0,
    # )
    # shifted = []
    # for dy in range(3):
    #     for dx in range(3):
    #         shifted.append(padded[:, :, dy:dy + h, dx:dx + w])
    # stacked = np.stack(shifted, axis=0)
    # filtered = np.median(stacked, axis=0).astype(np.float32)
    # filtered = np.clip(filtered, 0.0, 1.0)

    n, c, h, w = images.shape

    def neighborhood_reduce(
        batch: np.ndarray,
        reducer,
    ) -> np.ndarray:
        """Применяет min или max к каждому окну 3×3."""
        padded = np.pad(
            batch,
            ((0, 0), (0, 0), (1, 1), (1, 1)),
            mode="constant",
            constant_values=0,
        )

        shifted = []
        for dy in range(3):
            for dx in range(3):
                shifted.append(
                    padded[:, :, dy:dy + h, dx:dx + w]
                )

        stacked = np.stack(shifted, axis=0)
        return reducer(stacked, axis=0).astype(np.float32)

    # Opening = erosion → dilation
    eroded = neighborhood_reduce(images, np.min)
    filtered = neighborhood_reduce(eroded, np.max)

    # Оставлять только для изображений в диапазоне [0, 1]
    filtered = np.clip(filtered, 0.0, 1.0)

    # ---- 返回字典脚手架（键名与契约固定）----
    return {"images": filtered, "labels": labels.copy(), "sample_weights": None}

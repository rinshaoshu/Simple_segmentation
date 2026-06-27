"""
utils.py  ——  通用工具函数

包含:
  - 设备管理
  - 参数量统计
  - 可视化（预测 → 彩色图）
  - split 文件自动生成
  - 模型列表查询（便于 CLI 快速确认注册情况）
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image


# ==================================================================
#  设备
# ==================================================================
def get_device(device_str: str = "cuda") -> torch.device:
    """自动回退：cuda 不可用时返回 cpu"""
    if device_str == "cuda" and not torch.cuda.is_available():
        print("[utils] CUDA 不可用，已自动切换至 CPU")
        return torch.device("cpu")
    return torch.device(device_str)


# ==================================================================
#  参数统计
# ==================================================================
def count_parameters(model: torch.nn.Module) -> Tuple[float, float]:
    """
    返回 (total_M, trainable_M)，单位百万（M）
    """
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total / 1e6, trainable / 1e6


def model_summary(model: torch.nn.Module, logger=None) -> str:
    total, trainable = count_parameters(model)
    frozen = total - trainable
    lines = [
        f"模型: {model.__class__.__name__}",
        f"  总参数:     {total:.2f} M",
        f"  可训练:     {trainable:.2f} M",
        f"  冻结参数:   {frozen:.2f} M",
    ]
    text = "\n".join(lines)
    if logger:
        for line in lines:
            logger.info(line)
    return text


# ==================================================================
#  可视化
# ==================================================================
def colorize_mask(mask: np.ndarray,
                  palette: Optional[List[Tuple[int, int, int]]] = None,
                  num_classes: int = 2) -> np.ndarray:
    """
    将单通道索引图转换为 RGB 彩色图。

    Args:
        mask      : (H, W) uint8 numpy 数组
        palette   : 颜色列表，palette[i] 为第 i 类的 RGB，
                    为 None 时自动生成随机颜色
        num_classes: 类别数（当 palette 为 None 时用于生成随机色）

    Returns:
        (H, W, 3) uint8 RGB 图
    """
    if palette is None:
        rng = random.Random(42)
        palette = [(0, 0, 0)] + [
            (rng.randint(64, 255), rng.randint(64, 255), rng.randint(64, 255))
            for _ in range(num_classes - 1)
        ]
    color_img = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_idx, color in enumerate(palette):
        color_img[mask == cls_idx] = color
    return color_img


def blend_image_mask(image: np.ndarray,
                     color_mask: np.ndarray,
                     alpha: float = 0.5) -> np.ndarray:
    """将彩色掩码叠加到原始图像上"""
    return (image * (1 - alpha) + color_mask * alpha).astype(np.uint8)


# ==================================================================
#  数据集 split 文件生成
# ==================================================================
def generate_split_files(img_dir: str,
                         output_dir: str,
                         train_ratio: float = 0.7,
                         val_ratio:   float = 0.15,
                         seed: int = 42,
                         extensions: Tuple[str, ...] = (".tif", ".tiff", ".png", ".jpg")) -> None:
    """
    扫描 img_dir，按比例随机划分，生成 train.txt / val.txt / test.txt。

    Args:
        img_dir    : 图像目录路径
        output_dir : 输出 .txt 文件的目录（通常与 img_dir 同级，即 data_root）
        train_ratio: 训练集比例
        val_ratio  : 验证集比例（剩余为测试集）
        seed       : 随机种子
        extensions : 允许的图像后缀
    """
    stems = sorted(
        p.stem for p in Path(img_dir).iterdir()
        if p.suffix.lower() in extensions
    )
    if not stems:
        raise FileNotFoundError(f"在 {img_dir} 中未找到图像文件")

    rng = random.Random(seed)
    rng.shuffle(stems)

    n       = len(stems)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)

    splits = {
        "train": stems[:n_train],
        "val":   stems[n_train: n_train + n_val],
        "test":  stems[n_train + n_val:],
    }

    os.makedirs(output_dir, exist_ok=True)
    for name, items in splits.items():
        path = os.path.join(output_dir, f"{name}.txt")
        with open(path, "w") as f:
            f.write("\n".join(items) + "\n")
        print(f"[utils] {name}.txt → {len(items)} 张  ({path})")

    print(f"[utils] split 完成: train={len(splits['train'])} "
          f"val={len(splits['val'])} test={len(splits['test'])}")


# ==================================================================
#  模型注册列表查询（CLI 便利函数）
# ==================================================================
def list_registered_models() -> List[str]:
    """返回当前已注册的所有模型名称"""
    from models import list_models
    return list_models()


def list_available_losses() -> List[str]:
    """返回所有可用的损失函数名称"""
    from loss import _LOSS_REGISTRY
    return sorted(_LOSS_REGISTRY.keys())


def print_registry():
    """打印已注册的模型和损失函数（调试/快速确认用）"""
    models = list_registered_models()
    losses = list_available_losses()
    print(f"\n已注册模型 ({len(models)}): {models}")
    print(f"可用损失函数 ({len(losses)}): {losses}\n")


# ==================================================================
#  Checkpoint 工具
# ==================================================================
def load_weights_partial(model: torch.nn.Module,
                         ckpt_path: str,
                         strict: bool = False,
                         logger=None) -> None:
    """
    加载权重，strict=False 时忽略不匹配的 key（用于迁移学习 / 架构微调）。
    会打印 missing_keys 和 unexpected_keys 供检查。
    """
    ckpt  = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    result = model.load_state_dict(state, strict=strict)
    msg    = (f"加载权重: {ckpt_path}\n"
              f"  missing  : {result.missing_keys}\n"
              f"  unexpected: {result.unexpected_keys}")
    if logger:
        logger.info(msg)
    else:
        print(msg)


# ==================================================================
#  CLI 入口（python utils.py 快速查看注册信息）
# ==================================================================
if __name__ == "__main__":
    print_registry()

"""
dataloader.py  ——  极简 DataLoader 工厂

唯一功能：将每张图像和标签 resize 到 cfg.IMG_SIZE。
无任何数据增强（翻转/旋转/裁剪/颜色抖动/噪声 全部移除）。
"""

from torch.utils.data import DataLoader

from config import cfg
from dataset import SegDataset


def get_dataloader(split: str, augment: bool = True) -> DataLoader:
    """
    统一入口。augment 参数保留（API 兼容），但不再做任何增强。

    split: "train" | "val" | "test"
    """
    ds = SegDataset(split=split)
    return DataLoader(
        ds,
        batch_size  = cfg.BATCH_SIZE,
        shuffle     = (split == "train"),
        num_workers = cfg.NUM_WORKERS,
        pin_memory  = cfg.PIN_MEMORY,
        drop_last   = (split == "train"),
    )

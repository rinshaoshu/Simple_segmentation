"""
dataset.py  ——  通用语义分割 Dataset 基类

适用任意数据集，只需在 config.py 中配置路径和类别即可。
读取 index/ 原始图像 + index/ 单通道索引标签。
"""

import os
import warnings
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset

from config import cfg

# 过滤 rasterio 的 NotGeoreferencedWarning
warnings.filterwarnings("ignore", category=UserWarning, module="rasterio")

# 尝试导入 rasterio（用于读取TIF）
try:
    import rasterio
except ImportError:
    rasterio = None


class SegDataset(Dataset):
    """
    通用语义分割 Dataset。

    split='train'/'val' : 返回 (image_tensor, label_tensor)
    split='test'        : 返回 (image_tensor, stem)
    """

    IMG_EXTS = [".tif", ".TIF", ".tiff", ".TIFF", ".png", ".PNG", ".jpg", ".JPG", ".jpeg", ".JPEG"]

    def __init__(self, split: str,
                 transform: Optional[Callable] = None,
                 label_transform: Optional[Callable] = None):
        assert split in ("train", "val", "test"), f"未知 split: {split}"
        self.split           = split
        self.transform       = transform
        self.label_transform = label_transform

        # ---- 配置检查 ----
        if cfg.PREPROCESS["minmax"] and cfg.MINMAX_RANGES is not None:
            assert len(cfg.MINMAX_RANGES) == cfg.IN_CHANNELS, \
                f"MINMAX_RANGES 长度 ({len(cfg.MINMAX_RANGES)}) 必须等于 IN_CHANNELS ({cfg.IN_CHANNELS})"
        
        if cfg.PREPROCESS["zscore"]:
            assert len(cfg.MEAN) == cfg.IN_CHANNELS, \
                f"MEAN 长度 ({len(cfg.MEAN)}) 必须等于 IN_CHANNELS ({cfg.IN_CHANNELS})"
            assert len(cfg.STD) == cfg.IN_CHANNELS, \
                f"STD 长度 ({len(cfg.STD)}) 必须等于 IN_CHANNELS ({cfg.IN_CHANNELS})"

        txt_map = {"train": cfg.TRAIN_TXT, "val": cfg.VAL_TXT, "test": cfg.TEST_TXT}
        with open(txt_map[split], "r") as f:
            self.stems = [l.strip() for l in f if l.strip()]

        self.img_dir   = Path(cfg.IMG_DIR)
        self.index_dir = Path(cfg.INDEX_DIR)

    def _find_image(self, stem: str) -> Path:
        for ext in self.IMG_EXTS:
            p = self.img_dir / (stem + ext)
            if p.exists():
                return p
        raise FileNotFoundError(f"在 {self.img_dir} 中找不到 {stem}")

    def _load_image(self, stem: str) -> np.ndarray:
        path = self._find_image(stem)
        
        # 根据文件格式选择读取方式
        if path.suffix.lower() in (".tif", ".tiff"):
            # TIF 格式：用 rasterio 读取（支持多波段）
            try:
                import rasterio
            except ImportError:
                raise ImportError("读取 TIF 文件需要安装 rasterio: pip install rasterio")
            
            with rasterio.open(path) as src:
                img = src.read()  # (C, H, W)
            # (C, H, W) -> (H, W, C)
            img = np.transpose(img, (1, 2, 0)).astype(np.float32)
            
            # Resize（用 torch 支持多通道）
            if img.shape[:2] != cfg.IMG_SIZE:
                import torch.nn.functional as F
                img_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
                img_tensor = F.interpolate(
                    img_tensor, cfg.IMG_SIZE, mode='bilinear', align_corners=False
                )
                img = img_tensor.squeeze(0).permute(1, 2, 0).numpy()
        else:
            # 非 TIF 格式：用 PIL 读取（RGB/PNG/JPG 等）
            img = Image.open(path)
            if img.mode != "RGB" and cfg.IN_CHANNELS == 3:
                img = img.convert("RGB")
            img = img.resize((cfg.IMG_SIZE[1], cfg.IMG_SIZE[0]), 2)  # 2=Image.BILINEAR
            img = np.array(img, dtype=np.uint8).astype(np.float32)
            if img.ndim == 2:               # 单通道灰度 → (H, W, 1)
                img = img[..., None]
        
        assert img.shape[-1] == cfg.IN_CHANNELS, \
            f"图像通道数 {img.shape[-1]} 与 config.IN_CHANNELS={cfg.IN_CHANNELS} 不匹配！"
        return img

    LBL_EXTS = [".png", ".PNG", ".tif", ".TIF", ".tiff", ".TIFF"]

    def _load_label(self, stem: str) -> np.ndarray:
        for ext in self.LBL_EXTS:
            p = self.index_dir / (stem + ext)
            if p.exists():
                # 根据文件格式读取
                if p.suffix.lower() in (".tif", ".tiff"):
                    # TIF 格式：用 rasterio 读取（标签是单通道）
                    if rasterio is None:
                        raise ImportError("读取TIF标签需要安装 rasterio：pip install rasterio")
                    with rasterio.open(p) as src:
                        lbl = src.read(1)  # 读取第一个波段 (H, W)
                    # resize
                    import torch.nn.functional as F
                    lbl_tensor = torch.from_numpy(lbl).unsqueeze(0).unsqueeze(0).float()
                    lbl_tensor = F.interpolate(lbl_tensor, cfg.IMG_SIZE, mode='nearest')
                    lbl = lbl_tensor.squeeze().long().numpy()
                else:
                    # 非 TIF 格式：用 PIL 读取
                    lbl = Image.open(p)
                    lbl = lbl.resize((cfg.IMG_SIZE[1], cfg.IMG_SIZE[0]), 0)  # 0=Image.NEAREST
                    lbl = np.array(lbl, dtype=np.int64)
                return lbl
        raise FileNotFoundError(f"在 {self.index_dir} 中找不到 {stem} 的标签")

    def __len__(self): return len(self.stems)


    def __getitem__(self, idx):
        stem   = self.stems[idx]
        img_np = self._load_image(stem)

        if self.transform is not None:
            img_tensor = self.transform(img_np)
        else:
            img_tensor = _default_img_transform(img_np)

        if self.split == "test":
            return img_tensor, stem

        lbl_np = self._load_label(stem)
        if self.label_transform is not None:
            lbl_tensor = self.label_transform(lbl_np)
        else:
            lbl_tensor = torch.from_numpy(lbl_np).long()

        return img_tensor, lbl_tensor


def _default_img_transform(img_np: np.ndarray) -> torch.Tensor:
    """
    两阶段预处理：
    1. MinMax 归一化: (x - min) / (max - min)
    2. Z-Score 标准化: (x - mean) / std
    """
    img = img_np.astype(np.float32)

    # 阶段1: MinMax 归一化
    if cfg.PREPROCESS["minmax"] and cfg.MINMAX_RANGES is not None:
        for c, (min_val, max_val) in enumerate(cfg.MINMAX_RANGES):
            img[..., c] = (img[..., c] - min_val) / (max_val - min_val)

    # 阶段2: Z-Score 标准化
    if cfg.PREPROCESS["zscore"]:
        mean = np.array(cfg.MEAN, dtype=np.float32).reshape(1, 1, -1)
        std  = np.array(cfg.STD,  dtype=np.float32).reshape(1, 1, -1)
        img  = (img - mean) / std

    return torch.from_numpy(img).permute(2, 0, 1)

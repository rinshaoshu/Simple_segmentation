"""
add_datas(tool).py  ——  数据增强工具

对输入图像和标签同时施加随机旋转/缩放/镜像/裁剪，生成增强数据。
标签插值使用最近邻，确保类别不混叠。
输入/输出标签均为 RGB 三通道。
"""

import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

# ======================================================================
#  配置区 —— 只改这里
# ======================================================================
INPUT_IMG_DIR   = r"data/real/index"           # 原始图像目录
INPUT_LABEL_DIR = r"data/real/img"         # 原始标签目录 (RGB)
OUTPUT_IMG_DIR  = r"data/real/img_aug"       # 增强后图像输出目录
OUTPUT_LABEL_DIR= r"data/real/label_aug"     # 增强后标签输出目录 (RGB)
NUM_AUGMENTED   = 9                          # 每张原图生成多少张增强图

# 随机参数范围
ROTATION_RANGE  = (-180, 180)                # 旋转角度范围（度）
ZOOM_RANGE      = (0.7,  1.5)                # 缩放比例范围
CROP_RATIO      = (0.6,  1.0)                # 裁剪区域占原图比例范围
MIRROR_H_PROB   = 0.5                        # 水平翻转概率
MIRROR_V_PROB   = 0.5                        # 垂直翻转概率

# 支持的文件扩展名
IMG_EXTS  = [".tif", ".TIF", ".tiff", ".TIFF", ".png", ".PNG", ".jpg", ".JPG", ".jpeg", ".JPEG"]
LBL_EXTS  = [".tif", ".TIF", ".tiff", ".TIFF", ".png", ".PNG"]
# ======================================================================


def find_pair(stem: str, img_dir: str, lbl_dir: str):
    """根据 stem 查找图像/标签文件路径"""
    img_path = None
    for ext in IMG_EXTS:
        p = os.path.join(img_dir, stem + ext)
        if os.path.exists(p):
            img_path = p
            break
    lbl_path = None
    for ext in LBL_EXTS:
        p = os.path.join(lbl_dir, stem + ext)
        if os.path.exists(p):
            lbl_path = p
            break
    return img_path, lbl_path


def load_rgb(path: str) -> np.ndarray:
    """加载图像/标签，统一转为 (H, W, 3) uint8"""
    img = Image.open(path)
    arr = np.array(img)
    if arr.ndim == 2:               # 灰度 → RGB
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return arr.astype(np.uint8)


# ---------- 随机增强操作 ---------- #

def random_rotation(img: np.ndarray, lbl: np.ndarray):
    """随机旋转，index 用双线性，lbl 用最近邻"""
    angle = random.uniform(*ROTATION_RANGE)
    if angle == 0:
        return img, lbl
    pi = Image.fromarray(img)
    pl = Image.fromarray(lbl)
    pi = pi.rotate(angle, resample=Image.BILINEAR, expand=True, fillcolor=0)
    pl = pl.rotate(angle, resample=Image.NEAREST,  expand=True, fillcolor=0)
    return np.array(pi), np.array(pl)


def random_zoom(img: np.ndarray, lbl: np.ndarray):
    """随机缩放，index 用双线性，lbl 用最近邻，最后 resize 回原尺寸"""
    h, w = img.shape[:2]
    scale = random.uniform(*ZOOM_RANGE)
    new_h, new_w = int(h * scale), int(w * scale)
    pi = Image.fromarray(img).resize((new_w, new_h), Image.BILINEAR)
    pl = Image.fromarray(lbl).resize((new_w, new_h), Image.NEAREST)
    pi_a, pl_a = np.array(pi), np.array(pl)
    if scale >= 1.0:
        pi_a, pl_a = _center_crop(pi_a, pl_a, h, w)
    else:
        pi_a, pl_a = _pad_to_size(pi_a, pl_a, h, w)
    return pi_a, pl_a


def random_crop(img: np.ndarray, lbl: np.ndarray):
    """随机裁剪 + resize 回原尺寸"""
    h, w = img.shape[:2]
    ratio = random.uniform(*CROP_RATIO)
    crop_h, crop_w = int(h * ratio), int(w * ratio)
    y = random.randint(0, h - crop_h)
    x = random.randint(0, w - crop_w)
    pi = img[y:y + crop_h, x:x + crop_w]
    pl = lbl[y:y + crop_h, x:x + crop_w]
    pi = Image.fromarray(pi).resize((w, h), Image.BILINEAR)
    pl = Image.fromarray(pl).resize((w, h), Image.NEAREST)
    return np.array(pi), np.array(pl)


def random_mirror(img: np.ndarray, lbl: np.ndarray):
    """随机水平/垂直翻转"""
    if random.random() < MIRROR_H_PROB:
        img = np.fliplr(img)
        lbl = np.fliplr(lbl)
    if random.random() < MIRROR_V_PROB:
        img = np.flipud(img)
        lbl = np.flipud(lbl)
    return img, lbl


def _center_crop(img: np.ndarray, lbl: np.ndarray, h: int, w: int):
    """中心裁剪到 (h, w)"""
    ch, cw = img.shape[:2]
    y = (ch - h) // 2
    x = (cw - w) // 2
    return img[y:y + h, x:x + w], lbl[y:y + h, x:x + w]


def _pad_to_size(img: np.ndarray, lbl: np.ndarray, h: int, w: int):
    """填充到 (h, w)"""
    ph, pw = img.shape[:2]
    pad_h = max(0, h - ph)
    pad_w = max(0, w - pw)
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    img = np.pad(img, ((top, bottom), (left, right), (0, 0)), mode='constant', constant_values=0)
    lbl = np.pad(lbl, ((top, bottom), (left, right), (0, 0)), mode='constant', constant_values=0)
    return img, lbl


def augment_one(img: np.ndarray, lbl: np.ndarray):
    """对一对 (index, lbl) 施加完整的随机增强管线"""
    img, lbl = random_rotation(img, lbl)
    img, lbl = random_zoom(img, lbl)
    img, lbl = random_mirror(img, lbl)
    img, lbl = random_crop(img, lbl)
    return img, lbl


# ---------- 主流程 ---------- #

def main():
    os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
    os.makedirs(OUTPUT_LABEL_DIR, exist_ok=True)

    # 收集所有 stem
    stems = set()
    for f in os.listdir(INPUT_IMG_DIR):
        stem = os.path.splitext(f)[0]
        for ext in IMG_EXTS:
            if f.endswith(ext):
                stems.add(stem)
                break
    stems = sorted(stems)
    print(f"找到 {len(stems)} 张原始图像")

    total_generated = 0
    for stem in stems:
        img_path, lbl_path = find_pair(stem, INPUT_IMG_DIR, INPUT_LABEL_DIR)
        if img_path is None or lbl_path is None:
            print(f"  [跳过] {stem} —— 找不到图像或标签")
            continue

        img = load_rgb(img_path)
        lbl = load_rgb(lbl_path)

        if img.shape[:2] != lbl.shape[:2]:
            print(f"  [跳过] {stem} —— 图像/标签尺寸不一致 {img.shape[:2]} vs {lbl.shape[:2]}")
            continue

        print(f"  {stem}: {img.shape}, 生成 {NUM_AUGMENTED} 张...")

        for i in range(NUM_AUGMENTED):
            aug_img, aug_lbl = augment_one(img.copy(), lbl.copy())

            out_stem = f"{stem}_aug{i:03d}"
            img_out = os.path.join(OUTPUT_IMG_DIR, out_stem + ".tif")
            lbl_out = os.path.join(OUTPUT_LABEL_DIR, out_stem + ".tif")

            Image.fromarray(aug_img).save(img_out)
            Image.fromarray(aug_lbl).save(lbl_out)
            total_generated += 1

    print(f"\n完成！共生成 {total_generated} 张增强图像")
    print(f"图像输出: {OUTPUT_IMG_DIR}")
    print(f"标签输出: {OUTPUT_LABEL_DIR}")


if __name__ == "__main__":
    main()

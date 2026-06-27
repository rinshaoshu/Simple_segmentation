"""
计算文件夹中所有图像每个通道的最大最小值。

使用方式：
  1. 修改下面的 INPUT_DIR 和 IN_CHANNELS
  2. 运行: python compute_minmax(tool).py

输出：
  - 每个通道的全局最小值和最大值
  - 打印 MINMAX_RANGES 格式（可直接复制到 config.py）
"""

import warnings
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

# 过滤 rasterio 的 NotGeoreferencedWarning
warnings.filterwarnings("ignore", message=".*NotGeoreferenced.*")


# ==================================================================
#  配置（修改这里）
# ==================================================================
INPUT_DIR = r"data/L4S/img"  # 图像文件夹路径
IN_CHANNELS = 14         # 通道数


# ==================================================================
#  主逻辑
# ==================================================================
def compute_minmax():
    """计算文件夹中所有图像每个通道的最大最小值"""
    input_dir = Path(INPUT_DIR)
    if not input_dir.exists():
        raise FileNotFoundError(f"文件夹不存在: {input_dir}")

    # 获取所有图像文件
    img_exts = {".tif", ".TIF", ".tiff", ".TIFF", ".png", ".PNG", ".jpg", ".JPG", ".jpeg", ".JPEG"}
    img_paths = sorted(
        p for p in input_dir.iterdir()
        if p.suffix in img_exts or p.suffix.lower() in img_exts
    )

    if not img_paths:
        raise FileNotFoundError(f"在 {input_dir} 中未找到图像文件")

    print(f"找到 {len(img_paths)} 张图像")
    print(f"通道数: {IN_CHANNELS}")

    # 初始化全局最小最大值
    global_min = np.full(IN_CHANNELS, np.inf, dtype=np.float32)
    global_max = np.full(IN_CHANNELS, -np.inf, dtype=np.float32)

    # 遍历所有图像
    for i, path in enumerate(img_paths):
        if i % 100 == 0:
            print(f"处理中: {i+1}/{len(img_paths)}")

        # 根据文件格式读取
        if path.suffix.lower() in (".tif", ".tiff"):
            # TIF 格式：用 rasterio 读取
            with rasterio.open(path) as src:
                img = src.read()  # (C, H, W)
            img = np.transpose(img, (1, 2, 0))  # (H, W, C)
        else:
            # 非 TIF 格式：用 PIL 读取
            img = Image.open(path)
            img = np.array(img, dtype=np.float32)
            if img.ndim == 2:  # 灰度
                img = img[..., None]

        # 检查通道数
        if img.shape[-1] != IN_CHANNELS:
            print(f"警告: {path.name} 通道数 {img.shape[-1]} != {IN_CHANNELS}，跳过")
            continue

        # 更新全局最小最大值
        for c in range(IN_CHANNELS):
            channel_min = img[..., c].min()
            channel_max = img[..., c].max()
            global_min[c] = min(global_min[c], channel_min)
            global_max[c] = max(global_max[c], channel_max)

    # 检查是否所有通道都找到了有效值
    if np.any(np.isinf(global_min)) or np.any(np.isinf(global_max)):
        raise ValueError("未找到有效数据，请检查图像文件和通道数")

    return global_min.tolist(), global_max.tolist()


if __name__ == "__main__":
    # 计算最小最大值
    min_values, max_values = compute_minmax()

    # 打印结果
    print("\n" + "="*50)
    print("每个通道的最小最大值:")
    print("="*50)
    for c in range(len(min_values)):
        print(f"通道 {c:2d}: min={min_values[c]:.6f}, max={max_values[c]:.6f}")

    # 打印 MINMAX_RANGES 格式
    print("\n" + "="*50)
    print("MINMAX_RANGES 配置（可复制到 config.py）:")
    print("="*50)
    print("MINMAX_RANGES = [")
    for c in range(len(min_values)):
        print(f"    [{min_values[c]:.6f}, {max_values[c]:.6f}],")
    print("]")

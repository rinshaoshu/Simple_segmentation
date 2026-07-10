"""
使用 PyTorch 的 GPU 加速版本（如果已有 PyTorch 环境）
"""

import warnings
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# 过滤 rasterio 的 NotGeoreferencedWarning
warnings.filterwarnings("ignore", message=".*NotGeoreferenced.*")


# ==================================================================
#  配置
# ==================================================================
INPUT_DIR = r"data/sen12/img"
IN_CHANNELS = 15
BATCH_SIZE = 32  # PyTorch 批处理大小
NUM_WORKERS = 4  # 数据加载线程数


# ==================================================================
#  数据集类
# ==================================================================
class ImageDataset(Dataset):
    def __init__(self, img_paths, in_channels):
        self.img_paths = img_paths
        self.in_channels = in_channels

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        path = self.img_paths[idx]

        # 根据文件格式读取
        if path.suffix.lower() in (".tif", ".tiff"):
            with rasterio.open(path) as src:
                img = src.read()  # (C, H, W)
            img = np.transpose(img, (1, 2, 0))  # (H, W, C)
        else:
            img = Image.open(path)
            img = np.array(img, dtype=np.float32)
            if img.ndim == 2:
                img = img[..., None]

        # 检查通道数
        if img.shape[-1] != self.in_channels:
            print(f"警告: {path.name} 通道数 {img.shape[-1]} != {self.in_channels}，跳过")
            # 返回一个占位符
            img = np.zeros((1, 1, self.in_channels), dtype=np.float32)

        # 转换为 (C, H, W) 格式
        img = np.transpose(img, (2, 0, 1))
        return torch.from_numpy(img).float()


def compute_stats_torch():
    """使用 PyTorch 的 GPU 加速版本"""
    # 检查 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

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

    # 创建数据集和数据加载器
    dataset = ImageDataset(img_paths, IN_CHANNELS)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=True if device.type == "cuda" else False
    )

    # 初始化统计变量
    global_min = torch.full((IN_CHANNELS,), float('inf'), device=device)
    global_max = torch.full((IN_CHANNELS,), float('-inf'), device=device)

    total_pixels = 0
    sum_values = torch.zeros(IN_CHANNELS, device=device)
    sum_sq_values = torch.zeros(IN_CHANNELS, device=device)

    # 遍历数据
    for batch_idx, batch in enumerate(dataloader):
        batch = batch.to(device)  # (B, C, H, W)
        print(f"处理批次: {batch_idx + 1}/{len(dataloader)}")

        # 展平批次
        batch_flat = batch.view(-1, IN_CHANNELS)  # (B*H*W, C)

        # 更新最小最大值
        batch_min = batch_flat.min(dim=0)[0]
        batch_max = batch_flat.max(dim=0)[0]
        global_min = torch.min(global_min, batch_min)
        global_max = torch.max(global_max, batch_max)

        # 更新均值和标准差累加器
        total_pixels += batch_flat.size(0)
        sum_values += batch_flat.sum(dim=0)
        sum_sq_values += (batch_flat ** 2).sum(dim=0)

        # 清理内存
        del batch, batch_flat
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 计算原始数据的均值和标准差
    mean_raw = sum_values / total_pixels                    # E[X]
    variance_raw = sum_sq_values / total_pixels - mean_raw ** 2  # Var[X]
    std_raw = torch.sqrt(variance_raw * (total_pixels / (total_pixels - 1)))

    # 转换为 Python 列表（原始统计）
    min_values = global_min.cpu().numpy().tolist()
    max_values = global_max.cpu().numpy().tolist()
    mean_raw = mean_raw.cpu().numpy().tolist()
    std_raw = std_raw.cpu().numpy().tolist()

    # ---- 计算 MinMax 归一化后的 MEAN / STD ----
    # MinMax: x_norm = (x - min) / range,  where range = max - min
    # E[x_norm] = (E[x] - min) / range
    # Std[x_norm] = Std[x] / range
    eps = 1e-8
    ranges = global_max - global_min
    ranges = ranges.cpu().numpy()
    mean_norm = [(m - mn) / max(r, eps) for m, mn, r in zip(mean_raw, min_values, ranges)]
    std_norm  = [s / max(r, eps) for s, r in zip(std_raw, ranges)]

    return min_values, max_values, mean_raw, std_raw, mean_norm, std_norm


if __name__ == "__main__":
    # 计算统计数据
    min_values, max_values, mean_raw, std_raw, mean_norm, std_norm = compute_stats_torch()

    # 打印原始统计
    print("\n" + "="*60)
    print("原始数据统计（未归一化）:")
    print("="*60)
    print(f"{'通道':<6} {'最小值':<12} {'最大值':<12} {'均值':<12} {'标准差':<12}")
    print("-"*60)
    for c in range(len(min_values)):
        print(f"通道 {c:2d}:  {min_values[c]:>10.6f}  {max_values[c]:>10.6f}  {mean_raw[c]:>10.6f}  {std_raw[c]:>10.6f}")

    # 打印 MINMAX_RANGES 格式
    print("\n" + "="*60)
    print("MINMAX_RANGES 配置（可复制到 config.py）:")
    print("="*60)
    print("MINMAX_RANGES = [")
    for c in range(len(min_values)):
        print(f"    [{min_values[c]:.6f}, {max_values[c]:.6f}],")
    print("]")

    # 打印 MinMax 归一化后的 MEAN 和 STD 格式
    print("\n" + "="*60)
    print("MEAN 和 STD 配置（MinMax归一化后 → 配合 PREPROCESS minmax=True 使用）:")
    print("="*60)
    print("MEAN = [")
    for c in range(len(mean_norm)):
        print(f"    {mean_norm[c]:.6f},  # 通道 {c}")
    print("]")

    print("STD = [")
    for c in range(len(std_norm)):
        print(f"    {std_norm[c]:.6f},  # 通道 {c}")
    print("]")

    # 也打印原始数据的 MEAN/STD（仅当 PREPROCESS["minmax"]=False 时使用）
    print("\n" + "="*60)
    print("（参考）原始数据 MEAN/STD（仅 minmax=False 时使用）:")
    print("="*60)
    print("MEAN = [")
    for c in range(len(mean_raw)):
        print(f"    {mean_raw[c]:.6f},  # 通道 {c}")
    print("]")
    print("STD = [")
    for c in range(len(std_raw)):
        print(f"    {std_raw[c]:.6f},  # 通道 {c}")
    print("]")
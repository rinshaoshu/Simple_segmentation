#!/usr/bin/env python
# -*- coding: utf-8 -*-
# =============================================================================
# 数据预处理脚本 v4
# 功能：
#   1. 将 RGB 标签图转换为单通道索引图 (直接在原始目录中创建 index/ 文件夹)
#   2. 按指定比例划分训练/验证/测试集
#   3. 在原始目录中生成 train.txt, val.txt, test.txt 三个文件列表
#   4. 生成类别映射说明文件 (class_mapping.txt)，包含数据集尺寸和结构信息
#
# 核心原则：直接在原始数据目录中操作，不复制数据
# =============================================================================

import argparse
import ast
import os
import random
import sys
import warnings
from pathlib import Path
from datetime import datetime

# 过滤 rasterio 的 NotGeoreferencedWarning
warnings.filterwarnings("ignore", message=".*NotGeoreferenced.*")
from collections import Counter
import rasterio
import numpy as np
from PIL import Image


# =============================================================================
# 配置区域 - 请在这里修改你的参数
# =============================================================================

# 必填配置
DATA_ROOT = "data/L4S"  # 数据根目录，包含 img/ 和 label/
PALETTE = [[0, 0, 0],[255, 255, 255]]  # 调色板 [R,G,B] 列表

# 可选配置
CLASS_NAMES = ["background", "landslide"]  # 类别名称列表，如 ["background", "road"]，None则自动生成 class_0, class_1, ...
IMG_SUFFIX = ".tif"  # 图像后缀
ANN_SUFFIX = ".tif"  # 标签后缀
SPLIT = [7,1,2]  # 划分比例 [train, val, test]
SEED = 42  # 随机种子
MAPPING_FILE = "class_mapping.txt"  # 映射说明文件名
INDEX_DIR = "index"  # 索引图输出目录名

# =============================================================================
# 配置区域结束
# =============================================================================


def build_color_to_index(palette):
    """
    构建 RGB 颜色到索引的映射

    Args:
        palette: 调色板列表，如 [[255,255,255], [0,0,0]]
                 palette[0] -> 索引0, palette[1] -> 索引1, ...

    Returns:
        dict: {(R, G, B): index}
    """
    color_to_idx = {}
    for idx, rgb in enumerate(palette):
        if len(rgb) != 3:
            print(f"  Warning: 跳过无效调色板项 {rgb}")
            continue
        color_to_idx[tuple(rgb)] = idx
    return color_to_idx


def convert_rgb_to_index(label_path, color_to_idx, output_path):
    """
    将 RGB 标签图转换为单通道索引图

    Args:
        label_path: RGB 标签图像路径
        color_to_idx: 颜色到索引的映射
        output_path: 输出索引图像路径

    Returns:
        tuple: (bool是否成功, tuple图像尺寸)
    """
    try:
        # 根据文件格式读取
        label_path = Path(label_path)
        
        if label_path.suffix.lower() in (".tif", ".tiff"):
            # TIF 格式：用 rasterio 读取
            with rasterio.open(label_path) as src:
                # 检查波段数
                if src.count >= 3:
                    # 有3个以上波段：读取前3个波段（RGB）
                    label_np = src.read([1, 2, 3])  # (3, H, W)
                    label_np = np.transpose(label_np, (1, 2, 0))  # (H, W, 3)
                else:
                    # 单波段：可能是索引图，直接复制
                    label_np = src.read(1)  # (H, W)
                    print(f"  Warning: {label_path.name} 是单波段TIF，假设为索引图，直接复制")
                    # 保存为索引图
                    Image.fromarray(label_np.astype(np.uint8)).save(output_path)
                    return True, (label_np.shape[0], label_np.shape[1])
        else:
            # 非 TIF 格式：用 PIL 读取
            label_rgb = Image.open(label_path)
            label_np = np.array(label_rgb)

        # 获取图像尺寸
        h, w = label_np.shape[:2]

        # 检查是否为 RGB 图像
        if len(label_np.shape) == 3 and label_np.shape[2] == 3:
            # RGB 图像：需要转换
            # 创建索引图
            label_idx = np.zeros((h, w), dtype=np.uint8)

            # 遍历调色板进行映射
            for rgb, idx in color_to_idx.items():
                mask = (
                        (label_np[:, :, 0] == rgb[0]) &
                        (label_np[:, :, 1] == rgb[1]) &
                        (label_np[:, :, 2] == rgb[2])
                )
                label_idx[mask] = idx

            # 保存索引图
            Image.fromarray(label_idx).save(output_path)
            return True, (h, w)
        else:
            print(f"  Warning: {label_path} 不是 RGB 图像，跳过")
            return False, None

    except Exception as e:
        print(f"  Error: 处理 {label_path} 失败: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def match_files(img_dir, ann_dir, img_suffix, ann_suffix):
    """
    按文件名匹配图像和标签

    Args:
        img_dir: 图像目录
        ann_dir: 标签目录
        img_suffix: 图像后缀
        ann_suffix: 标签后缀

    Returns:
        list: [base_name1, base_name2, ...]
    """
    # 获取图像列表
    img_files = {}
    for f in os.listdir(img_dir):
        if f.lower().endswith(img_suffix.lower()):
            base_name = os.path.splitext(f)[0]
            img_files[base_name] = f

    # 获取标签列表
    ann_files = {}
    for f in os.listdir(ann_dir):
        if f.lower().endswith(ann_suffix.lower()):
            base_name = os.path.splitext(f)[0]
            ann_files[base_name] = f

    # 匹配
    matches = []
    for base_name in sorted(img_files.keys()):
        if base_name in ann_files:
            matches.append(base_name)
        else:
            print(f"  Warning: 标签文件缺失 {base_name}{ann_suffix}")

    return matches


def get_image_dimensions(img_dir, base_names, img_suffix):
    """
    获取所有图像的尺寸信息

    Args:
        img_dir: 图像目录
        base_names: 文件基名列表
        img_suffix: 图像后缀

    Returns:
        dict: 包含尺寸统计信息的字典
    """
    dimensions = []
    size_counter = Counter()

    for base_name in base_names:
        img_path = img_dir / f"{base_name}{img_suffix}"
        try:
            if img_path.suffix.lower() in (".tif", ".tiff"):
                # TIF格式：用rasterio读取尺寸
                with rasterio.open(img_path) as src:
                    height, width = src.height, src.width
            else:
                # 非TIF：用PIL读取尺寸
                with Image.open(img_path) as img:
                    width, height = img.size
            dimensions.append((height, width))  # (H, W)
            size_counter[f"{height}x{width}"] += 1
        except Exception as e:
            print(f"  Warning: 无法读取图像尺寸 {img_path}: {e}")
            continue

    if not dimensions:
        return None

    # 统计信息
    height_list = [d[0] for d in dimensions]
    width_list = [d[1] for d in dimensions]

    return {
        'count': len(dimensions),
        'min_height': min(height_list),
        'max_height': max(height_list),
        'mean_height': int(np.mean(height_list)),
        'min_width': min(width_list),
        'max_width': max(width_list),
        'mean_width': int(np.mean(width_list)),
        'unique_sizes': dict(size_counter),
        'common_size': size_counter.most_common(1)[0][0] if size_counter else None
    }


def get_directory_structure(data_root):
    """
    获取数据集目录结构信息

    Args:
        data_root: 数据根目录

    Returns:
        dict: 目录结构信息
    """
    structure = {}

    # 检查各个目录
    for dir_name in ['img', 'label', 'index']:
        dir_path = data_root / dir_name
        if dir_path.exists():
            file_count = len([f for f in dir_path.iterdir() if f.is_file()])
            structure[dir_name] = {
                'exists': True,
                'path': str(dir_path),
                'file_count': file_count
            }
        else:
            structure[dir_name] = {
                'exists': False,
                'path': str(dir_path),
                'file_count': 0
            }

    return structure


def split_dataset(base_names, split_ratio, seed=42):
    """
    划分训练/验证/测试集

    Args:
        base_names: 文件基名列表
        split_ratio: 划分比例 [train, val, test]
        seed: 随机种子

    Returns:
        tuple: (train_files, val_files, test_files)
    """
    random.seed(seed)
    shuffled = base_names.copy()
    random.shuffle(shuffled)

    total = len(shuffled)
    train_ratio = split_ratio[0] / sum(split_ratio)
    val_ratio = split_ratio[1] / sum(split_ratio)

    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)

    train_files = shuffled[:train_count]
    val_files = shuffled[train_count:train_count + val_count]
    test_files = shuffled[train_count + val_count:]

    return train_files, val_files, test_files


def write_txt(file_list, output_path):
    """
    写入 txt 文件

    Args:
        file_list: 文件名列表
        output_path: 输出文件路径
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        for name in sorted(file_list):
            f.write(name + '\n')


def write_class_mapping(mapping_path, palette, class_names=None, metadata=None,
                        size_info=None, structure_info=None):
    """
    写入类别映射说明文件，包含数据集尺寸和结构信息

    Args:
        mapping_path: 输出文件路径
        palette: 调色板列表
        class_names: 类别名称列表（可选）
        metadata: 额外的元数据信息
        size_info: 图像尺寸统计信息
        structure_info: 目录结构信息
    """
    # 如果没有提供类别名称，自动生成
    if class_names is None:
        class_names = [f'class_{i}' for i in range(len(palette))]
    elif len(class_names) != len(palette):
        print(f"  Warning: 类别名称数量 ({len(class_names)}) 与调色板数量 ({len(palette)}) 不匹配")
        print(f"          将自动补齐缺失的名称")
        # 补齐或截断
        if len(class_names) < len(palette):
            class_names.extend([f'class_{i}' for i in range(len(class_names), len(palette))])
        else:
            class_names = class_names[:len(palette)]

    with open(mapping_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("类别映射关系说明文件\n")
        f.write("=" * 80 + "\n\n")

        # 写入元数据
        if metadata:
            f.write("【生成信息】\n")
            for key, value in metadata.items():
                f.write(f"  {key}: {value}\n")
            f.write("\n")

        # 写入数据集尺寸信息
        if size_info:
            f.write("【数据集尺寸信息】\n")
            f.write("-" * 60 + "\n")
            f.write(f"  图像数量: {size_info['count']}\n")
            f.write(f"  高度范围: {size_info['min_height']} ~ {size_info['max_height']} px\n")
            f.write(f"  平均高度: {size_info['mean_height']} px\n")
            f.write(f"  宽度范围: {size_info['min_width']} ~ {size_info['max_width']} px\n")
            f.write(f"  平均宽度: {size_info['mean_width']} px\n")

            if size_info['common_size']:
                f.write(
                    f"  最常见尺寸: {size_info['common_size']} ({size_info['unique_sizes'][size_info['common_size']]} 张)\n")

            if len(size_info['unique_sizes']) > 1:
                f.write(f"\n  所有尺寸统计:\n")
                for size, count in sorted(size_info['unique_sizes'].items()):
                    f.write(f"    - {size}: {count} 张\n")
            f.write("\n")

        # 写入数据集结构信息
        if structure_info:
            f.write("【数据集结构】\n")
            f.write("-" * 60 + "\n")
            f.write(f"  数据根目录: {structure_info.get('root', 'N/A')}\n\n")

            f.write("  目录结构:\n")
            for dir_name, info in structure_info.get('directories', {}).items():
                status = "✓" if info['exists'] else "✗"
                f.write(f"    {status} {dir_name}/: {info['path']}\n")
                if info['exists']:
                    f.write(f"        └─ 文件数量: {info['file_count']}\n")
            f.write("\n")

        # 写入类别映射表
        f.write("【类别映射表】\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'索引':<8} {'RGB颜色':<20} {'类别名称':<20}\n")
        f.write("-" * 60 + "\n")

        for idx, rgb in enumerate(palette):
            rgb_str = f"({rgb[0]:3d}, {rgb[1]:3d}, {rgb[2]:3d})"
            f.write(f"{idx:<8} {rgb_str:<20} {class_names[idx]:<20}\n")

        f.write("-" * 60 + "\n\n")

        # 写入使用说明
        f.write("【使用说明】\n")
        f.write("  1. 索引图 (index/) 中每个像素的值代表类别索引\n")
        f.write("  2. 训练时需要配置对应的调色板信息\n")
        f.write("  3. 所有图像尺寸应保持一致，或使用适当的 resize 策略\n")
        f.write("  4. 配置示例:\n")
        f.write("""
     palette = [\n""")
        for idx, rgb in enumerate(palette):
            f.write(f"        {rgb},  # {class_names[idx]}\n")
        f.write("""     ]

     classes = [\n""")
        for name in class_names:
            f.write(f"        '{name}',\n")
        f.write("""     ]\n""")

        f.write("\n")
        f.write("=" * 80 + "\n")
        f.write("注意: 请确保训练时使用的调色板与此文件中的顺序一致！\n")
        f.write("=" * 80 + "\n")

    return class_names


def process_dataset():
    """
    处理数据集的主函数
    """
    # 使用全局配置
    data_root = Path(DATA_ROOT)
    img_dir = data_root / 'img'
    label_dir = data_root / 'label'
    index_dir = data_root / INDEX_DIR
    mapping_file = data_root / MAPPING_FILE
    palette = PALETTE
    class_names = CLASS_NAMES
    img_suffix = IMG_SUFFIX
    ann_suffix = ANN_SUFFIX
    split = SPLIT
    seed = SEED

    # 验证目录
    if not data_root.exists():
        print(f"Error: 数据根目录不存在: {data_root}")
        sys.exit(1)
    if not img_dir.exists():
        print(f"Error: 图像目录不存在: {img_dir}")
        sys.exit(1)
    if not label_dir.exists():
        print(f"Error: 标签目录不存在: {label_dir}")
        sys.exit(1)

    print(f"\n{'=' * 60}")
    print(f" 数据预处理脚本 v4")
    print(f" RGB标签转索引图 + 数据集划分")
    print(f"{'=' * 60}")
    print(f" 数据根目录: {data_root}")
    print(f" 图像目录: {img_dir}")
    print(f" 标签目录: {label_dir}")
    print(f" 索引目录: {index_dir}")
    print(f" 映射文件: {mapping_file}")
    print(f" 调色板: {palette}")
    if class_names:
        print(f" 类别名称: {class_names}")
    print(f" 划分比例: train={split[0]} val={split[1]} test={split[2]}")
    print(f" 随机种子: {seed}")
    print(f"{'=' * 60}\n")

    # 打印颜色映射
    print(f"[1/7] 颜色映射表 ({len(palette)} 个类别):")
    for idx, rgb in enumerate(palette):
        if class_names and idx < len(class_names):
            print(f"      索引 {idx} -> RGB{tuple(rgb)} -> {class_names[idx]}")
        else:
            print(f"      索引 {idx} -> RGB{tuple(rgb)}")

    # 匹配文件
    print(f"\n[2/7] 匹配图像和标签...")
    base_names = match_files(img_dir, label_dir, img_suffix, ann_suffix)

    if not base_names:
        print("Error: 未找到匹配的文件对")
        sys.exit(1)

    print(f"      找到 {len(base_names)} 个匹配对")

    # 获取图像尺寸信息
    print(f"\n[3/7] 分析图像尺寸信息...")
    size_info = get_image_dimensions(img_dir, base_names, img_suffix)

    if size_info:
        print(f"      图像数量: {size_info['count']}")
        print(
            f"      尺寸范围: {size_info['min_height']}x{size_info['min_width']} ~ {size_info['max_height']}x{size_info['max_width']}")
        print(f"      平均尺寸: {size_info['mean_height']}x{size_info['mean_width']}")
        if size_info['common_size']:
            print(
                f"      最常见尺寸: {size_info['common_size']} ({size_info['unique_sizes'][size_info['common_size']]} 张)")

    # 获取目录结构信息
    print(f"\n[4/7] 获取目录结构信息...")
    dir_structure = get_directory_structure(data_root)
    structure_info = {
        'root': str(data_root),
        'directories': dir_structure
    }
    print(f"      目录结构:")
    for dir_name, info in dir_structure.items():
        status = "✓" if info['exists'] else "✗"
        print(f"        {status} {dir_name}/ ({info['file_count']} 个文件)")

    # 划分数据集
    print(f"\n[5/7] 划分数据集...")
    train_files, val_files, test_files = split_dataset(base_names, split, seed)
    print(f"      训练集: {len(train_files)} 张")
    print(f"      验证集: {len(val_files)} 张")
    print(f"      测试集: {len(test_files)} 张")

    # 创建索引目录
    print(f"\n[6/7] 创建索引目录...")
    index_dir.mkdir(parents=True, exist_ok=True)
    print(f"      {index_dir}/")

    # 转换 RGB 标签为索引图
    print(f"\n[7/7] 转换 RGB 标签为单通道索引图...")
    color_to_idx = build_color_to_index(palette)

    stats = {'converted': 0, 'failed': 0}
    for i, base_name in enumerate(base_names):
        label_file = label_dir / f"{base_name}{ann_suffix}"
        index_file = index_dir / f"{base_name}{ann_suffix}"

        success, _ = convert_rgb_to_index(label_file, color_to_idx, index_file)

        if success:
            stats['converted'] += 1
        else:
            stats['failed'] += 1

        # 进度显示
        if (i + 1) % 50 == 0 or (i + 1) == len(base_names):
            print(f"      进度: {i + 1}/{len(base_names)}")

    # 生成划分文件
    print(f"\n[8/7] 生成划分文件 (train.txt, val.txt, test.txt)...")

    train_txt = data_root / 'train.txt'
    val_txt = data_root / 'val.txt'
    test_txt = data_root / 'test.txt'

    write_txt(train_files, train_txt)
    write_txt(val_files, val_txt)
    write_txt(test_files, test_txt)

    print(f"      {train_txt} ({len(train_files)} 个文件)")
    print(f"      {val_txt} ({len(val_files)} 个文件)")
    print(f"      {test_txt} ({len(test_files)} 个文件)")

    # 生成类别映射说明文件（包含尺寸和结构信息）
    print(f"\n[9/7] 生成类别映射说明文件...")

    metadata = {
        "生成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "数据根目录": str(data_root),
        "图像后缀": img_suffix,
        "标签后缀": ann_suffix,
        "类别数量": len(palette),
        "训练集数量": len(train_files),
        "验证集数量": len(val_files),
        "测试集数量": len(test_files),
        "随机种子": seed,
        "划分比例": f"{split[0]}:{split[1]}:{split[2]}"
    }

    final_class_names = write_class_mapping(mapping_file, palette, class_names,
                                            metadata, size_info, structure_info)
    print(f"      {mapping_file}")

    # 统计信息
    print(f"\n{'=' * 60}")
    print(f" 完成!")
    print(f"{'=' * 60}")
    print(f" 总计: {len(base_names)} 张图像")
    print(f" 转换成功: {stats['converted']} 张")
    print(f" 转换失败: {stats['failed']} 张")
    print(f"\n数据集划分:")
    print(f"  训练集: {len(train_files)} 张 (train.txt)")
    print(f"  验证集: {len(val_files)} 张 (val.txt)")
    print(f"  测试集: {len(test_files)} 张 (test.txt)")
    print(f"\n最终目录结构:")
    print(f"  {data_root}/")
    print(f"  ├── img/          (原始图像)")
    print(f"  ├── label/        (原始RGB标签)")
    print(f"  ├── index/        (单通道索引图) ← 新建")
    print(f"  ├── train.txt     ← 新建")
    print(f"  ├── val.txt       ← 新建")
    print(f"  ├── test.txt      ← 新建")
    print(f"  └── {MAPPING_FILE}  ← 新建")
    print(f"{'=' * 60}")

    # 打印映射文件内容预览
    print(f"\n{'=' * 60}")
    print(f" 类别映射关系预览 (保存于 {mapping_file})")
    print(f"{'=' * 60}")
    print(f"{'索引':<8} {'RGB颜色':<20} {'类别名称':<20}")
    print("-" * 60)
    for idx, rgb in enumerate(palette):
        rgb_str = f"({rgb[0]:3d}, {rgb[1]:3d}, {rgb[2]:3d})"
        name = final_class_names[idx] if idx < len(final_class_names) else f"class_{idx}"
        print(f"{idx:<8} {rgb_str:<20} {name:<20}")

    # 打印配置示例
    print(f"\n{'=' * 60}")
    print(f" 配置示例 (data_root = '{data_root}')")
    print(f"{'=' * 60}")
    
    # 尺寸信息（如果无法读取则为None）
    if size_info is not None:
        size_hint = f"""# 注意: 图像尺寸信息如下
#   尺寸范围: {size_info['min_height']}x{size_info['min_width']} ~ {size_info['max_height']}x{size_info['max_width']}
#   平均尺寸: {size_info['mean_height']}x{size_info['mean_width']}
#   最常见尺寸: {size_info['common_size'] if size_info['common_size'] else 'N/A'}"""
    else:
        size_hint = "# 注意: 无法读取图像尺寸信息"
    
    print(f"""
# 类别和调色板配置 (从 {MAPPING_FILE} 复制)
classes = {final_class_names}
palette = {palette}

{size_hint}
""")

    return stats


if __name__ == '__main__':
    process_dataset()
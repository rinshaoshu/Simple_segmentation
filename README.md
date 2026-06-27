# 语义分割训练框架

通用语义分割训练框架，支持多种数据集类型（RGB PNG/JPG、多波段 TIF 等）。

## 功能特性

- ✅ 支持 RGB 图像（PNG/JPG）和多波段 TIF
- ✅ 可配置的预处理流水线（MinMax 归一化 + Z-Score 标准化）
- ✅ 多种损失函数（CE、Dice、Focal、Tversky 等）
- ✅ 多种优化器和学习率调度器
- ✅ 混合精度训练（AMP）
- ✅ TTA（测试时增强）
- ✅ 早停机制
- ✅ 可视化工具（训练曲线、预测对比图）

---

## 项目结构

```
seg/
├── config.py          # 全局配置（所有参数在此修改）
├── dataset.py         # 数据集类（支持多格式读取）
├── dataloader.py      # DataLoader 工厂
├── train.py           # 训练主脚本
├── test.py            # 测试与评估脚本
├── predict.py         # 单张/批量推理脚本
├── models/            # 模型定义
│   ├── unet.py
│   ├── resnet34_unet.py
│   └── deeplabv3plus.py
├── loss.py            # 损失函数
├── optimizer.py       # 优化器
├── scheduler.py       # 学习率调度器
├── metrics.py         # 评估指标（IoU、Dice、PA 等）
├── logger.py          # 日志记录
├── utils.py           # 工具函数
└── requirements.txt   # 依赖包
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据集

数据集目录结构：

```
data/
├── img/               # 原始图像
│   ├── 001.png
│   ├── 002.png
│   └── ...
├── index/             # 单通道索引标签（由 palette2index.py 生成）
│   ├── 001.png
│   ├── 002.png
│   └── ...
├── train.txt          # 训练集文件列表（stem）
├── val.txt            # 验证集文件列表
└── test.txt           # 测试集文件列表
```

**生成 train.txt/val.txt/test.txt**：

```python
from utils import generate_split_files
generate_split_files(
    img_dir="data/img",
    output_dir="data",
    train_ratio=0.7,
    val_ratio=0.15,
    seed=42
)
```

### 3. 配置 config.py

修改 `config.py` 中的以下参数：

```python
# 数据路径
DATA_ROOT = "data"

# 类别定义
PALETTE = [
    [0, 0, 0],    # 0: 背景
    [255, 0, 0],  # 1: 滑坡
]
CLASSES = ["background", "landslide"]

# 图像预处理
IMG_SIZE = (256, 256)
IN_CHANNELS = 3  # RGB=3, 多波段=14, ...

# 预处理流水线
MINMAX_RANGES = [[0, 255], [0, 255], [0, 255]]  # 每个通道的 [min, max]
MEAN = [0.485, 0.456, 0.406]  # 每个通道的均值
STD = [0.229, 0.224, 0.225]   # 每个通道的标准差

PREPROCESS = {
    "minmax": True,   # 是否启用 MinMax 归一化
    "zscore": True,   # 是否启用 Z-Score 标准化
}

# 模型选择
MODEL_NAME = "unet"

# 训练参数
EPOCHS = 100
BATCH_SIZE = 4
LR = 1e-4
```

### 4. 训练

```bash
python train.py
```

**断点续训**：

```bash
python train.py --resume runs/exp01/checkpoints/last.pth
```

**预训练权重加载**：

```bash
python train.py --pretrained path/to/weights.pth
```

### 5. 测试

```bash
python test.py
```

**指定权重**：

```bash
python test.py --weights runs/exp01/checkpoints/best.pth
```

**关闭 TTA**：

```bash
python test.py --no-tta
```

### 6. 推理（无标签）

```bash
python predict.py --input path/to/image.png
```

**批量推理**：

```bash
python predict.py --input path/to/folder/
```

---

## 数据集支持

### RGB 图像（PNG/JPG）

- 自动用 PIL 读取
- 支持 3 通道（RGB）和 1 通道（灰度）
- 数据类型：uint8（0~255）

**配置示例**：

```python
IN_CHANNELS = 3
MINMAX_RANGES = [[0, 255], [0, 255], [0, 255]]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
```

### 多波段 TIF

- 自动用 rasterio 读取
- 支持任意通道数（1, 3, 14, ...）
- 支持多种数据类型（uint8, uint16, float32 等）

**配置示例（14 波段）**：

```python
IN_CHANNELS = 14
MINMAX_RANGES = [
    [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1],
    [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1]
]
MEAN = [-0.4914, -0.3074, -0.1277, -0.0625, 0.0439, 0.0803, 0.0644,
        0.0802, 0.3000, 0.4082, 0.0823, 0.0516, 0.3338, 0.7819]
STD = [0.9325, 0.8775, 0.8860, 0.8869, 0.8857, 0.8418, 0.8354,
       0.8491, 0.9061, 1.6072, 0.8848, 0.9232, 0.9018, 1.2913]
```

---

## 预处理流水线

### 阶段 1: MinMax 归一化

将每个通道的数值缩放到 [0, 1] 或 [-1, 1]：

```
x' = (x - min) / (max - min)
```

**配置**：

```python
MINMAX_RANGES = [[0, 255], [0, 255], [0, 255]]  # 每个通道的 [min, max]
PREPROCESS = {"minmax": True, "zscore": True}
```

**关闭 MinMax**：

```python
PREPROCESS = {"minmax": False, "zscore": True}
```

### 阶段 2: Z-Score 标准化

将每个通道的数值标准化到 N(0,1)：

```
x' = (x - mean) / std
```

**配置**：

```python
MEAN = [0.485, 0.456, 0.406]  # 每个通道的均值
STD = [0.229, 0.224, 0.225]   # 每个通道的标准差
```

**关闭 Z-Score**：

```python
PREPROCESS = {"minmax": True, "zscore": False}
```

### 组合示例

| MinMax | Z-Score | 效果 |
|--------|---------|------|
| ✅ | ✅ | `(x/255 - mean) / std`（ImageNet 标准） |
| ✅ | ❌ | `(x - min) / (max - min)`（缩放到 [0, 1]） |
| ❌ | ✅ | `(x - mean) / std`（不缩放，直接标准化） |
| ❌ | ❌ | 原始值（float32） |

---

## 标签格式

**标签必须为单通道索引图**，值域 `{0, 1, 2, ..., NUM_CLASSES-1}`。

### 从 RGB 标签生成索引图

如果标签是 RGB 彩色图（调色板着色），用 `palette2index.py` 转换：

```bash
python palette2index.py
```

**输入**：`label/` 目录下的 RGB 标签（PNG/TIF）  
**输出**：`index/` 目录下的单通道索引图（PNG）

---

## 模型支持

### 内置模型

| 模型 | 说明 |
|------|------|
| `unet` | 标准 U-Net |
| `resnet34_unet` | ResNet34 编码器 + U-Net 解码器 |
| `deeplabv3plus` | DeepLabV3+ |

### 自定义模型

1. 在 `models/` 目录下创建新模型文件（如 `mymodel.py`）
2. 定义模型类，并设置 `__model_name__ = "mymodel"`
3. 在 `config.py` 中设置 `MODEL_NAME = "mymodel"`

---

## 损失函数

| 损失函数 | 配置值 | 说明 |
|---------|--------|------|
| Cross Entropy | `"ce"` | 标准 CE |
| Dice Loss | `"dice"` | 处理类别不平衡 |
| Combined | `"combined"` | CE + Dice |
| Focal Loss | `"focal"` | 难例挖掘 |
| Tversky | `"tversky"` | 控制 FP/FN 权重 |

**配置示例**：

```python
LOSS_NAME = "combined"
CE_WEIGHT = 0.5
DICE_WEIGHT = 0.5
```

---

## 评估结果

测试完成后，结果保存在 `runs/exp01/predictions/`：

```
predictions/
├── color/             # 彩色分割图
│   ├── 001_color.png
│   └── ...
├── index/             # 单通道索引图
│   ├── 001.png
│   └── ...
├── vis/               # 可视化对比图
│   └── visualization.png
└── prob/              # 概率图（.npy，可选）
```

**指标保存位置**：`runs/exp01/results/metrics.csv`

---

## 常见问题

### 1. 如何支持新的数据集？

1. 准备图像（`img/`）和标签（`label/`）
2. 如果用 RGB 标签，运行 `palette2index.py` 生成索引图
3. 修改 `config.py` 中的 `PALETTE`、`CLASSES`、`NUM_CLASSES`
4. 生成 `train.txt/val.txt/test.txt`

### 2. 多波段 TIF 读取失败？

安装 rasterio：

```bash
pip install rasterio
```

### 3. 如何关闭数据增强？

当前框架**默认无数据增强**（翻转/旋转/裁剪已全部移除）。

如需添加数据增强，修改 `dataset.py` 的 `__getitem__` 方法。

### 4. 如何恢复训练？

```bash
python train.py --resume runs/exp01/checkpoints/last.pth
```

### 5. 如何可视化训练过程？

训练日志保存在 `runs/exp01/logs/`，可用 TensorBoard 查看：

```bash
tensorboard --logdir=runs/exp01/logs
```

---

## 许可证

MIT License

---

## 更新日志

### 2026-06-27
- ✅ 添加多波段 TIF 支持（rasterio）
- ✅ 添加可配置的预处理流水线（MinMax + Z-Score）
- ✅ 添加配置检查（MINMAX_RANGES/MEAN/STD 长度验证）
- ✅ 更新 README 和 requirements.txt

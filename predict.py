"""
predict.py  ——  单张图像或文件夹批量推理

与 test.py 的区别:
  - test.py 依赖 test.txt，面向有标签的评估
  - predict.py 接受任意图像路径/文件夹，纯推理，无需标签

TTA 与概率图由顶部常量控制。

输出:
  - color/xxxx_color.png        : 彩色分割图（所有图像）
  - compare/compare_0001.png    : 对比大图（每4张拼一张，3行×4列）

用法:
    python predict.py --input path/to/image.tif
    python predict.py --input path/to/folder/
    python predict.py --input index.tif --weights xxx.pth --no-tta

  设置顶部 PRED_* 常量后，可直接:
    python predict.py
"""

import argparse
import os
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# 过滤 rasterio 的 NotGeoreferencedWarning
warnings.filterwarnings("ignore", message=".*NotGeoreferenced.*")

try:
    import rasterio
except ImportError:
    rasterio = None

from models import build_model
from utils  import get_device, colorize_mask, blend_image_mask


# ==================================================================
#  预测配置（独立配置，不依赖 config.py）
# ==================================================================
PRED_MODEL   = "unet"                                    # 模型名称
PRED_WEIGHTS = ""              # 权重路径（空=需 --weights 指定）
PRED_INPUT   = ""                                        # 输入路径或文件夹（空=必须用 --input）
PRED_OUTPUT  = ""                                        # 输出目录（空=默认 runs/predict/predictions）

PRED_IMG_SIZE   = (256, 256)    # (H, W)
PRED_MEAN       = [0.485, 0.456, 0.406]
PRED_STD        = [0.229, 0.224, 0.225]
PRED_IN_CHANNELS = 3

# 预处理配置（与 config.py 保持一致）
PRED_PREPROCESS = {
    "minmax":   False,  # 是否启用 MinMax 归一化
    "zscore":   True,   # 是否启用 Z-Score 标准化
}
PRED_MINMAX_RANGES = None  # MinMax 范围，格式: [[min, max], ...]，None 表示不启用

# ---- 类别定义（必须与训练时一致）----
PRED_PALETTE = [
    [0,   0,   0],    # 0: 背景
    [255, 0,   0],    # 1: 滑坡
]
PRED_NUM_CLASSES = len(PRED_PALETTE)

# ---- 模型构建参数（与 config.py 模型专属参数一致）----
PRED_MODEL_PARAMS = {}          # 可覆盖默认参数，如 {"base_features": 64, "bilinear": True}

# ---- 其他 ----
PRED_DEVICE = "cuda"            # "cuda" | "cpu"
PRED_COMPARE_INTERVAL = 4       # 每 N 张保存一张对比图
PRED_OVERLAY_ALPHA   = 0.3      # 融合图叠加透明度 (0~1)

# ---- TTA (测试时增强) ----
TTA_ENABLED = False                 # TTA 总开关
TTA_HFLIP   = True                  # 水平翻转 + 翻转回
TTA_VFLIP   = True                  # 垂直翻转 + 翻转回

# ---- 概率图 ----
SAVE_PROB_MAP = False               # 额外保存 softmax 概率图 (.npy)

# ==================================================================
#  文件扩展名常量
# ==================================================================
IMG_EXTS = {".tif", ".TIF", ".tiff", ".TIFF", ".png", ".PNG", ".jpg", ".JPG", ".jpeg", ".JPEG"}


# ==================================================================
#  预处理
# ==================================================================
def _preprocess(img_path: str):
    """读取并预处理单张图像 → (归一化 tensor, 原图 array)"""
    img_path = Path(img_path)
    
    # 根据文件格式读取
    if img_path.suffix.lower() in (".tif", ".tiff"):
        # TIF 格式：用 rasterio 读取
        with rasterio.open(img_path) as src:
            img = src.read()  # (C, H, W)
        img = np.transpose(img, (1, 2, 0)).astype(np.float32)  # (H, W, C)
        
        # resize（用torch）
        import torch.nn.functional as F
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
        img_tensor = F.interpolate(img_tensor, PRED_IMG_SIZE, mode='bilinear', align_corners=False)
        img = img_tensor.squeeze(0).permute(1, 2, 0).numpy()
        
        # 原图（用于对比图）
        orig = img.copy()
        
    else:
        # 非 TIF 格式：用 PIL 读取
        img = Image.open(img_path)
        if img.mode != "RGB" and PRED_IN_CHANNELS == 3:
            img = img.convert("RGB")
        img = img.resize((PRED_IMG_SIZE[1], PRED_IMG_SIZE[0]), 2)  # 2=Image.BILINEAR

        # 原图（用于对比图）
        orig = np.array(img, dtype=np.uint8)

        # 转为 float32 并归一化到 [0, 1]
        img = np.array(img, dtype=np.float32)
        if img.ndim == 2:
            img = img[..., None]
    
    # 确保通道数正确
    if img.ndim == 2:
        img = img[..., None]
    assert img.shape[-1] == PRED_IN_CHANNELS, \
        f"图像通道数 {img.shape[-1]} 与 PRED_IN_CHANNELS={PRED_IN_CHANNELS} 不匹配！"
    
    # 预处理（与 dataset.py 保持一致）
    # 阶段1: MinMax 归一化
    if PRED_PREPROCESS["minmax"] and PRED_MINMAX_RANGES is not None:
        for c, (min_val, max_val) in enumerate(PRED_MINMAX_RANGES):
            img[..., c] = (img[..., c] - min_val) / (max_val - min_val)
    
    # 阶段2: Z-Score 标准化
    if PRED_PREPROCESS["zscore"]:
        mean = np.array(PRED_MEAN, dtype=np.float32).reshape(1, 1, -1)
        std  = np.array(PRED_STD,  dtype=np.float32).reshape(1, 1, -1)
        img  = (img - mean) / std
    
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)   # (1, C, H, W)
    return tensor, orig


# ==================================================================
#  TTA 单张推理
# ==================================================================
@torch.no_grad()
def _forward_one(model, tensor, device) -> torch.Tensor:
    """单路前向"""
    return model(tensor.to(device)).cpu()   # (1, C, H, W)


def tta_inference_one(model, tensor, device) -> torch.Tensor:
    """
    对单张图做 TTA: 原图 + hflip + vflip + hflip+vflip → 平均 logits

    Returns:
        (1, C, H, W) 平均 logits
    """
    if not TTA_ENABLED:
        return _forward_one(model, tensor, device)

    logits_list = []

    # view 0: 原图
    logits_list.append(_forward_one(model, tensor, device))

    # view 1: 水平翻转
    if TTA_HFLIP:
        flipped = torch.flip(tensor, dims=[-1])
        out     = _forward_one(model, flipped, device)
        logits_list.append(torch.flip(out, dims=[-1]))

    # view 2: 垂直翻转
    if TTA_VFLIP:
        flipped = torch.flip(tensor, dims=[-2])
        out     = _forward_one(model, flipped, device)
        logits_list.append(torch.flip(out, dims=[-2]))

    # view 3: 水平 + 垂直翻转
    if TTA_HFLIP and TTA_VFLIP:
        flipped = torch.flip(torch.flip(tensor, dims=[-1]), dims=[-2])
        out     = _forward_one(model, flipped, device)
        logits_list.append(torch.flip(torch.flip(out, dims=[-1]), dims=[-2]))

    return torch.stack(logits_list).mean(dim=0)


# ==================================================================
#  融合图创建
# ==================================================================
def _create_fusion(orig: np.ndarray, color: np.ndarray, alpha: float = 0.3) -> np.ndarray:
    """
    创建融合图: 原图 + alpha透明度的彩色分割图

    orig:  (H, W, 3) uint8
    color: (H, W, 3) uint8
    alpha: 透明度 (0~1)

    Returns:
        (H, W, 3) uint8 融合图
    """
    # 确保 orig 是 3 通道
    if orig.ndim == 2:
        orig = np.stack([orig] * 3, axis=-1)
    elif orig.shape[-1] == 1:
        orig = np.stack([orig[..., 0]] * 3, axis=-1)
    elif orig.shape[-1] > 3:
        orig = orig[..., :3]

    # 确保 color 是 3 通道
    if color.ndim == 2:
        color = np.stack([color] * 3, axis=-1)

    # 融合
    fusion = (orig.astype(np.float32) * (1 - alpha) + color.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)
    return fusion


# ==================================================================
#  单张推理
# ==================================================================
@torch.no_grad()
def predict_one(model, img_path: str, device: torch.device,
                palette=None):
    """
    推理单张图像，返回:
      - pred:    (H, W) uint8 索引图
      - orig:    (H, W, 3) uint8 原图
      - color:   (H, W, 3) uint8 彩色分割图
      - fusion:  (H, W, 3) uint8 融合图
    """
    tensor, orig = _preprocess(img_path)
    tensor       = tensor.to(device)
    logits       = tta_inference_one(model, tensor, device)   # (1, C, H, W)
    pred         = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    if palette is None:
        palette = [tuple(rgb) for rgb in PRED_PALETTE]
    color = colorize_mask(pred, palette, PRED_NUM_CLASSES)

    # 原图（用于叠加）—— 多光谱取前 3 波段
    orig_disp = orig[..., :3] if orig.ndim == 3 and orig.shape[-1] >= 3 else orig

    # 融合图
    fusion = _create_fusion(orig_disp, color, alpha=PRED_OVERLAY_ALPHA)

    return pred, orig_disp, color, fusion


# ==================================================================
#  保存 color 图
# ==================================================================
def _save_color(color: np.ndarray, save_path: str):
    """保存彩色分割图"""
    Image.fromarray(color).save(save_path)


# ==================================================================
#  拼接对比大图 (3行 × 4列)
# ==================================================================
def _save_compare_grid(orig_list: "list[np.ndarray]",
                       color_list: "list[np.ndarray]",
                       fusion_list: "list[np.ndarray]",
                       save_path: str,
                       max_cols: int = 4):
    """
    拼接对比大图: 3行 × N列 (N <= max_cols)

    第1行: 原图
    第2行: 彩色分割图
    第3行: 融合图

    布局:
      - 每个方块之间: 上下左右隔 10px 白色像素
      - 边缘: 20px 白色边框
    """
    n = len(orig_list)
    assert n <= max_cols, f"图像数量 {n} 超过最大列数 {max_cols}"

    # 确保所有图像尺寸一致
    h, w = orig_list[0].shape[:2]

    # 布局参数
    border    = 20   # 边缘边框宽度
    gap       = 10   # 方块之间间隔

    # 画布尺寸
    canvas_h = border * 2 + h * 3 + gap * 2   # 上下边框 + 3行图像 + 2个行间间隔
    canvas_w = border * 2 + w * n + gap * (n - 1)  # 左右边框 + n列图像 + (n-1)个列间间隔

    # 创建白色画布
    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255

    # 填充图像
    for c in range(n):  # 列
        x_start = border + c * (w + gap)

        # 第1行: 原图
        y_start_1 = border
        canvas[y_start_1:y_start_1+h, x_start:x_start+w] = orig_list[c]

        # 第2行: 彩色分割图
        y_start_2 = border + h + gap
        canvas[y_start_2:y_start_2+h, x_start:x_start+w] = color_list[c]

        # 第3行: 融合图
        y_start_3 = border + (h + gap) * 2
        canvas[y_start_3:y_start_3+h, x_start:x_start+w] = fusion_list[c]

    Image.fromarray(canvas).save(save_path)
    print(f"  [compare] → {save_path}")


# ==================================================================
#  构建 predict 专用 Config 对象（供 build_model 使用）
# ==================================================================
class _PredictConfig:
    """最小 Config 对象，仅提供 build_model 所需属性"""
    def __init__(self):
        self.MODEL_NAME  = PRED_MODEL
        self.MODEL_PARAMS = PRED_MODEL_PARAMS
        self.NUM_CLASSES  = PRED_NUM_CLASSES
        self.IN_CHANNELS  = PRED_IN_CHANNELS

    def get_model_params(self):
        return self.MODEL_PARAMS.get(self.MODEL_NAME.lower(), {})


# ==================================================================
#  主入口
# ==================================================================
def main(args):
    global TTA_ENABLED, TTA_HFLIP, TTA_VFLIP

    # ---- 模型选择 ----
    if args.model:
        model_name = args.model
    else:
        model_name = PRED_MODEL

    # ---- 权重 ----
    if args.weights:
        weights = args.weights
    elif PRED_WEIGHTS:
        weights = PRED_WEIGHTS
    else:
        raise ValueError("请通过 --weights 指定权重路径，或在 predict.py 顶部设置 PRED_WEIGHTS")

    # ---- TTA ----
    if args.no_tta:
        TTA_ENABLED = False
    if args.tta_hflip is not None:
        TTA_HFLIP = args.tta_hflip
    if args.tta_vflip is not None:
        TTA_VFLIP = args.tta_vflip

    # ---- 输入路径: 命令行 > 本地配置 ----
    input_path = args.input or PRED_INPUT
    if not input_path:
        raise ValueError(
            "请指定输入路径: --input path 或在 predict.py 顶部设置 PRED_INPUT"
        )

    # ---- 输出路径: 命令行 > 本地配置 > 默认 ----
    output_dir = args.output or PRED_OUTPUT or os.path.join("runs", "predict", "predictions")

    # ---- 构建 config 并加载模型 ----
    pred_cfg = _PredictConfig()
    pred_cfg.MODEL_NAME = model_name
    device = get_device(PRED_DEVICE)
    model  = build_model(pred_cfg).to(device)

    if not os.path.exists(weights):
        raise FileNotFoundError(
            f"权重文件不存在: {weights}\n"
            f"请先运行 train.py，或通过 --weights 指定路径"
        )
    ckpt  = torch.load(weights, map_location="cpu")
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    model.eval()
    print(f"[predict] 模型: {model_name}")
    print(f"[predict] 加载权重: {weights}")

    # ---- 收集输入文件 ----
    inp = Path(input_path)
    if inp.is_file():
        img_paths = [str(inp)]
    elif inp.is_dir():
        img_paths = sorted(
            str(p) for p in inp.iterdir()
            if p.suffix in IMG_EXTS or p.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
        )
    else:
        raise FileNotFoundError(f"输入路径不存在: {input_path}")

    # ---- 子目录 ----
    color_dir   = os.path.join(output_dir, "color")
    compare_dir = os.path.join(output_dir, "compare")
    os.makedirs(color_dir,   exist_ok=True)
    os.makedirs(compare_dir, exist_ok=True)

    interval = PRED_COMPARE_INTERVAL

    tta_str = ("TTA:" +
               (f" hflip" if TTA_ENABLED and TTA_HFLIP else "") +
               (f" vflip" if TTA_ENABLED and TTA_VFLIP else ""))
    if not TTA_ENABLED:
        tta_str = "TTA: off"

    print(f"[predict] 共 {len(img_paths)} 张图像")
    print(f"[predict] color 图  → {color_dir}")
    print(f"[predict] 对比大图   → {compare_dir}  (每 {interval} 张拼一张)")
    print(f"[predict] {tta_str}")

    # ---- 推理并收集 ----
    orig_batch   = []
    color_batch  = []
    fusion_batch = []
    compare_idx  = 0

    for i, path in enumerate(tqdm(img_paths, desc="推理"), 1):
        pred, orig, color, fusion = predict_one(model, path, device)

        # 保存 color 图
        stem = Path(path).stem
        _save_color(color, os.path.join(color_dir, f"{stem}_color.png"))

        # 收集到 batch
        orig_batch.append(orig)
        color_batch.append(color)
        fusion_batch.append(fusion)

        # 每 interval 张拼一张对比大图
        if len(orig_batch) >= interval:
            compare_idx += 1
            _save_compare_grid(
                orig_batch,
                color_batch,
                fusion_batch,
                os.path.join(compare_dir, f"compare_{compare_idx:04d}.png"),
                max_cols=interval
            )
            # 清空 batch
            orig_batch   = []
            color_batch  = []
            fusion_batch = []

    # 处理剩余图像 (不足 interval 张)
    if len(orig_batch) > 0:
        compare_idx += 1
        _save_compare_grid(
            orig_batch,
            color_batch,
            fusion_batch,
            os.path.join(compare_dir, f"compare_{compare_idx:04d}.png"),
            max_cols=len(orig_batch)
        )

    print(f"\n[predict] 推理完成")
    print(f"[predict] color 图:  {color_dir}")
    print(f"[predict] 对比大图:  {compare_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="单张/文件夹推理脚本")
    parser.add_argument("--input",      default="",  help="图像文件或文件夹路径（空=用 predict.py 顶部 PRED_INPUT）")
    parser.add_argument("--output",     default="",  help="输出目录（默认 runs/predict/predictions）")
    parser.add_argument("--weights",    default="",  help="权重文件路径（空=用 predict.py 顶部 PRED_WEIGHTS）")
    parser.add_argument("--model",      default="",  help="模型名称（空=用 predict.py 顶部 PRED_MODEL）")
    parser.add_argument("--no-tta",     action="store_true", help="关闭 TTA")
    parser.add_argument("--tta-hflip",  type=lambda x: x.lower() == "true", default=None,
                        help="是否水平翻转 (true/false)")
    parser.add_argument("--tta-vflip",  type=lambda x: x.lower() == "true", default=None,
                        help="是否垂直翻转 (true/false)")
    args = parser.parse_args()
    main(args)

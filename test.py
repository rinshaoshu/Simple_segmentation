"""
test.py  ——  测试与推理脚本

用法:
    python test.py                           # 加载 cfg.BEST_MODEL，带 TTA
    python test.py --weights path/to/xxx.pth
    python test.py --no-label               # 无标签纯推理
    python test.py --no-tta                 # 关闭 TTA

TTA (测试时增强):
    对每张图做 [原图, 水平翻转, 垂直翻转, 水平+垂直翻转] 共 最多 4 路推理，
    翻转回 logits 后取均值 → argmax。由顶部 TTA_ENABLED / TTA_HFLIP / TTA_VFLIP 控制。

概率图:
    若 SAVE_PROB_MAP = True，额外保存 softmax 后各通道概率 (.npy)。
"""

import argparse
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from config import cfg
from models import build_model
from dataloader import get_dataloader
from metrics import SegMetrics


# ==================================================================
#  测试配置
# ==================================================================
# 测试时加载的权重（留空则自动使用 cfg.BEST_MODEL）
TEST_WEIGHTS = ""

# ---- TTA (测试时增强) ----
TTA_ENABLED = True                 # TTA 总开关
TTA_HFLIP   = True                  # 水平翻转 + 翻转回
TTA_VFLIP   = True                  # 垂直翻转 + 翻转回

# ---- 概率图保存 ----
SAVE_PROB_MAP = False               # 额外保存 softmax 概率图 (.npy)

# ---- 可视化大图 ----
VIS_SAMPLE_COUNT = 4                # 随机采样数量（生成 N 列对比大图）
VIS_OVERLAY_ALPHA = 0.3             # 预测叠加透明度 (0~1)
PALETTE = np.array(cfg.PALETTE, dtype=np.uint8)

# 标签可视化专用调色板：背景白色（避免黑底看不清）
_label_palette = cfg.PALETTE.copy()
_label_palette[0] = [255, 255, 255]      # 第 0 类（背景）→ 白色
LABEL_PALETTE = np.array(_label_palette, dtype=np.uint8)


def idx_to_color(pred: np.ndarray) -> np.ndarray:
    return PALETTE[pred]


def label_to_color(lbl: np.ndarray) -> np.ndarray:
    """标签着色：背景白色"""
    return LABEL_PALETTE[lbl]


# ------------------------------------------------------------------ #
#  可视化工具
# ------------------------------------------------------------------ #
def _create_fusion(orig: np.ndarray, color: np.ndarray,
                   alpha: float = VIS_OVERLAY_ALPHA) -> np.ndarray:
    """
    创建原图 + 分割叠加融合图。

    orig:  (H, W, 3) uint8 原图
    color: (H, W, 3) uint8 彩色分割图
    alpha: 叠加透明度 (0~1)

    Returns:
        (H, W, 3) uint8 融合图
    """
    # 确保 orig 为 3 通道
    if orig.ndim == 2:
        orig = np.stack([orig] * 3, axis=-1)
    elif orig.shape[-1] == 1:
        orig = np.stack([orig[..., 0]] * 3, axis=-1)
    elif orig.shape[-1] > 3:
        orig = orig[..., :3]

    # 确保 color 为 3 通道
    if color.ndim == 2:
        color = np.stack([color] * 3, axis=-1)

    return (orig.astype(np.float32) * (1 - alpha) +
            color.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)


def _save_vis_grid(orig_list: "list[np.ndarray]",
                   label_list: "list[np.ndarray]",
                   pred_list: "list[np.ndarray]",
                   fusion_list: "list[np.ndarray]",
                   save_path: str):
    """
    拼接 4 行 × N 列可视化大图:

      第 1 行: 原始图像
      第 2 行: 真实标签
      第 3 行: 模型预测
      第 4 行: 预测叠加 (fusion)

    布局：
      - 每个方块之间: 上下左右隔 10px 白色像素
      - 边缘: 20px 白色边框
    """
    n = len(orig_list)
    h, w = orig_list[0].shape[:2]

    border = 20   # 边缘边框
    gap    = 10   # 方块间隔

    canvas_h = border * 2 + h * 4 + gap * 3      # 4 行
    canvas_w = border * 2 + w * n + gap * (n - 1)  # n 列

    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255

    for c in range(n):
        x0 = border + c * (w + gap)

        # 第 1 行: 原图
        y0_1 = border
        canvas[y0_1:y0_1 + h, x0:x0 + w] = orig_list[c]

        # 第 2 行: 真实标签
        y0_2 = border + h + gap
        canvas[y0_2:y0_2 + h, x0:x0 + w] = label_list[c]

        # 第 3 行: 预测
        y0_3 = border + (h + gap) * 2
        canvas[y0_3:y0_3 + h, x0:x0 + w] = pred_list[c]

        # 第 4 行: 叠加
        y0_4 = border + (h + gap) * 3
        canvas[y0_4:y0_4 + h, x0:x0 + w] = fusion_list[c]

    Image.fromarray(canvas).save(save_path)
    print(f"可视化大图已保存至 {save_path}")


# ------------------------------------------------------------------ #
#  模型加载
# ------------------------------------------------------------------ #
def load_model(weights_path, device):
    model = build_model(cfg).to(device)
    ckpt  = torch.load(weights_path, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    print(f"已加载权重: {weights_path}")
    return model


# ------------------------------------------------------------------ #
#  TTA 批量推理
# ------------------------------------------------------------------ #
@torch.no_grad()
def _model_forward(model, imgs, device):
    """单路前向"""
    return model(imgs.to(device)).cpu()


def tta_inference(model, imgs, device) -> torch.Tensor:
    """
    TTA: 对 batch 做多路推理，翻转回 logits 后取均值。

    Returns:
        (B, C, H, W) 平均 logits
    """
    if not TTA_ENABLED:
        return _model_forward(model, imgs, device)

    logits_list = []

    # view 0: 原图
    logits_list.append(_model_forward(model, imgs, device))

    # view 1: 水平翻转
    if TTA_HFLIP:
        flipped = torch.flip(imgs, dims=[-1])
        out     = _model_forward(model, flipped, device)
        logits_list.append(torch.flip(out, dims=[-1]))

    # view 2: 垂直翻转
    if TTA_VFLIP:
        flipped = torch.flip(imgs, dims=[-2])
        out     = _model_forward(model, flipped, device)
        logits_list.append(torch.flip(out, dims=[-2]))

    # view 3: 水平 + 垂直翻转
    if TTA_HFLIP and TTA_VFLIP:
        flipped = torch.flip(torch.flip(imgs, dims=[-1]), dims=[-2])
        out     = _model_forward(model, flipped, device)
        logits_list.append(torch.flip(torch.flip(out, dims=[-1]), dims=[-2]))

    return torch.stack(logits_list).mean(dim=0)


# ------------------------------------------------------------------ #
#  主测试逻辑
# ------------------------------------------------------------------ #
def run_test(weights_path: str, use_label: bool):
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")

    model = load_model(weights_path, device)

    pred_color = Path(cfg.PRED_DIR) / "color"
    pred_index = Path(cfg.PRED_DIR) / "index"
    pred_color.mkdir(parents=True, exist_ok=True)
    pred_index.mkdir(parents=True, exist_ok=True)

    # 概率图目录
    prob_dir = None
    if SAVE_PROB_MAP:
        prob_dir = Path(cfg.PRED_DIR) / "prob"
        prob_dir.mkdir(parents=True, exist_ok=True)

    # 可视化目录 + 随机采样
    vis_dir = Path(cfg.PRED_DIR) / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    loader  = get_dataloader("test", augment=False)
    ds      = loader.dataset
    metrics = SegMetrics(cfg.NUM_CLASSES) if use_label else None

    # 随机选择 N 张用于可视化
    vis_n    = min(VIS_SAMPLE_COUNT, len(ds.stems))
    vis_pool = random.sample(ds.stems, vis_n)
    vis_data = {s: {} for s in vis_pool}   # stem → {orig, lbl, pred}

    tta_str = ("TTA:" +
               (f" hflip" if TTA_ENABLED and TTA_HFLIP else "") +
               (f" vflip" if TTA_ENABLED and TTA_VFLIP else ""))
    if not TTA_ENABLED:
        tta_str = "TTA: off"
    print(f"测试集共 {len(loader.dataset)} 张  |  {tta_str}")
    print(f"可视化采样 {vis_n} 张: {vis_pool}")

    for imgs, stems in tqdm(loader, desc="推理"):
        # ── TTA 推理 → logits ─────────────────────────────────────
        logits = tta_inference(model, imgs, device)   # (B, C, H, W)
        preds  = logits.argmax(dim=1)                  # (B, H, W)

        # ── 指标计算 ──────────────────────────────────────────────
        if use_label and metrics is not None:
            lbls = torch.stack([
                torch.from_numpy(ds._load_label(s)).long() for s in stems
            ]).to(device)
            metrics.update(preds, lbls)

        # ── 保存分割结果 + 收集可视化数据 ──────────────────────────
        for i, stem in enumerate(stems):
            pred_np = preds[i].cpu().numpy().astype(np.uint8)
            Image.fromarray(idx_to_color(pred_np)).save(pred_color / f"{stem}.png")
            Image.fromarray(pred_np).save(pred_index / f"{stem}.png")

            # 收集可视化数据
            if stem in vis_data:
                orig = ds._load_image(stem)   # (H, W, C) uint8
                lbl  = ds._load_label(stem)   # (H, W) int64
                vis_data[stem]["orig"] = orig
                vis_data[stem]["lbl"]  = lbl
                vis_data[stem]["pred"] = pred_np

        # ── 概率图 (B, C, H, W) ────────────────────────────────────
        if prob_dir is not None:
            prob = F.softmax(logits, dim=1)
            for i, stem in enumerate(stems):
                prob_np = prob[i].cpu().numpy()     # (C, H, W)
                np.save(prob_dir / f"{stem}.npy", prob_np)

    # ---- 生成可视化大图 ----
    if vis_pool:
        orig_list   = []
        label_list  = []
        pred_list   = []
        fusion_list = []

        for stem in vis_pool:
            orig      = vis_data[stem]["orig"]
            lbl_np    = vis_data[stem]["lbl"].astype(np.uint8)
            pred_np   = vis_data[stem]["pred"]

            # 原图显示：取前 3 通道
            if orig.ndim == 2:
                orig_disp = np.stack([orig] * 3, axis=-1)
            elif orig.shape[-1] >= 3:
                orig_disp = orig[..., :3]
            else:
                orig_disp = np.stack([orig[..., 0]] * 3, axis=-1)

            # GT：灰度图（高斯模糊平滑锯齿，仅可视化，不影响指标）
            lbl_gray = (lbl_np.astype(np.float32) / max(1, lbl_np.max()) * 255).astype(np.uint8)
            lbl_gray = cv2.GaussianBlur(lbl_gray, (5, 5), 1.5)
            lbl_color = np.stack([lbl_gray] * 3, axis=-1)
            pred_color = idx_to_color(pred_np)
            fusion     = _create_fusion(orig_disp, pred_color)

            orig_list.append(orig_disp)
            label_list.append(lbl_color)
            pred_list.append(pred_color)
            fusion_list.append(fusion)

        _save_vis_grid(orig_list, label_list, pred_list, fusion_list,
                       str(vis_dir / "visualization.png"))

    # ---- 打印指标 ----
    if use_label and metrics:
        result = metrics.compute()
        print("\n========== 测试集指标 ==========")
        for k, v in result.items():
            print(f"  {k:15s} = {v:.4f}")

        # 保存 6 个指标到 CSV
        target_metrics = ["mIoU", "mF1", "mPrecision", "mRecall", "mAcc", "mMCC"]
        results_dir = Path(cfg.PRED_DIR).parent / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        csv_path = results_dir / "metrics.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            f.write("metric,value\n")
            for m in target_metrics:
                v = result.get(m, 0.0)
                f.write(f"{m},{v:.4f}\n")
        print(f"指标已保存至 {csv_path}")

    print(f"预测结果已保存至 {cfg.PRED_DIR}/")
    if prob_dir:
        print(f"概率图已保存至 {prob_dir}/  (.npy 格式)")
    if vis_pool:
        print(f"可视化大图已保存至 {vis_dir}/")


# ------------------------------------------------------------------ #
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights",  type=str, default="")
    parser.add_argument("--no-label", action="store_true")
    parser.add_argument("--no-tta",   action="store_true")
    args = parser.parse_args()

    if args.no_tta:
        TTA_ENABLED = False

    weights = args.weights or TEST_WEIGHTS or cfg.BEST_MODEL
    run_test(weights, use_label=not args.no_label)

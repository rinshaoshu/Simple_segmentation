"""
train.py  ——  一键训练主脚本
所有参数均在 config.py 中配置，此文件无需修改。

用法:
    # 全新训练
    python train.py

    # 断点续训（恢复 epoch + optimizer + best_val）
    python train.py --resume runs/exp01/checkpoints/last.pth

    # 预训练加载（只加载权重，从头开始训练）
    python train.py --pretrained runs/exp01/checkpoints/best.pth
    python train.py --pretrained my_weights.pth

    # 覆盖实验名
    python train.py --exp exp02
"""

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from config import cfg
from models     import build_model
from loss       import build_loss
from optimizer  import build_optimizer
from scheduler  import build_scheduler
from dataloader import get_dataloader
from metrics    import SegMetrics
from logger     import TrainLogger


# ==================================================================
#  工具
# ==================================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def save_checkpoint(state: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str, model, optimizer=None):
    """断点续训：恢复 model + optimizer + epoch + best_val"""
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    epoch    = ckpt.get("epoch",    0)
    best_val = ckpt.get("best_val", 0.0)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return epoch, best_val


def load_pretrained_weights(path: str, model):
    """
    预训练加载：仅加载模型权重（不恢复 optimizer/epoch）。

    与 load_checkpoint 的区别：
      - strict=False → 允许 key 不完全匹配（结构差异不报错）
      - 不恢复 optimizer → Adam 动量从零开始
      - 不恢复 epoch   → 从 第1轮 开始

    适用场景：
      - 加载 ImageNet 预训练 backbone → 接自己的 decoder 训练
      - 加载另一个实验的 best.pth → 在新数据集上微调
      - 加载任意 .pth 文件 → 只要 key 能对上就生效
    """
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  [pretrained] 缺失 keys ({len(missing)} 个)，将保持随机初始化")
    if unexpected:
        print(f"  [pretrained] 多余 keys ({len(unexpected)} 个)，已忽略")
    if not missing and not unexpected:
        print(f"  [pretrained] 全部匹配，权重已加载")


# ==================================================================
#  单 epoch 训练
# ==================================================================
def train_one_epoch(model, loader, optimizer, criterion,
                    scaler, device, logger, epoch):
    model.train()
    total_loss = 0.0
    n          = len(loader)

    pbar = tqdm(loader, desc=f"Epoch {epoch:3d} [train]", leave=False,
                dynamic_ncols=True)

    for i, (imgs, lbls) in enumerate(pbar):
        imgs = imgs.to(device, non_blocking=True)
        lbls = lbls.to(device, non_blocking=True)

        optimizer.zero_grad()

        # 混合精度
        with autocast("cuda", enabled=cfg.AMP and device.type == "cuda"):
            logits = model(imgs)
            loss   = criterion(logits, lbls)

        if cfg.AMP and device.type == "cuda":
            scaler.scale(loss).backward()
            if cfg.GRAD_CLIP > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.GRAD_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / n


# ==================================================================
#  验证
# ==================================================================
@torch.no_grad()
def validate(model, loader, criterion, device, epoch):
    model.eval()
    metrics    = SegMetrics(cfg.NUM_CLASSES)
    total_loss = 0.0

    pbar = tqdm(loader, desc=f"Epoch {epoch:3d} [val]  ", leave=False,
                dynamic_ncols=True)

    for imgs, lbls in pbar:
        imgs = imgs.to(device, non_blocking=True)
        lbls = lbls.to(device, non_blocking=True)

        with autocast("cuda", enabled=cfg.AMP and device.type == "cuda"):
            logits = model(imgs)
            loss   = criterion(logits, lbls)

        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        metrics.update(preds, lbls)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader), metrics.compute()


# ==================================================================
#  主训练循环
# ==================================================================
def main(args):
    # ---- 覆盖 EXP_NAME ----
    if args.exp:
        cfg.EXP_NAME = args.exp

    set_seed(cfg.SEED)
    device = torch.device(
        cfg.DEVICE if torch.cuda.is_available() else "cpu"
    )

    # ---- 日志 ----
    logger = TrainLogger(cfg)
    logger.info(f"使用设备: {device}")
    if cfg.AMP and device.type == "cuda":
        logger.info("混合精度 (AMP) 已开启")

    # ---- 数据 ----
    train_loader = get_dataloader("train", augment=True)
    val_loader   = get_dataloader("val",   augment=False)
    logger.info(f"训练集: {len(train_loader.dataset)} 张  "
                f"验证集: {len(val_loader.dataset)} 张")

    # ---- 模型 ----
    model = build_model(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"模型: {cfg.MODEL_NAME}  参数量: {total_params:.2f} M")

    # ---- 优化器 / 调度器 / 损失 ----
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer)
    criterion = build_loss(cfg, device=device)
    scaler    = GradScaler("cuda", enabled=cfg.AMP and device.type == "cuda")

    # ---- 断点续训 ----
    start_epoch = 0
    best_val    = 0.0
    if args.resume and os.path.exists(args.resume):
        start_epoch, best_val = load_checkpoint(args.resume, model, optimizer)
        logger.info(f"断点续训: {args.resume}  "
                    f"已训练 {start_epoch} epoch  best={best_val:.4f}")

    # ---- 预训练加载（仅权重，不恢复 optimizer/epoch）----
    if args.pretrained and os.path.exists(args.pretrained):
        load_pretrained_weights(args.pretrained, model)
        logger.info(f"预训练权重已加载: {args.pretrained}  "
                    f"（optimizer 重新初始化，从第1轮开始）")

    # ---- 早停计数器 ----
    no_improve = 0
    monitor    = cfg.EARLY_STOP_METRIC   # "mIoU" | "mDice" | "PA"

    # ==================== 主循环 ====================
    for epoch in range(start_epoch + 1, cfg.EPOCHS + 1):
        t0 = time.time()

        # ---- 训练 ----
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler,
            device, logger, epoch
        )
        logger.log_epoch(epoch, "train",
                         {"loss": train_loss},
                         lr=optimizer.param_groups[-1]["lr"])

        # ---- 学习率调度 ----
        if scheduler is not None:
            scheduler.step()

        # ---- 验证 ----
        if epoch % cfg.VAL_INTERVAL == 0 or epoch == cfg.EPOCHS:
            val_loss, val_result = validate(model, val_loader, criterion, device, epoch)

            # 挑选核心指标输出
            log_metrics = {
                "loss":  val_loss,
                "mIoU":  val_result["mIoU"],
                "mDice": val_result["mDice"],
                "PA":    val_result["PA"],
            }
            # 追加逐类 IoU
            for c in range(cfg.NUM_CLASSES):
                log_metrics[f"IoU_cls{c}"] = val_result[f"IoU_cls{c}"]

            logger.log_epoch(epoch, "val", log_metrics)
            logger.info(
                f"  耗时: {time.time()-t0:.1f}s  "
                f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}"
            )

            cur_val = val_result[monitor]

            # ---- 保存最优 ----
            if cur_val > best_val:
                best_val   = cur_val
                no_improve = 0
                save_checkpoint(
                    {
                        "epoch":     epoch,
                        "model":     model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "best_val":  best_val,
                        "cfg_model": cfg.MODEL_NAME,
                    },
                    cfg.BEST_MODEL,
                )
                logger.log_best(epoch, monitor, best_val)
            else:
                no_improve += 1
                logger.info(
                    f"  {monitor} 未提升 ({cur_val:.4f} ≤ {best_val:.4f})，"
                    f"连续 {no_improve}/"
                    f"{'∞' if not cfg.EARLY_STOP_ENABLED else cfg.EARLY_STOP_PATIENCE} 次"
                )

            # ---- 早停 ----
            if (cfg.EARLY_STOP_ENABLED and
                    no_improve >= cfg.EARLY_STOP_PATIENCE):
                logger.log_early_stop(cfg.EARLY_STOP_PATIENCE, monitor)
                break

        # ---- 定期快照 ----
        if epoch % cfg.SAVE_INTERVAL == 0:
            snap = os.path.join(cfg.CKPT_DIR, f"epoch_{epoch:03d}.pth")
            save_checkpoint(
                {"epoch": epoch, "model": model.state_dict(), "best_val": best_val},
                snap,
            )
            logger.info(f"  快照已保存: {snap}")

        # ---- 保存最新（用于续训）----
        save_checkpoint(
            {
                "epoch":     epoch,
                "model":     model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_val":  best_val,
            },
            cfg.LAST_MODEL,
        )

    # ==================== 结束 ====================
    logger.info(f"\n训练完成！最优 {monitor} = {best_val:.4f}")
    logger.info(f"最优权重: {cfg.BEST_MODEL}")
    logger.close()


# ==================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="语义分割一键训练脚本")
    parser.add_argument("--resume",     type=str, default="",
                        help="断点续训权重路径（恢复 model+optimizer+epoch）")
    parser.add_argument("--pretrained", type=str, default="",
                        help="预训练权重路径（仅加载 model，从头训练）")
    parser.add_argument("--exp",        type=str, default="",
                        help="覆盖 cfg.EXP_NAME（用于新实验）")
    args = parser.parse_args()

    if args.resume and args.pretrained:
        parser.error("--resume 和 --pretrained 不能同时使用")
    main(args)

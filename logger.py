"""
logger.py  ——  结构化训练日志
同时写入:
  1. 控制台（带颜色）
  2. 文本文件 {LOG_DIR}/train.log
  3. CSV 文件 {LOG_DIR}/metrics.csv（每 epoch 一行，便于后续分析）
  4. PNG 趋势图 {LOG_DIR}/ 下每个指标一张图 + lr_curve.png

用法:
    from logger import TrainLogger
    logger = TrainLogger(cfg)
    logger.log_epoch(epoch, phase, metrics_dict)
    logger.close()   # 自动绘制趋势图
"""

import csv
import logging
import datetime
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ANSI 颜色码（仅在 TTY 下生效）
_RESET  = "\033[0m"
_BOLD   = "\033[1m"
_GREEN  = "\033[92m"
_YELLOW = "\033[93m"
_CYAN   = "\033[96m"
_RED    = "\033[91m"


def _colorize(text: str, color: str) -> str:
    return f"{color}{text}{_RESET}"


# ------------------------------------------------------------------ #
#  辅助：格式化值（长列表 / 长字典折行显示）
# ------------------------------------------------------------------ #
def _fmt(v) -> str:
    if isinstance(v, (list, tuple)) and len(v) > 6:
        head = ", ".join(str(x) for x in v[:4])
        return f"[{head}, ... 共{len(v)}项]"
    if isinstance(v, dict) and len(v) > 3:
        items = list(v.items())[:3]
        s = ", ".join(f"{k}:{vv}" for k, vv in items)
        return f"{{{s}, ... 共{len(v)}项}}"
    return str(v)


# ================================================================== #
#  TrainLogger
# ================================================================== #
class TrainLogger:

    def __init__(self, cfg):
        self.cfg     = cfg
        log_dir      = Path(cfg.LOG_DIR)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = log_dir

        # ---- 文本日志 ----
        self.logger = logging.getLogger("SegTrain")
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers.clear()

        # 控制台 handler（只显示 INFO 及以上）
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter("%(message)s"))
        self.logger.addHandler(ch)

        # 文件 handler（记录 DEBUG 及以上）
        log_file = log_dir / "train.log"
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(
            "[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        ))
        self.logger.addHandler(fh)

        # ---- CSV ----
        self.csv_path     = log_dir / "metrics.csv"
        self._csv_headers = None          # 延迟写入，等第一次 log_epoch 时确定列名
        self._csv_file    = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._csv_writer  = None

        # ---- 指标历史（用于训练结束后绘制趋势图）----
        self._epochs        = []   # 所有训练过的 epoch 编号
        self._train_history = []   # 每个 train epoch 的 metrics 字典
        self._val_history   = []   # 每个 val epoch 的 metrics 字典
        self._val_epochs    = []   # 执行过验证的 epoch 编号
        self._lr_history    = []   # (epoch, lr) 对

        # ---- 启动信息 ----
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.info(f"{'='*60}")
        self.info(f"  实验: {cfg.EXP_NAME}")
        self.info(f"  模型: {cfg.MODEL_NAME}   损失: {cfg.LOSS_NAME}")
        self.info(f"  优化器: {cfg.OPTIMIZER}  调度: {cfg.LR_SCHEDULER}")
        self.info(f"  开始时间: {now}")
        self.info(f"{'='*60}")

        # ---- 完整配置导出（仅写文件，不显控制台）----
        self._dump_config(cfg)

    # ------------------------------------------------------------------ #

    def info(self, msg: str):
        self.logger.info(msg)

    def debug(self, msg: str):
        self.logger.debug(msg)

    def warning(self, msg: str):
        self.logger.warning(_colorize(f"[WARN] {msg}", _YELLOW))

    # ------------------------------------------------------------------ #

    def log_epoch(self, epoch: int, phase: str, metrics: Dict[str, float],
                  lr: float = None):
        """
        记录一个 epoch 的指标到控制台 + 文本日志 + CSV + 历史缓存
        phase: "train" | "val" | "test"
        """
        # ---- 控制台 ----
        color  = _GREEN if phase == "val" else _CYAN
        prefix = _colorize(f"[{phase.upper():5s}] Epoch {epoch:03d}", color)
        parts  = [f"{k}={v:.4f}" for k, v in metrics.items()]
        if lr is not None:
            parts.insert(0, f"lr={lr:.2e}")
        self.info(f"{prefix}  " + "  ".join(parts))

        # ---- 历史缓存（用于训练结束后绘制趋势图）----
        if phase == "train":
            self._epochs.append(epoch)
            self._train_history.append(dict(metrics))
            if lr is not None:
                self._lr_history.append((epoch, lr))
        elif phase == "val":
            self._val_epochs.append(epoch)
            self._val_history.append(dict(metrics))

        # ---- CSV ----
        row = {"epoch": epoch, "phase": phase}
        if lr is not None:
            row["lr"] = lr
        row.update(metrics)

        if self._csv_writer is None:
            self._csv_headers = list(row.keys())
            self._csv_writer  = csv.DictWriter(
                self._csv_file, fieldnames=self._csv_headers, extrasaction="ignore"
            )
            self._csv_writer.writeheader()

        self._csv_writer.writerow(row)
        self._csv_file.flush()

    def log_best(self, epoch: int, metric_name: str, value: float):
        msg = f"★ 新最优 [{metric_name}={value:.4f}]  epoch={epoch}  权重已保存"
        self.info(_colorize(msg, _GREEN + _BOLD))

    def log_early_stop(self, patience: int, metric_name: str):
        msg = f"⚠ Early Stopping: {metric_name} 连续 {patience} 次无提升，训练终止"
        self.info(_colorize(msg, _RED))

    def close(self):
        """关闭日志，绘制趋势图。"""
        self._plot_metric_trends()
        self._plot_lr_curve()
        self._csv_file.close()
        self.info("日志已关闭")

    # ------------------------------------------------------------------ #
    #  PNG 趋势图（替代 TensorBoard）
    # ------------------------------------------------------------------ #
    def _plot_metric_trends(self):
        """每个指标保存一张 train+val 趋势图 PNG。"""
        if not self._epochs or not self._val_history:
            return

        # 提取所有 val 指标名称
        all_metrics = set()
        for h in self._val_history:
            all_metrics.update(h.keys())
        if not all_metrics:
            return

        metric_names = sorted(all_metrics)

        for name in metric_names:
            fig, ax = plt.subplots(figsize=(8, 4.5))

            # ---- train 曲线 ----
            train_vals = [h.get(name, None) for h in self._train_history]
            train_pts = [(e, v) for e, v in zip(self._epochs, train_vals)
                         if v is not None]
            if train_pts:
                ax.plot([p[0] for p in train_pts], [p[1] for p in train_pts],
                        "b-", label="Train", marker="o", markersize=4,
                        linewidth=1.5)

            # ---- val 曲线 ----
            val_vals = [h[name] for h in self._val_history if name in h]
            if val_vals:
                ax.plot(self._val_epochs, val_vals,
                        "r--", label="Val", marker="s", markersize=5,
                        linewidth=1.8)

            # ---- 标注最优 ----
            if val_vals and name in self.cfg.EARLY_STOP_METRIC:
                best_idx = max(range(len(val_vals)),
                               key=lambda j: val_vals[j])
                best_e, best_v = self._val_epochs[best_idx], val_vals[best_idx]
                ax.plot(best_e, best_v, "r*", markersize=14,
                        markeredgewidth=1.5, markeredgecolor="darkred",
                        zorder=5)
                ax.annotate(f"Best: {best_v:.4f}",
                            xy=(best_e, best_v),
                            xytext=(10, 10), textcoords="offset points",
                            fontsize=10, color="darkred", fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.3",
                                      fc="white", ec="darkred", alpha=0.8))

            ax.set_title(name, fontsize=14, fontweight="bold")
            ax.set_xlabel("Epoch", fontsize=11)
            ax.set_ylabel(name, fontsize=11)
            ax.legend(fontsize=11, loc="best")
            ax.grid(True, alpha=0.3, linestyle="--")

            fig.tight_layout()
            save_path = self.log_dir / f"{name}.png"
            fig.savefig(save_path, dpi=150, bbox_inches="tight",
                        facecolor="white", edgecolor="none")
            plt.close(fig)

        self.info(f"[PNG] {len(metric_names)} 张指标趋势图已保存至 {self.log_dir}/")

    def _plot_lr_curve(self):
        """绘制学习率变化曲线。"""
        if not self._lr_history:
            return

        epochs, lrs = zip(*self._lr_history)

        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(epochs, lrs, "g-", marker="o", markersize=3, linewidth=1.2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning Rate")
        ax.set_title("Learning Rate Schedule", fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
        plt.tight_layout()

        save_path = self.log_dir / "lr_curve.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        plt.close(fig)
        self.info(f"[PNG] 学习率曲线已保存: {save_path}")

    # ------------------------------------------------------------------ #
    #  完整配置导出（debug 级别，仅写入文件，不显示在控制台）
    # ------------------------------------------------------------------ #
    def _dump_config(self, cfg):
        sections = [
            ("数据路径", [
                "DATA_ROOT", "IMG_DIR", "LABEL_DIR", "INDEX_DIR",
                "TRAIN_TXT", "VAL_TXT", "TEST_TXT",
            ]),
            ("类别定义", [
                "NUM_CLASSES", "CLASSES", "PALETTE",
            ]),
            ("图像预处理", [
                "IMG_SIZE", "MEAN", "STD", "IN_CHANNELS",
            ]),
            ("模型", [
                "MODEL_NAME", "MODEL_PARAMS",
            ]),
            ("损失函数", [
                "LOSS_NAME", "CE_WEIGHT", "DICE_WEIGHT",
                "FOCAL_ALPHA", "FOCAL_GAMMA",
                "TVERSKY_ALPHA", "TVERSKY_BETA",
                "CLASS_WEIGHTS", "LABEL_SMOOTHING",
            ]),
            ("优化器", [
                "OPTIMIZER", "LR", "WEIGHT_DECAY", "MOMENTUM",
                "NESTEROV", "BACKBONE_LR_FACTOR",
            ]),
            ("学习率调度", [
                "LR_SCHEDULER", "COSINE_T_MAX", "COSINE_ETA_MIN",
                "STEP_SIZE", "STEP_GAMMA", "POLY_POWER", "WARMUP_EPOCHS",
            ]),
            ("训练控制", [
                "EPOCHS", "BATCH_SIZE", "NUM_WORKERS", "PIN_MEMORY",
                "GRAD_CLIP", "VAL_INTERVAL", "SAVE_INTERVAL",
            ]),
            ("早停", [
                "EARLY_STOP_ENABLED", "EARLY_STOP_PATIENCE", "EARLY_STOP_METRIC",
            ]),
            ("输出路径", [
                "EXP_NAME", "OUTPUT_DIR", "EXP_DIR", "CKPT_DIR",
                "LOG_DIR", "PRED_DIR",
            ]),
            ("其他", [
                "SEED", "DEVICE", "AMP",
            ]),
        ]

        buf = []
        buf.append("\n" + "=" * 60)
        buf.append("  完整配置参数")
        buf.append("=" * 60)

        for title, keys in sections:
            buf.append(f"\n  [{title}]")
            for k in keys:
                if not hasattr(cfg, k):
                    s = "<未定义>"
                else:
                    v = getattr(cfg, k)
                    s = _fmt(v)
                buf.append(f"    {k:24s} = {s}")

        buf.append("\n" + "=" * 60 + "\n")

        for line in buf:
            self.logger.debug(line)

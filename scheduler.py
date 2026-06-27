"""
scheduler.py  ——  学习率调度器统一构建入口
用法:
    from scheduler import build_scheduler
    scheduler = build_scheduler(cfg, optimizer)
    # 每 epoch 结束后调用:
    scheduler.step()

支持 (cfg.LR_SCHEDULER):
    "cosine"        : CosineAnnealingLR
    "step"          : StepLR
    "poly"          : PolynomialLR（自定义实现）
    "warmup_cosine" : 线性 warmup + CosineAnnealingLR（用 SequentialLR 组合）
    "none"          : 不使用调度器（返回 None）
"""

import torch.optim.lr_scheduler as lrs
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, StepLR, SequentialLR


def build_scheduler(cfg, optimizer):
    """
    返回调度器实例，或在 cfg.LR_SCHEDULER == "none" 时返回 None。
    train.py 中需先 if scheduler: scheduler.step()。
    """
    name = cfg.LR_SCHEDULER.lower()

    if name == "cosine":
        return CosineAnnealingLR(
            optimizer,
            T_max   = cfg.COSINE_T_MAX,
            eta_min = cfg.COSINE_ETA_MIN,
        )

    elif name == "step":
        return StepLR(
            optimizer,
            step_size = cfg.STEP_SIZE,
            gamma     = cfg.STEP_GAMMA,
        )

    elif name == "poly":
        return _PolyLR(
            optimizer,
            max_epochs = cfg.EPOCHS,
            power      = cfg.POLY_POWER,
            min_lr     = cfg.COSINE_ETA_MIN,
        )

    elif name == "warmup_cosine":
        # Phase 1: 线性 warmup
        warmup_epochs = cfg.WARMUP_EPOCHS
        warmup_scheduler = LambdaLR(
            optimizer,
            lr_lambda=lambda ep: (ep + 1) / warmup_epochs,
        )
        # Phase 2: Cosine 退火（从 warmup 结束开始计）
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max   = cfg.COSINE_T_MAX - warmup_epochs,
            eta_min = cfg.COSINE_ETA_MIN,
        )
        return SequentialLR(
            optimizer,
            schedulers  = [warmup_scheduler, cosine_scheduler],
            milestones  = [warmup_epochs],
        )

    elif name == "none":
        return None

    else:
        raise ValueError(
            f"未知调度器: '{name}'，可选: cosine | step | poly | warmup_cosine | none"
        )


# ------------------------------------------------------------------
#  多项式衰减调度器（PyTorch 原生 PolynomialLR 需 >= 1.13，手写兼容版）
# ------------------------------------------------------------------
class _PolyLR(LambdaLR):
    """
    lr = base_lr × (1 - epoch / max_epochs) ^ power，最低不低于 min_lr
    """
    def __init__(self, optimizer, max_epochs: int, power: float = 0.9,
                 min_lr: float = 1e-6, last_epoch: int = -1):
        self.max_epochs = max_epochs
        self.power      = power
        self.min_lr     = min_lr
        # 保存各 group 初始 lr
        self._base_lrs  = [pg["lr"] for pg in optimizer.param_groups]
        super().__init__(optimizer, self._poly_lambda, last_epoch)

    def _poly_lambda(self, epoch):
        factor = max(
            (1 - epoch / self.max_epochs) ** self.power,
            self.min_lr / max(self._base_lrs),
        )
        return factor

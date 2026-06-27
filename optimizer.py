"""
optimizer.py  ——  优化器统一构建入口
用法:
    from optimizer import build_optimizer
    optimizer = build_optimizer(cfg, model)

支持 (cfg.OPTIMIZER):
    "adam"    : Adam
    "adamw"   : AdamW（推荐，权重衰减正确实现）
    "sgd"     : SGD + Momentum + 可选 Nesterov
    "rmsprop" : RMSprop
"""

import torch.optim as optim


def build_optimizer(cfg, model) -> optim.Optimizer:
    """标准优化器构建，所有参数使用统一学习率"""
    lr           = cfg.LR
    weight_decay = cfg.WEIGHT_DECAY
    name         = cfg.OPTIMIZER.lower()
    params       = model.parameters()

    if name == "adam":
        return optim.Adam(params, lr=lr, weight_decay=weight_decay)

    elif name == "adamw":
        return optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    elif name == "sgd":
        return optim.SGD(
            params,
            lr           = lr,
            momentum     = cfg.MOMENTUM,
            weight_decay = weight_decay,
            nesterov     = cfg.NESTEROV,
        )

    elif name == "rmsprop":
        return optim.RMSprop(
            params,
            lr           = lr,
            momentum     = cfg.MOMENTUM,
            weight_decay = weight_decay,
        )

    else:
        raise ValueError(
            f"未知优化器: '{name}'，可选: adam | adamw | sgd | rmsprop"
        )

"""
loss.py  ——  常用语义分割损失函数 + 统一构建入口
用法:
    from loss import build_loss
    criterion = build_loss(cfg)
    loss = criterion(logits, labels)

支持的损失 (cfg.LOSS_NAME):
    "ce"         ：交叉熵（带可选类别权重 + img smoothing）
    "dice"       ：多类别 Soft Dice
    "combined"   ：CE × cfg.CE_WEIGHT + Dice × cfg.DICE_WEIGHT
    "focal_dice" ：Focal × cfg.CE_WEIGHT + Dice × cfg.DICE_WEIGHT
    "focal"      ：Focal Loss
    "tversky"    ：Tversky Loss（FP/FN 不对称惩罚）
    "lovasz"     ：Lovász-Softmax（基于 submodular 函数的 IoU 代理损失）
    "boundary"   ：Boundary Loss（CE + 边缘感知项）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ==================================================================
#  基础工具
# ==================================================================
def _class_weights(cfg, device) -> Optional[torch.Tensor]:
    if cfg.CLASS_WEIGHTS is None:
        return None
    return torch.tensor(cfg.CLASS_WEIGHTS, dtype=torch.float32, device=device)


# ==================================================================
#  1. Cross-Entropy Loss
# ==================================================================
class CELoss(nn.Module):
    """
    标准 CE，支持:
      - 类别权重 (CLASS_WEIGHTS)
      - img smoothing (LABEL_SMOOTHING)
      - ignore_index
    """
    def __init__(self, cfg, device="cpu", ignore_index: int = -100):
        super().__init__()
        weights = _class_weights(cfg, device)
        self.ce = nn.CrossEntropyLoss(
            weight        = weights,
            label_smoothing = cfg.LABEL_SMOOTHING,
            ignore_index  = ignore_index,
        )

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.ce(logits, labels)


# ==================================================================
#  2. Soft Dice Loss
# ==================================================================
class DiceLoss(nn.Module):
    """
    多类别 Soft Dice Loss
    logits : (B, C, H, W)
    labels : (B, H, W)  LongTensor
    """
    def __init__(self, smooth: float = 1.0, ignore_background: bool = False):
        super().__init__()
        self.smooth             = smooth
        self.ignore_background  = ignore_background

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs       = F.softmax(logits, dim=1)
        labels_oh   = F.one_hot(labels.long(), num_classes).permute(0, 3, 1, 2).float()

        start = 1 if self.ignore_background else 0
        inter = (probs[:, start:] * labels_oh[:, start:]).sum(dim=(2, 3))
        union = (probs[:, start:] + labels_oh[:, start:]).sum(dim=(2, 3))
        dice  = (2 * inter + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


# ==================================================================
#  3. Combined Loss (CE + Dice)
# ==================================================================
class CombinedLoss(nn.Module):
    def __init__(self, cfg, device="cpu"):
        super().__init__()
        self.ce_loss   = CELoss(cfg, device)
        self.dice_loss = DiceLoss()
        self.ce_w      = cfg.CE_WEIGHT
        self.dice_w    = cfg.DICE_WEIGHT

    def forward(self, logits, labels):
        return (self.ce_w   * self.ce_loss(logits, labels) +
                self.dice_w * self.dice_loss(logits, labels))


# ==================================================================
#  4. Focal + Dice Loss
# ==================================================================
class FocalDiceLoss(nn.Module):
    """Focal + Dice 联合损失，使用 cfg.CE_WEIGHT / DICE_WEIGHT 控制比例"""
    def __init__(self, cfg, device="cpu"):
        super().__init__()
        self.focal = FocalLoss(cfg, device)
        self.dice  = DiceLoss()
        self.focal_w = cfg.CE_WEIGHT
        self.dice_w  = cfg.DICE_WEIGHT

    def forward(self, logits, labels):
        return (self.focal_w * self.focal(logits, labels) +
                self.dice_w  * self.dice(logits, labels))


# ==================================================================
#  5. Focal Loss
# ==================================================================
class FocalLoss(nn.Module):
    """
    多类别 Focal Loss
    alpha: 类别平衡因子（标量或 List[float]，None=不加权）
    gamma: 聚焦参数
    """
    def __init__(self, cfg, device="cpu", ignore_index: int = -100):
        super().__init__()
        self.gamma  = cfg.FOCAL_GAMMA
        self.alpha  = cfg.FOCAL_ALPHA   # 标量；如需逐类可改为 list
        self.ignore = ignore_index
        weights     = _class_weights(cfg, device)
        # 用 CE 辅助计算 log-probabilities
        self.ce = nn.CrossEntropyLoss(
            weight=weights, reduction="none", ignore_index=ignore_index
        )

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, labels)            # (B, H, W)
        pt      = torch.exp(-ce_loss)               # 预测概率
        focal   = self.alpha * (1 - pt) ** self.gamma * ce_loss

        mask = (labels != self.ignore)
        return focal[mask].mean()


# ==================================================================
#  6. Tversky Loss
# ==================================================================
class TverskyLoss(nn.Module):
    """
    Tversky Loss：通过 alpha/beta 不对称惩罚 FP 和 FN
    适合严重不平衡（少数类漏检代价更高）时使用
    alpha: FP 权重 (cfg.TVERSKY_ALPHA)
    beta:  FN 权重 (cfg.TVERSKY_BETA)
    """
    def __init__(self, cfg, smooth: float = 1.0):
        super().__init__()
        self.alpha  = cfg.TVERSKY_ALPHA
        self.beta   = cfg.TVERSKY_BETA
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs       = F.softmax(logits, dim=1)
        labels_oh   = F.one_hot(labels.long(), num_classes).permute(0, 3, 1, 2).float()

        TP  = (probs * labels_oh).sum(dim=(2, 3))
        FP  = (probs * (1 - labels_oh)).sum(dim=(2, 3))
        FN  = ((1 - probs) * labels_oh).sum(dim=(2, 3))

        tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        return 1 - tversky.mean()


# ==================================================================
#  7. Lovász-Softmax Loss
# ==================================================================
class LovaszSoftmaxLoss(nn.Module):
    """
    Lovász-Softmax Loss，直接优化 IoU 代理
    Berman et al., 2018
    classes: "present" 表示仅计算 batch 中出现的类别
    """
    def __init__(self, classes: str = "present", per_image: bool = False):
        super().__init__()
        self.classes    = classes
        self.per_image  = per_image

    @staticmethod
    def _lovasz_grad(gt_sorted):
        p = gt_sorted.shape[0]
        gts = gt_sorted.sum()
        intersection = gts - gt_sorted.cumsum(0)
        union        = gts + (1 - gt_sorted).cumsum(0)
        jaccard      = 1 - intersection / union
        if p > 1:
            jaccard[1:] = jaccard[1:] - jaccard[:-1]
        return jaccard

    def _lovasz_softmax_flat(self, probs, labels, classes):
        """probs: (P, C), labels: (P,)"""
        C = probs.shape[1]
        losses = []
        classes_to_sum = list(range(C)) if classes == "all" else \
                         torch.unique(labels).tolist()
        for c in classes_to_sum:
            fg      = (labels == c).float()
            if fg.sum() == 0:
                continue
            errors  = (fg - probs[:, c]).abs()
            errors_sorted, perm = torch.sort(errors, descending=True)
            fg_sorted = fg[perm]
            losses.append((errors_sorted * self._lovasz_grad(fg_sorted)).sum())
        return torch.stack(losses).mean() if losses else probs.sum() * 0

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        B = probs.shape[0]
        if self.per_image:
            loss = torch.stack([
                self._lovasz_softmax_flat(
                    probs[b].permute(1, 2, 0).reshape(-1, probs.shape[1]),
                    labels[b].reshape(-1),
                    self.classes
                ) for b in range(B)
            ]).mean()
        else:
            loss = self._lovasz_softmax_flat(
                probs.permute(0, 2, 3, 1).reshape(-1, probs.shape[1]),
                labels.reshape(-1),
                self.classes,
            )
        return loss


# ==================================================================
#  8. Boundary Loss
# ==================================================================
class BoundaryLoss(nn.Module):
    """
    Boundary Loss：CE + 边缘感知 Dice
    使用 Sobel 算子提取预测边缘，与标签边缘对齐
    """
    def __init__(self, cfg, device="cpu", boundary_weight: float = 0.3):
        super().__init__()
        self.ce_loss        = CELoss(cfg, device)
        self.dice_loss      = DiceLoss()
        self.boundary_weight = boundary_weight

        # Sobel 核（固定，不参与梯度）
        sobel_x = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32)
        sobel_y = sobel_x.T
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    def _edge_map(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, H, W) float → edge (B, 1, H, W)"""
        gx = F.conv2d(x, self.sobel_x, padding=1)
        gy = F.conv2d(x, self.sobel_y, padding=1)
        return (gx ** 2 + gy ** 2).sqrt()

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        ce   = self.ce_loss(logits, labels)
        dice = self.dice_loss(logits, labels)

        # 边缘损失
        pred_cls  = logits.argmax(dim=1, keepdim=True).float()
        lbl_float = labels.unsqueeze(1).float()
        edge_pred = self._edge_map(pred_cls)
        edge_lbl  = self._edge_map(lbl_float)
        boundary  = F.mse_loss(
            torch.sigmoid(edge_pred),
            (edge_lbl > 0).float(),
        )

        return ce * (1 - self.boundary_weight) + boundary * self.boundary_weight + dice * 0.2


# ==================================================================
#  统一构建入口
# ==================================================================
_LOSS_REGISTRY = {
    "ce":          lambda cfg, device: CELoss(cfg, device),
    "dice":        lambda cfg, device: DiceLoss(),
    "combined":    lambda cfg, device: CombinedLoss(cfg, device),
    "focal_dice":  lambda cfg, device: FocalDiceLoss(cfg, device),
    "focal":       lambda cfg, device: FocalLoss(cfg, device),
    "tversky":     lambda cfg, device: TverskyLoss(cfg),
    "lovasz":      lambda cfg, device: LovaszSoftmaxLoss(),
    "boundary":    lambda cfg, device: BoundaryLoss(cfg, device),
}


def build_loss(cfg, device="cpu") -> nn.Module:
    """
    根据 cfg.LOSS_NAME 构建损失函数并移至 device
    """
    name = cfg.LOSS_NAME.lower()
    if name not in _LOSS_REGISTRY:
        raise ValueError(
            f"未知损失函数: '{name}'，可选: {list(_LOSS_REGISTRY.keys())}"
        )
    criterion = _LOSS_REGISTRY[name](cfg, device)
    return criterion.to(device)

"""
metrics.py  ——  语义分割评估指标（基于混淆矩阵）
"""

import torch
from typing import Dict


class SegMetrics:
    """
    累积混淆矩阵，compute() 一次输出全部指标:
      OA/PA / mAcc / mIoU / mDice / mF1 / MCC
      + per-class IoU, Dice, F1, Prec, Recall, Acc, MCC
    """

    def __init__(self, num_classes: int, ignore_index: int = -1):
        self.num_classes  = num_classes
        self.ignore_index = ignore_index
        self.conf_mat     = torch.zeros(num_classes, num_classes, dtype=torch.long)

    def reset(self):
        self.conf_mat.zero_()

    def update(self, preds: torch.Tensor, labels: torch.Tensor):
        preds  = preds.cpu().view(-1)
        labels = labels.cpu().view(-1)

        if self.ignore_index >= 0:
            mask   = labels != self.ignore_index
            preds  = preds[mask]; labels = labels[mask]

        valid  = ((labels >= 0) & (labels < self.num_classes) &
                  (preds  >= 0) & (preds  < self.num_classes))
        preds  = preds[valid]; labels = labels[valid]

        idx = labels * self.num_classes + preds
        cnt = torch.bincount(idx, minlength=self.num_classes ** 2)
        self.conf_mat += cnt.reshape(self.num_classes, self.num_classes)

    def compute(self) -> Dict[str, float]:
        cm      = self.conf_mat.float()
        eps     = 1e-8
        row_sum = cm.sum(dim=1)
        col_sum = cm.sum(dim=0)
        diag    = cm.diag()

        pa       = diag.sum() / (cm.sum() + eps)
        acc_per  = diag / (row_sum + eps)
        iou_per  = diag / (row_sum + col_sum - diag + eps)
        dice_per = 2 * diag / (row_sum + col_sum + eps)
        prec_per = diag / (col_sum + eps)

        # ---- MCC (Matthews Correlation Coefficient) ----
        total  = cm.sum()
        tn_per = total - row_sum - col_sum + diag    # TN = 总和 - 行和 - 列和 + TP
        tp, fp, fn = diag, col_sum - diag, row_sum - diag
        num_per = tp * tn_per - fp * fn
        den_per = torch.sqrt((tp + fp) * (tp + fn) * (tn_per + fp) * (tn_per + fn))
        mcc_per = num_per / (den_per + eps)

        result = {
            "OA":         pa.item(),
            "PA":         pa.item(),
            "mAcc":       acc_per.mean().item(),
            "mIoU":       iou_per.mean().item(),
            "mDice":      dice_per.mean().item(),
            "mF1":        dice_per.mean().item(),
            "mPrecision":  prec_per.mean().item(),
            "mRecall":    acc_per.mean().item(),
            "mMCC":       mcc_per.mean().item(),
        }
        for c in range(self.num_classes):
            result[f"IoU_cls{c}"]    = iou_per[c].item()
            result[f"Dice_cls{c}"]   = dice_per[c].item()
            result[f"F1_cls{c}"]     = dice_per[c].item()       # F1别名
            result[f"Prec_cls{c}"]   = prec_per[c].item()
            result[f"Recall_cls{c}"] = acc_per[c].item()       # 保留旧键名
            result[f"Rec_cls{c}"]    = acc_per[c].item()        # 新简写
            result[f"Acc_cls{c}"]    = acc_per[c].item()        # 每类准确率
            result[f"MCC_cls{c}"]    = mcc_per[c].item()
        return result

"""
UNet —— 经典全卷积语义分割模型
Ronneberger et al., 2015

用法: model = UNet(num_classes=2, base_features=64, bilinear=True)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv → BN → ReLU) × 2"""
    def __init__(self, in_ch, out_ch, mid_ch=None):
        super().__init__()
        if mid_ch is None:
            mid_ch = out_ch
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """下采样: MaxPool → DoubleConv"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """上采样: 双线性插值(或转置卷积) → DoubleConv，含跳跃连接"""
    def __init__(self, in_ch, out_ch, bilinear=True):
        super().__init__()
        if bilinear:
            self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_ch, out_ch, in_ch // 2)
        else:
            self.up   = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # 处理尺寸不匹配
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """1×1 卷积 → 类别 logits"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    经典 UNet

    Args:
        num_classes   : 输出类别数
        base_features : 第一层通道数（默认 64）
        bilinear      : True=双线性上采样, False=转置卷积
        in_channels   : 输入图像通道数
    """
    __model_name__ = "unet"

    def __init__(self, num_classes, base_features=64, bilinear=True, in_channels=3):
        super().__init__()
        self.n_channels   = in_channels
        self.n_classes    = num_classes
        self.bilinear     = bilinear
        self.base_features = base_features

        factor = 2 if bilinear else 1

        self.inc    = DoubleConv(in_channels, base_features)
        self.down1  = Down(base_features,      base_features * 2)
        self.down2  = Down(base_features * 2,  base_features * 4)
        self.down3  = Down(base_features * 4,  base_features * 8)
        self.down4  = Down(base_features * 8,  base_features * 16 // factor)
        self.up1    = Up(base_features * 16,   base_features * 8 // factor, bilinear)
        self.up2    = Up(base_features * 8,    base_features * 4 // factor, bilinear)
        self.up3    = Up(base_features * 4,    base_features * 2 // factor, bilinear)
        self.up4    = Up(base_features * 2,    base_features, bilinear)
        self.outc   = OutConv(base_features, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x  = self.up1(x5, x4)
        x  = self.up2(x, x3)
        x  = self.up3(x, x2)
        x  = self.up4(x, x1)
        return self.outc(x)

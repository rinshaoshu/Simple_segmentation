"""
ResNet34-UNet —— 单 ResNet34 编码器 + UNet 原生 DecoderBlock 解码器

结构：
  ResNet34 → [e0, e1, e2, e3, e4]
  ↓ pre_conv 降维到 decode_channels(64)
  ↓ DecoderBlock ×5（上采样 → concat → 双卷积）
  ↓ seg_head

用法: model = ResNet34UNet(num_classes=2, in_channels=14, pretrained=True)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dual_encoder import ConvBnRelu, DecoderBlock


class ResNet34UNet(nn.Module):
    """
    单 ResNet34 编码器 + UNet 原生解码器

    Args:
        num_classes     : 输出类别数
        in_channels     : 输入图像通道数
        bilinear        : True=双线性上采样, False=转置卷积
        decode_channels : 解码器统一通道数（默认 64）
        dropout         : seg_head dropout 概率
        pretrained      : 是否使用 ImageNet 预训练权重
    """
    __model_name__ = "resnet34_unet"

    def __init__(self, num_classes, in_channels=3, bilinear=True,
                 decode_channels=64, dropout=0.1, pretrained=True):
        super().__init__()

        dc = decode_channels

        # ---- 单 ResNet34 编码器 ----
        import timm
        self.backbone = timm.create_model(
            "resnet34", pretrained=pretrained, features_only=True,
            out_indices=(0, 1, 2, 3, 4),
            in_chans=in_channels,
        )
        # 各层输出通道: [64, 64, 128, 256, 512]
        enc_chs = self.backbone.feature_info.channels()

        # ---- pre_conv: 统一映射到 decode_channels ----
        self.pre_conv4 = ConvBnRelu(enc_chs[4], dc)  # 512 → 64
        self.pre_conv3 = ConvBnRelu(enc_chs[3], dc)  # 256 → 64
        self.pre_conv2 = ConvBnRelu(enc_chs[2], dc)  # 128 → 64
        self.pre_conv1 = ConvBnRelu(enc_chs[1], dc)  #  64 → 64
        self.pre_conv0 = ConvBnRelu(enc_chs[0], dc)  #  64 → 64

        self.centre_conv = ConvBnRelu(dc, dc)         #  64 → 64, 4×4

        # stem: 原图 → 全分辨率特征 (128×128)，用作 dec0 的 skip
        self.stem = ConvBnRelu(in_channels, dc)        # in_ch → 64

        # ---- UNet 原生解码器（DecoderBlock ×5） ----
        self.dec4 = DecoderBlock(dc, dc, dc, bilinear)  #  4→8,   skip e3
        self.dec3 = DecoderBlock(dc, dc, dc, bilinear)  #  8→16,  skip e2
        self.dec2 = DecoderBlock(dc, dc, dc, bilinear)  # 16→32,  skip e1
        self.dec1 = DecoderBlock(dc, dc, dc, bilinear)  # 32→64,  skip e0
        self.dec0 = DecoderBlock(dc, dc, dc, bilinear)  # 64→128, skip stem

        # ---- 分割头 ----
        self.seg_head = nn.Sequential(
            ConvBnRelu(dc, dc),
            nn.Dropout2d(dropout),
            nn.Conv2d(dc, num_classes, kernel_size=1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        orig = x                            # 原始输入 (128×128)
        # 编码
        features = self.backbone(x)
        e0, e1, e2, e3, e4 = features

        # 统一通道
        e4 = self.pre_conv4(e4)   # 512 → 64
        e3 = self.pre_conv3(e3)   # 256 → 64
        e2 = self.pre_conv2(e2)   # 128 → 64
        e1 = self.pre_conv1(e1)   #  64 → 64
        e0 = self.pre_conv0(e0)   #  64 → 64

        # UNet 原生解码（DecoderBlock 链）
        x = self.centre_conv(e4)              # dc,  4×4
        x = self.dec4(x, e3)                  # dc,  8×8
        x = self.dec3(x, e2)                  # dc, 16×16
        x = self.dec2(x, e1)                  # dc, 32×32
        x = self.dec1(x, e0)                  # dc, 64×64
        x = self.dec0(x, self.stem(orig))     # dc, 128×128

        return self.seg_head(x)

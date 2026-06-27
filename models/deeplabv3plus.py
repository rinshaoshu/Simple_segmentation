"""
DeepLabV3+ —— 基于 timm backbone 的 DeepLabV3+ 实现

Encoder: timm backbone (如 resnet50, resnet101) 输出 multi-scale 特征
ASPP:     Atrous Spatial Pyramid Pooling
Decoder:  浅层特征融合 + 上采样

用法: model = DeepLabV3Plus(num_classes=2, backbone="resnet50", output_stride=16, pretrained=True)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ #
#  ASPP 模块
# ------------------------------------------------------------------ #
class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling"""
    def __init__(self, in_ch, out_ch, rates=(6, 12, 18)):
        super().__init__()
        # 1×1 卷积分支
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        # 空洞卷积分支
        self.atrous = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=r, dilation=r, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ) for r in rates
        ])
        # 全局平均池化分支
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        # 融合
        self.project = nn.Sequential(
            nn.Conv2d(out_ch * (2 + len(rates)), out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        h, w = x.size(2), x.size(3)
        feats = [self.conv1x1(x)]
        feats += [atrous(x) for atrous in self.atrous]
        pool = self.global_pool(x)
        pool = F.interpolate(pool, size=(h, w), mode="bilinear", align_corners=True)
        feats.append(pool)
        return self.project(torch.cat(feats, dim=1))


# ------------------------------------------------------------------ #
#  解码器
# ------------------------------------------------------------------ #
class DeepLabV3PlusDecoder(nn.Module):
    """浅层特征融合 + 上采样"""
    def __init__(self, low_level_ch, aspp_ch, decoder_ch=256):
        super().__init__()
        self.low_level_proj = nn.Sequential(
            nn.Conv2d(low_level_ch, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(aspp_ch + 48, decoder_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_ch, decoder_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_ch),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

    def forward(self, x, low_level):
        low_level = self.low_level_proj(low_level)
        x = F.interpolate(x, size=low_level.size()[2:], mode="bilinear", align_corners=True)
        x = torch.cat([x, low_level], dim=1)
        return self.fuse(x)


# ------------------------------------------------------------------ #
#  DeepLabV3+
# ------------------------------------------------------------------ #
class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ 语义分割

    Args:
        num_classes   : 输出类别数
        backbone      : timm backbone 名称 (resnet50 / resnet101)
        output_stride : 输出步幅 8 或 16
        pretrained    : 是否使用 ImageNet 预训练权重
        aspp_ch       : ASPP 输出通道数
        decoder_ch    : 解码器输出通道数
        in_channels   : 输入图像通道数
    """
    __model_name__ = "deeplabv3plus"

    def __init__(self, num_classes, backbone="resnet50", output_stride=16,
                 pretrained=True, aspp_ch=256, decoder_ch=256, in_channels=3):
        super().__init__()
        self.output_stride = output_stride
        self.num_classes   = num_classes

        import timm

        # 根据 output_stride 选择输出层索引
        # os=16: out_indices(0,1,2,3) → stride 4/8/16/16
        # os=8:  out_indices(0,1,2,3) → 需要 dilation 调整
        if output_stride == 8:
            out_indices = (0, 1, 2, 3)
            # 对 stage4 应用 dilation=2
            self.backbone = timm.create_model(
                backbone, pretrained=pretrained, features_only=True,
                out_indices=out_indices, in_chans=in_channels,
                output_stride=output_stride,
            )
        elif output_stride == 16:
            out_indices = (0, 1, 2, 3)
            self.backbone = timm.create_model(
                backbone, pretrained=pretrained, features_only=True,
                out_indices=out_indices, in_chans=in_channels,
            )
        else:
            raise ValueError(f"output_stride 须为 8 或 16，当前为 {output_stride}")

        # 获取各层输出通道
        enc_channels = self.backbone.feature_info.channels()
        # enc_channels: [c0, c1, c2, c3]  (低到高)
        low_level_ch = enc_channels[0]   # 浅层特征通道
        high_level_ch = enc_channels[-1]  # 深层特征通道

        self.aspp = ASPP(high_level_ch, aspp_ch)
        self.decoder = DeepLabV3PlusDecoder(low_level_ch, aspp_ch, decoder_ch)
        self.seg_head = nn.Conv2d(decoder_ch, num_classes, kernel_size=1)

        self._init_head_weights()

    def _init_head_weights(self):
        for m in [self.aspp, self.decoder]:
            for sub in m.modules():
                if isinstance(sub, nn.Conv2d):
                    nn.init.kaiming_normal_(sub.weight, mode="fan_out", nonlinearity="relu")
                    if sub.bias is not None:
                        nn.init.constant_(sub.bias, 0)
                elif isinstance(sub, nn.BatchNorm2d):
                    nn.init.constant_(sub.weight, 1)
                    nn.init.constant_(sub.bias, 0)

    def forward(self, x):
        input_h, input_w = x.size(2), x.size(3)
        features = self.backbone(x)

        low_level = features[0]    # 浅层特征 (stride=4)
        high_level = features[-1]  # 深层特征 (stride=16 或 8)

        x = self.aspp(high_level)
        x = self.decoder(x, low_level)
        x = self.seg_head(x)
        x = F.interpolate(x, size=(input_h, input_w), mode="bilinear", align_corners=True)
        return x

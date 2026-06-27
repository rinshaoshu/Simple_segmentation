"""
ResNet34-UNet —— ResNet34 编码器 + UNet 风格解码器
ResNet34 编码器通过 timm 加载（支持预训练），解码器手写。

用法: model = ResNet34UNet(num_classes=2, pretrained=True, bilinear=True)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBnRelu(nn.Module):
    """Conv → BN → ReLU"""
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class DecoderBlock(nn.Module):
    """解码器块: 上采样 → 拼接 → 两层卷积"""
    def __init__(self, in_ch, skip_ch, out_ch, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch, kernel_size=2, stride=2)

        self.conv1 = ConvBnRelu(in_ch + skip_ch, out_ch)
        self.conv2 = ConvBnRelu(out_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # 处理尺寸不匹配
        if x.size()[2:] != skip.size()[2:]:
            x = F.interpolate(x, size=skip.size()[2:], mode="bilinear", align_corners=True)
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class ResNet34UNet(nn.Module):
    """
    ResNet34 编码器 + UNet 解码器

    Args:
        num_classes : 输出类别数
        pretrained  : 是否使用 ImageNet 预训练权重
        decoder_ch  : 解码器每层通道数 [256, 128, 64, 32]
        bilinear    : True=双线性上采样, False=转置卷积
        in_channels : 输入图像通道数
    """
    __model_name__ = "resnet34_unet"

    # ResNet34 各阶段输出通道数
    ENC_CHANNELS = [3, 64, 64, 128, 256, 512]  # x0到x5

    def __init__(self, num_classes, pretrained=True,
                 decoder_ch=None, bilinear=True, in_channels=3):
        super().__init__()
        if decoder_ch is None:
            decoder_ch = [256, 128, 64, 32]

        import timm
        # 用 timm 加载 resnet34 作为 encoder（仅保留特征层）
        self.backbone = timm.create_model(
            "resnet34", pretrained=pretrained, features_only=True,
            out_indices=(0, 1, 2, 3, 4),
            in_chans=in_channels,
        )

        # 编码器各级输出通道: [64, 64, 128, 256, 512]
        enc_channels = self.backbone.feature_info.channels()

        center_ch = enc_channels[-1]  # 512
        self.center = ConvBnRelu(center_ch, center_ch)

        # 解码器（从深到浅）
        self.dec4 = DecoderBlock(center_ch,      enc_channels[3], decoder_ch[0], bilinear)  # 512→256
        self.dec3 = DecoderBlock(decoder_ch[0],   enc_channels[2], decoder_ch[1], bilinear)  # 256→128
        self.dec2 = DecoderBlock(decoder_ch[1],   enc_channels[1], decoder_ch[2], bilinear)  # 128→64
        self.dec1 = DecoderBlock(decoder_ch[2],   enc_channels[0], decoder_ch[3], bilinear)  # 64→32

        self.seg_head = nn.Conv2d(decoder_ch[3], num_classes, kernel_size=1)

        self._init_decoder_weights()

    def _init_decoder_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and m is not self.seg_head:
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 编码器: [x0, x1, x2, x3, x4]
        # 通道:  [64, 64, 128, 256, 512]
        features = self.backbone(x)
        x0, x1, x2, x3, x4 = features

        # 中心
        x = self.center(x4)

        # 解码器
        x = self.dec4(x, x3)
        x = self.dec3(x, x2)
        x = self.dec2(x, x1)
        x = self.dec1(x, x0)

        return self.seg_head(x)

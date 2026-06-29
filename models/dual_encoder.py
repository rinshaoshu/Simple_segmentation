"""
DualResNet34-UNet —— 双编码器 + 融合 + UNet 原生解码器

两个 ResNet34 分别接收不同通道子集 (en1 / en2)，
逐层通过 LargeSelectiveKernel + 门控乘法 + 通道注意力融合，
最后经 UNet 风格 DecoderBlock 链输出分割结果。

用法:
    model = DualResNet34UNet(
        num_classes=2, in_channels=14,
        en1=[0,1], en2=[2,4],
        bilinear=True
    )
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBnRelu(nn.Module):
    """Conv → BN → ReLU（兼容 kernel_size=1）"""
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.conv(x)


class DecoderBlock(nn.Module):
    """UNet 原生上采样模块：上采样 → concat(skip) → 双卷积"""
    def __init__(self, in_ch, skip_ch, out_ch, bilinear=True):
        super().__init__()
        self.up = (nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
                   if bilinear else
                   nn.ConvTranspose2d(in_ch, in_ch, 2, stride=2))
        self.conv1 = ConvBnRelu(in_ch + skip_ch, out_ch)
        self.conv2 = ConvBnRelu(out_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.size()[2:] != skip.size()[2:]:
            x = F.interpolate(x, size=skip.size()[2:], mode='bilinear', align_corners=True)
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


# ========================= 融合模块 =========================
class ChannelAttention(nn.Module):
    """通道注意力：avg+max pool → shared MLP → sigmoid"""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attn = self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x))
        return x * self.sigmoid(attn)


class LargeSelectiveKernel(nn.Module):
    """多分支膨胀卷积 + 注意力动态选择感受野"""
    def __init__(self, channels, kernel_sizes=(3, 5, 7), dilations=(1, 2, 3)):
        super().__init__()
        self.num_branches = len(kernel_sizes)
        self.branches = nn.ModuleList()
        for k, d in zip(kernel_sizes, dilations):
            padding = d * (k // 2)
            self.branches.append(
                nn.Conv2d(channels, channels, k, padding=padding,
                          dilation=d, groups=channels, bias=False)
            )
        self.fusion = nn.Conv2d(channels * self.num_branches, channels, 1, bias=False)
        self.attn_conv1 = nn.Conv2d(channels * 2, channels // 4, 1)
        self.attn_conv2 = nn.Conv2d(channels // 4, channels * self.num_branches, 1)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        branches_out = [conv(x) for conv in self.branches]
        concat = torch.cat(branches_out, dim=1)
        fused = self.relu(self.bn(self.fusion(concat)))

        # 注意力权重
        avg = fused.mean(dim=[2, 3], keepdim=True)
        max_ = fused.amax(dim=(2, 3), keepdim=True)
        pooled = torch.cat([avg, max_], dim=1)
        attn = torch.sigmoid(self.attn_conv2(self.relu(self.attn_conv1(pooled))))
        attn_splits = torch.chunk(attn, self.num_branches, dim=1)

        # 加权融合
        out = sum(b * a for b, a in zip(branches_out, attn_splits))
        return out


class FusionModule(nn.Module):
    """双模态融合：LSK各自处理 → 门控乘法 → 通道注意力"""
    def __init__(self, channels):
        super().__init__()
        self.lsk1 = LargeSelectiveKernel(channels)
        self.lsk2 = LargeSelectiveKernel(channels)
        self.conv1 = nn.Conv2d(channels, channels, 1)
        self.conv2 = nn.Conv2d(channels, channels, 1)
        self.ca = ChannelAttention(channels)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()

    def forward(self, f1, f2):
        o1 = self.conv1(self.lsk1(f1))
        o2 = self.conv2(self.lsk2(f2))
        fused = o1 * o2                     # 门控乘法：两边同时激活才保留
        fused = self.relu(self.bn(fused))
        return self.ca(fused)





# ========================= 主模型 =========================
class DualResNet34UNet(nn.Module):
    """
    双 ResNet34 编码器 + 逐层融合 + Decoder

    Args:
        num_classes     : 类别数
        in_channels     : 输入总通道数
        en1, en2        : [start, end] 闭区间，各 encoder 使用的通道范围
        bilinear        : 上采样方式 (True=插值, False=转置卷积)
        decode_channels : 解码器统一通道数
        dropout         : seg_head 中的 Dropout 概率
    """
    __model_name__ = "dual_resnet34_unet"

    def __init__(self, num_classes, in_channels=14,
                 en1=(0, 1), en2=(2, 4),
                 bilinear=True, decode_channels=None,
                 dropout=0.1):
        super().__init__()
        if decode_channels is None:
            decode_channels = 64

        ch1 = en1[1] - en1[0] + 1
        ch2 = en2[1] - en2[0] + 1
        self.en1_range = (en1[0], en1[1] + 1)
        self.en2_range = (en2[0], en2[1] + 1)

        import timm

        self.encoder1 = timm.create_model(
            "resnet34", pretrained=False, features_only=True,
            out_indices=(0, 1, 2, 3, 4), in_chans=ch1,
        )
        self.encoder2 = timm.create_model(
            "resnet34", pretrained=False, features_only=True,
            out_indices=(0, 1, 2, 3, 4), in_chans=ch2,
        )

        enc_chs = self.encoder1.feature_info.channels()   # [64, 64, 128, 256, 512]
        dc = decode_channels

        # 4层融合 (x0~x3 做 skip)
        self.fuse0 = FusionModule(enc_chs[0])  # 64
        self.fuse1 = FusionModule(enc_chs[1])  # 64
        self.fuse2 = FusionModule(enc_chs[2])  # 128
        self.fuse3 = FusionModule(enc_chs[3])  # 256

        # Centre 融合 (x4 concat → 512)
        self.centre_conv = ConvBnRelu(enc_chs[4] * 2, enc_chs[4])

        # ---- Decoder（UNet 原生 DecoderBlock ×5） ----
        self.pre_conv   = ConvBnRelu(enc_chs[4], dc, kernel_size=1)  # 512→dc, 4×4
        self.pre_conv_f3 = ConvBnRelu(enc_chs[3], dc)                # 256→dc, 8×8
        self.pre_conv_f2 = ConvBnRelu(enc_chs[2], dc)                # 128→dc, 16×16
        self.pre_conv_f1 = ConvBnRelu(enc_chs[1], dc)                #  64→dc, 32×32
        self.pre_conv_f0 = ConvBnRelu(enc_chs[0], dc)                #  64→dc, 64×64

        self.stem = ConvBnRelu(in_channels, dc)                       # in_ch→dc, 128×128

        self.dec4 = DecoderBlock(dc, dc, dc, bilinear)   #  4→8,   skip f3
        self.dec3 = DecoderBlock(dc, dc, dc, bilinear)   #  8→16,  skip f2
        self.dec2 = DecoderBlock(dc, dc, dc, bilinear)   # 16→32,  skip f1
        self.dec1 = DecoderBlock(dc, dc, dc, bilinear)   # 32→64,  skip f0
        self.dec0 = DecoderBlock(dc, dc, dc, bilinear)   # 64→128, skip stem

        self.seg_head = nn.Sequential(
            ConvBnRelu(dc, dc),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(dc, num_classes, kernel_size=1),
        )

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
        x_orig = x
        x1 = x[:, self.en1_range[0]:self.en1_range[1]]
        x2 = x[:, self.en2_range[0]:self.en2_range[1]]

        feats1 = self.encoder1(x1)   # [e0,e1,e2,e3,e4]
        feats2 = self.encoder2(x2)

        # 逐层融合
        f0 = self.fuse0(feats1[0], feats2[0])
        f1 = self.fuse1(feats1[1], feats2[1])
        f2 = self.fuse2(feats1[2], feats2[2])
        f3 = self.fuse3(feats1[3], feats2[3])

        # Centre 融合
        centre = self.centre_conv(torch.cat([feats1[4], feats2[4]], dim=1))

        # Decoder（UNet 原生 DecoderBlock 链）
        x = self.pre_conv(centre)                   # 512→dc, 4×4
        x = self.dec4(x, self.pre_conv_f3(f3))      #  4→8,   skip f3(256→dc)
        x = self.dec3(x, self.pre_conv_f2(f2))      #  8→16,  skip f2(128→dc)
        x = self.dec2(x, self.pre_conv_f1(f1))      # 16→32,  skip f1(64→dc)
        x = self.dec1(x, self.pre_conv_f0(f0))      # 32→64,  skip f0(64→dc)
        x = self.dec0(x, self.stem(x_orig))         # 64→128, skip stem(128×128)

        return self.seg_head(x)

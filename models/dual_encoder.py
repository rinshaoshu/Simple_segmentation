"""
DualResNet34-UNet —— 双编码器 + 融合 + 解码器

两个 ResNet34 分别接收不同通道子集 (en1 / en2)，
逐层通过 LargeSelectiveKernel + 门控乘法 + 通道注意力融合，
最后经 UNet 风格解码器输出分割结果。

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


# ========================= 融合模块 =========================
class ChannelAttention(nn.Module):
    """通道注意力：avg+max pool → shared MLP → sigmoid"""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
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
        self.relu = nn.ReLU(inplace=True)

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
        self.relu = nn.ReLU(inplace=True)

    def forward(self, f1, f2):
        o1 = self.conv1(self.lsk1(f1))
        o2 = self.conv2(self.lsk2(f2))
        fused = o1 * o2                     # 门控乘法：两边同时激活才保留
        fused = self.relu(self.bn(fused))
        return self.ca(fused)


# ========================= Decoder =========================
class DecoderBlock(nn.Module):
    """上采样 → concat skip → 两层卷积"""
    def __init__(self, in_ch, skip_ch, out_ch, bilinear=True):
        super().__init__()
        self.up = (nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
                   if bilinear else
                   nn.ConvTranspose2d(in_ch, in_ch, 2, stride=2))
        self.conv1 = ConvBnRelu(in_ch + skip_ch, out_ch)
        self.conv2 = ConvBnRelu(out_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.size()[2:] != skip.size()[2:]:
            x = F.interpolate(x, size=skip.size()[2:], mode="bilinear", align_corners=True)
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        return self.conv2(x)


# ========================= 主模型 =========================
class DualResNet34UNet(nn.Module):
    """
    双 ResNet34 编码器 + 逐层融合 + UNet 解码器

    Args:
        num_classes : 类别数
        in_channels : 输入总通道数
        en1, en2    : [start, end] 闭区间，各 encoder 使用的通道范围
        bilinear    : 上采样方式 (True=插值, False=转置卷积)
        decoder_ch  : 解码器通道 [D3, D2, D1, D0]
    """
    __model_name__ = "dual_resnet34_unet"

    def __init__(self, num_classes, in_channels=14,
                 en1=(0, 1), en2=(2, 4),
                 bilinear=True, decoder_ch=None):
        super().__init__()
        if decoder_ch is None:
            decoder_ch = [256, 128, 64, 32]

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

        # 4层融合 (x0~x3 做 skip)
        self.fuse0 = FusionModule(enc_chs[0])  # 64
        self.fuse1 = FusionModule(enc_chs[1])  # 64
        self.fuse2 = FusionModule(enc_chs[2])  # 128
        self.fuse3 = FusionModule(enc_chs[3])  # 256

        # Centre 融合 (x4 concat → 512)
        self.centre_conv = ConvBnRelu(enc_chs[4] * 2, enc_chs[4])

        # Decoder
        self.dec3 = DecoderBlock(enc_chs[4],  enc_chs[3], decoder_ch[0], bilinear)
        self.dec2 = DecoderBlock(decoder_ch[0], enc_chs[2], decoder_ch[1], bilinear)
        self.dec1 = DecoderBlock(decoder_ch[1], enc_chs[1], decoder_ch[2], bilinear)
        self.dec0 = DecoderBlock(decoder_ch[2], enc_chs[0], decoder_ch[3], bilinear)

        self.seg_head = nn.Conv2d(decoder_ch[3], num_classes, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and m is not self.seg_head:
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        H, W = x.shape[2], x.shape[3]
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

        # Decoder
        x = self.dec3(centre, f3)
        x = self.dec2(x, f2)
        x = self.dec1(x, f1)
        x = self.dec0(x, f0)
        x = self.seg_head(x)
        return F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)

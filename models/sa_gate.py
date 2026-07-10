"""
SA_Gate —— DualResNet 骨干 + SAGate 跨模态融合 + ASPP 解码器

基于 DeepLabV3+ 双路设计：两路 ResNet 编码器通过 Spatial Attention Gate
逐 stage 融合，ASPP 解码各 stage 融合特征输出语义分割结果。

用法:
    cfg.MODEL_NAME = "sa_gate"
    cfg.IN_CHANNELS = 15
    cfg.MODEL_PARAMS["sa_gate"] = {
        "backbone":       "resnet101",
        "in_chans_path1": 3,
        "in_chans_path2": 12,
        "deep_stem":      True,
        "stem_width":     64,
        "output_stride":  16,
        "pretrained":     None,
    }
    model = build_model(cfg)
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from functools import partial


# ============================================================
#  SAGate —— 空间注意力门控融合
# ============================================================

class SAGate(nn.Module):
    """Spatial Attention Gate: 两路特征通过空间注意力融合

    输入:
        x = [x1, x2]  两路特征 (B,C,H,W)
    输出:
        [x1_out, x2_out]: 注意力增强后的两路特征
        merge:            融合后的单路特征 (x1_out + x2_out)
    """

    def __init__(self, in_planes, bn_momentum=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes * 2, in_planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_planes, momentum=bn_momentum)
        self.conv2 = nn.Conv2d(in_planes, 1, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x1, x2 = x
        fused = torch.cat([x1, x2], dim=1)
        att = self.conv1(fused)
        att = self.bn1(att)
        att = self.relu(att)
        att = self.conv2(att)
        att = self.sigmoid(att)

        x1_out = x1 * att + x1
        x2_out = x2 * att + x2
        merge = x1_out + x2_out

        return [x1_out, x2_out], merge


# ============================================================
#  DualResNet 基本块
# ============================================================

def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class DualBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, norm_layer=None,
                 bn_eps=1e-5, bn_momentum=0.1, downsample=None, inplace=True):
        super().__init__()

        # 路径 1
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes, eps=bn_eps, momentum=bn_momentum)
        self.relu = nn.ReLU(inplace=inplace)
        self.relu_inplace = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes, eps=bn_eps, momentum=bn_momentum)

        # 路径 2
        self.hha_conv1 = conv3x3(inplanes, planes, stride)
        self.hha_bn1 = norm_layer(planes, eps=bn_eps, momentum=bn_momentum)
        self.hha_relu = nn.ReLU(inplace=inplace)
        self.hha_relu_inplace = nn.ReLU(inplace=True)
        self.hha_conv2 = conv3x3(planes, planes)
        self.hha_bn2 = norm_layer(planes, eps=bn_eps, momentum=bn_momentum)

        self.downsample = downsample
        self.hha_downsample = downsample
        self.stride = stride

    def forward(self, x):
        x1, x2 = x

        residual1 = x1
        out1 = self.conv1(x1)
        out1 = self.bn1(out1)
        out1 = self.relu(out1)
        out1 = self.conv2(out1)
        out1 = self.bn2(out1)
        if self.downsample is not None:
            residual1 = self.downsample(x1)

        residual2 = x2
        out2 = self.hha_conv1(x2)
        out2 = self.hha_bn1(out2)
        out2 = self.hha_relu(out2)
        out2 = self.hha_conv2(out2)
        out2 = self.hha_bn2(out2)
        if self.hha_downsample is not None:
            residual2 = self.hha_downsample(x2)

        out1 += residual1
        out2 += residual2
        out1 = self.relu_inplace(out1)
        out2 = self.relu_inplace(out2)

        return [out1, out2]


class DualBottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1,
                 norm_layer=None, bn_eps=1e-5, bn_momentum=0.1,
                 downsample=None, inplace=True):
        super().__init__()

        # 路径 1
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = norm_layer(planes, eps=bn_eps, momentum=bn_momentum)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = norm_layer(planes, eps=bn_eps, momentum=bn_momentum)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = norm_layer(planes * self.expansion, eps=bn_eps, momentum=bn_momentum)
        self.relu = nn.ReLU(inplace=inplace)
        self.relu_inplace = nn.ReLU(inplace=True)
        self.downsample = downsample

        # 路径 2
        self.hha_conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.hha_bn1 = norm_layer(planes, eps=bn_eps, momentum=bn_momentum)
        self.hha_conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                                   padding=1, bias=False)
        self.hha_bn2 = norm_layer(planes, eps=bn_eps, momentum=bn_momentum)
        self.hha_conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.hha_bn3 = norm_layer(planes * self.expansion, eps=bn_eps, momentum=bn_momentum)
        self.hha_relu = nn.ReLU(inplace=inplace)
        self.hha_relu_inplace = nn.ReLU(inplace=True)
        self.hha_downsample = downsample

        self.stride = stride

    def forward(self, x):
        x1, x2 = x

        residual1 = x1
        out1 = self.conv1(x1)
        out1 = self.bn1(out1)
        out1 = self.relu(out1)
        out1 = self.conv2(out1)
        out1 = self.bn2(out1)
        out1 = self.relu(out1)
        out1 = self.conv3(out1)
        out1 = self.bn3(out1)
        if self.downsample is not None:
            residual1 = self.downsample(x1)

        residual2 = x2
        out2 = self.hha_conv1(x2)
        out2 = self.hha_bn1(out2)
        out2 = self.hha_relu(out2)
        out2 = self.hha_conv2(out2)
        out2 = self.hha_bn2(out2)
        out2 = self.hha_relu(out2)
        out2 = self.hha_conv3(out2)
        out2 = self.hha_bn3(out2)
        if self.hha_downsample is not None:
            residual2 = self.hha_downsample(x2)

        out1 += residual1
        out2 += residual2
        out1 = self.relu_inplace(out1)
        out2 = self.relu_inplace(out2)

        return [out1, out2]


# ============================================================
#  DualResNet 主类
# ============================================================

class DualResNet(nn.Module):

    def __init__(self, block, layers, norm_layer=nn.BatchNorm2d, bn_eps=1e-5,
                 bn_momentum=0.1, deep_stem=False, stem_width=32, inplace=True,
                 in_chans_path1=3, in_chans_path2=3):
        self.inplanes = stem_width * 2 if deep_stem else 64
        super().__init__()

        if deep_stem:
            self.conv1 = nn.Sequential(
                nn.Conv2d(in_chans_path1, stem_width, kernel_size=3, stride=2, padding=1, bias=False),
                norm_layer(stem_width, eps=bn_eps, momentum=bn_momentum),
                nn.ReLU(inplace=inplace),
                nn.Conv2d(stem_width, stem_width, kernel_size=3, stride=1, padding=1, bias=False),
                norm_layer(stem_width, eps=bn_eps, momentum=bn_momentum),
                nn.ReLU(inplace=inplace),
                nn.Conv2d(stem_width, stem_width * 2, kernel_size=3, stride=1, padding=1, bias=False),
            )
            self.hha_conv1 = nn.Sequential(
                nn.Conv2d(in_chans_path2, stem_width, kernel_size=3, stride=2, padding=1, bias=False),
                norm_layer(stem_width, eps=bn_eps, momentum=bn_momentum),
                nn.ReLU(inplace=inplace),
                nn.Conv2d(stem_width, stem_width, kernel_size=3, stride=1, padding=1, bias=False),
                norm_layer(stem_width, eps=bn_eps, momentum=bn_momentum),
                nn.ReLU(inplace=inplace),
                nn.Conv2d(stem_width, stem_width * 2, kernel_size=3, stride=1, padding=1, bias=False),
            )
        else:
            self.conv1 = nn.Conv2d(in_chans_path1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.hha_conv1 = nn.Conv2d(in_chans_path2, 64, kernel_size=7, stride=2, padding=3, bias=False)

        self.bn1 = norm_layer(stem_width * 2 if deep_stem else 64, eps=bn_eps, momentum=bn_momentum)
        self.hha_bn1 = norm_layer(stem_width * 2 if deep_stem else 64, eps=bn_eps, momentum=bn_momentum)
        self.relu = nn.ReLU(inplace=inplace)
        self.hha_relu = nn.ReLU(inplace=inplace)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.hha_maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, norm_layer, 64, layers[0], inplace,
                                       bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.layer2 = self._make_layer(block, norm_layer, 128, layers[1], inplace, stride=2,
                                       bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.layer3 = self._make_layer(block, norm_layer, 256, layers[2], inplace, stride=2,
                                       bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.layer4 = self._make_layer(block, norm_layer, 512, layers[3], inplace, stride=2,
                                       bn_eps=bn_eps, bn_momentum=bn_momentum)

        # 每 stage 后的 SAGate 融合（通道数 = base_planes * block.expansion）
        base_planes = [64, 128, 256, 512]
        ch_list = [p * block.expansion for p in base_planes]
        self.sagates = nn.ModuleList([
            SAGate(in_planes=ch_list[0], bn_momentum=bn_momentum),
            SAGate(in_planes=ch_list[1], bn_momentum=bn_momentum),
            SAGate(in_planes=ch_list[2], bn_momentum=bn_momentum),
            SAGate(in_planes=ch_list[3], bn_momentum=bn_momentum),
        ])

    def _make_layer(self, block, norm_layer, planes, blocks, inplace=True,
                    stride=1, bn_eps=1e-5, bn_momentum=0.1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                norm_layer(planes * block.expansion, eps=bn_eps, momentum=bn_momentum),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, norm_layer, bn_eps,
                            bn_momentum, downsample, inplace))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes,
                                norm_layer=norm_layer, bn_eps=bn_eps,
                                bn_momentum=bn_momentum, inplace=inplace))
        return nn.Sequential(*layers)

    def forward(self, x1, x2):
        x1 = self.conv1(x1)
        x1 = self.bn1(x1)
        x1 = self.relu(x1)
        x1 = self.maxpool(x1)

        x2 = self.hha_conv1(x2)
        x2 = self.hha_bn1(x2)
        x2 = self.hha_relu(x2)
        x2 = self.hha_maxpool(x2)

        x = [x1, x2]
        blocks = []
        merges = []

        x = self.layer1(x)
        x, merge = self.sagates[0](x)
        blocks.append(x)
        merges.append(merge)

        x = self.layer2(x)
        x, merge = self.sagates[1](x)
        blocks.append(x)
        merges.append(merge)

        x = self.layer3(x)
        x, merge = self.sagates[2](x)
        blocks.append(x)
        merges.append(merge)

        x = self.layer4(x)
        x, merge = self.sagates[3](x)
        blocks.append(x)
        merges.append(merge)

        return blocks, merges


# ============================================================
#  预训练权重加载（双路复制）
# ============================================================

def load_dualpath_model(model, model_file, is_restore=False):
    """加载单路 ResNet 预训练权重复制到双路"""
    t_start = time.time()

    if isinstance(model_file, str):
        raw_state_dict = torch.load(model_file, map_location='cpu')
        if 'model' in raw_state_dict:
            raw_state_dict = raw_state_dict['model']
    else:
        raw_state_dict = model_file

    state_dict = {}
    for k, v in raw_state_dict.items():
        state_dict[k.replace('.bn.', '.')] = v
        if 'conv1' in k:
            state_dict[k] = v
            state_dict[k.replace('conv1', 'hha_conv1')] = v
        if 'conv2' in k:
            state_dict[k] = v
            state_dict[k.replace('conv2', 'hha_conv2')] = v
        if 'conv3' in k:
            state_dict[k] = v
            state_dict[k.replace('conv3', 'hha_conv3')] = v
        if 'bn1' in k:
            state_dict[k] = v
            state_dict[k.replace('bn1', 'hha_bn1')] = v
        if 'bn2' in k:
            state_dict[k] = v
            state_dict[k.replace('bn2', 'hha_bn2')] = v
        if 'bn3' in k:
            state_dict[k] = v
            state_dict[k.replace('bn3', 'hha_bn3')] = v
        if 'downsample' in k:
            state_dict[k] = v
            state_dict[k.replace('downsample', 'hha_downsample')] = v

    if is_restore:
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            new_state_dict['module.' + k] = v
        state_dict = new_state_dict

    model.load_state_dict(state_dict, strict=False)
    del state_dict

    t_end = time.time()
    print(f"[sa_gate] 加载预训练权重，耗时 {t_end - t_start:.1f}s")
    return model


# ============================================================
#  工厂函数
# ============================================================

def resnet18(pretrained_model=None, **kwargs):
    model = DualResNet(DualBasicBlock, [2, 2, 2, 2], **kwargs)
    if pretrained_model is not None:
        model = load_dualpath_model(model, pretrained_model)
    return model


def resnet34(pretrained_model=None, **kwargs):
    model = DualResNet(DualBasicBlock, [3, 4, 6, 3], **kwargs)
    if pretrained_model is not None:
        model = load_dualpath_model(model, pretrained_model)
    return model


def resnet50(pretrained_model=None, **kwargs):
    model = DualResNet(DualBottleneck, [3, 4, 6, 3], **kwargs)
    if pretrained_model is not None:
        model = load_dualpath_model(model, pretrained_model)
    return model


def resnet101(pretrained_model=None, **kwargs):
    model = DualResNet(DualBottleneck, [3, 4, 23, 3], **kwargs)
    if pretrained_model is not None:
        model = load_dualpath_model(model, pretrained_model)
    return model


def resnet152(pretrained_model=None, **kwargs):
    model = DualResNet(DualBottleneck, [3, 8, 36, 3], **kwargs)
    if pretrained_model is not None:
        model = load_dualpath_model(model, pretrained_model)
    return model


BACKBONE_FN = {
    "resnet50":  resnet50,
    "resnet101": resnet101,
    "resnet152": resnet152,
}


# ============================================================
#  _FCNHead —— 辅助分类头
# ============================================================

class _FCNHead(nn.Module):
    def __init__(self, in_channels, channels, norm_layer=nn.BatchNorm2d, bn_momentum=0.003):
        super().__init__()
        inter_channels = in_channels // 4
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, 3, padding=1, bias=False),
            norm_layer(inter_channels, momentum=bn_momentum),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(inter_channels, channels, 1)
        )

    def forward(self, x):
        return self.block(x)


# ============================================================
#  ASPP —— 空洞空间金字塔池化
# ============================================================

def _try_index(lst, idx):
    try:
        return lst[idx]
    except (IndexError, TypeError):
        return 0


class ASPP(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 dilation_rates=(12, 24, 36),
                 hidden_channels=256,
                 norm_act=nn.BatchNorm2d,
                 pooling_size=None):
        super().__init__()
        self.pooling_size = pooling_size

        self.map_convs = nn.ModuleList([
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
            nn.Conv2d(in_channels, hidden_channels, 3, bias=False,
                      dilation=dilation_rates[0], padding=dilation_rates[0]),
            nn.Conv2d(in_channels, hidden_channels, 3, bias=False,
                      dilation=dilation_rates[1], padding=dilation_rates[1]),
            nn.Conv2d(in_channels, hidden_channels, 3, bias=False,
                      dilation=dilation_rates[2], padding=dilation_rates[2])
        ])
        self.map_bn = norm_act(hidden_channels * 4)

        self.global_pooling_conv = nn.Conv2d(in_channels, hidden_channels, 1, bias=False)
        self.global_pooling_bn = norm_act(hidden_channels)

        self.red_conv = nn.Conv2d(hidden_channels * 4, out_channels, 1, bias=False)
        self.pool_red_conv = nn.Conv2d(hidden_channels, out_channels, 1, bias=False)
        self.red_bn = norm_act(out_channels)

        self.leak_relu = nn.LeakyReLU()

    def forward(self, x):
        out = torch.cat([m(x) for m in self.map_convs], dim=1)
        out = self.map_bn(out)
        out = self.leak_relu(out)
        out = self.red_conv(out)

        pool = self._global_pooling(x)
        pool = self.global_pooling_conv(pool)
        pool = self.global_pooling_bn(pool)
        pool = self.leak_relu(pool)
        pool = self.pool_red_conv(pool)
        if self.training or self.pooling_size is None:
            pool = pool.repeat(1, 1, x.size(2), x.size(3))

        out += pool
        out = self.red_bn(out)
        out = self.leak_relu(out)
        return out

    def _global_pooling(self, x):
        if self.training or self.pooling_size is None:
            pool = x.view(x.size(0), x.size(1), -1).mean(dim=-1)
            pool = pool.view(x.size(0), x.size(1), 1, 1)
        else:
            h, w = x.shape[2:]
            ps = (min(_try_index(self.pooling_size, 0), h),
                  min(_try_index(self.pooling_size, 1), w))
            padding = (
                (ps[1] - 1) // 2,
                (ps[1] - 1) // 2 if ps[1] % 2 == 1 else (ps[1] - 1) // 2 + 1,
                (ps[0] - 1) // 2,
                (ps[0] - 1) // 2 if ps[0] % 2 == 1 else (ps[0] - 1) // 2 + 1,
            )
            pool = F.avg_pool2d(x, ps, stride=1)
            pool = F.pad(pool, pad=padding, mode="replicate")
        return pool


# ============================================================
#  DualHead —— ASPP 解码头
# ============================================================

class DualHead(nn.Module):
    """DeepLab-ASPP 解码头，接收 SAGate 融合后的多尺度特征"""

    def __init__(self, classify_classes, norm_act=nn.BatchNorm2d, bn_momentum=0.0003,
                 aspp_in_channels=2048):
        super().__init__()
        self.classify_classes = classify_classes
        self.aspp = ASPP(aspp_in_channels, 256, [6, 12, 18], norm_act=norm_act)

        self.reduce = nn.Sequential(
            nn.Conv2d(256, 48, 1, bias=False),
            norm_act(48, momentum=bn_momentum),
            nn.ReLU(),
        )

        self.last_conv = nn.Sequential(
            nn.Conv2d(304, 256, kernel_size=3, stride=1, padding=1, bias=False),
            norm_act(256, momentum=bn_momentum),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            norm_act(256, momentum=bn_momentum),
            nn.ReLU(),
            nn.Dropout2d(0.1)
        )

        self.classify = nn.Conv2d(256, classify_classes, kernel_size=1, bias=True)
        self.auxlayer = _FCNHead(aspp_in_channels, classify_classes, bn_momentum=bn_momentum)

    def forward(self, merges, return_aux=False):
        """
        merges: [merge_s1, merge_s2, merge_s3, merge_s4]
                通道数随 backbone 变体自动适配
        """
        f = merges[-1]                         # 最深特征
        encoder_out = f

        f = self.aspp(f)                        # → 256c

        low_level = merges[0]                   # 最浅融合特征
        low_h, low_w = low_level.shape[2:]
        low_level = self.reduce(low_level)       # → 48c

        f = F.interpolate(f, size=(low_h, low_w), mode='bilinear', align_corners=True)
        f = torch.cat([f, low_level], dim=1)     # 256 + 48 = 304
        f = self.last_conv(f)                    # → 256c

        pred = self.classify(f)

        if return_aux:
            aux = self.auxlayer(encoder_out)
            return pred, aux
        return pred


# ============================================================
#  SA_Gate 主模型
# ============================================================

class SA_Gate(nn.Module):
    """
    SA-Gate: DualResNet + SAGate Fusion + ASPP Decoder

    输入:  (B, total_channels, H, W)  — 单 tensor
    输出:  (B, num_classes, H, W)      — 单 logits
    """

    __model_name__ = "sa_gate"

    def __init__(self, num_classes=2, in_channels=15, **kwargs):
        super().__init__()

        # --- 解析参数 ---
        backbone_name   = kwargs.get("backbone", "resnet101")
        in_chans_path1  = kwargs.get("in_chans_path1", 3)
        in_chans_path2  = kwargs.get("in_chans_path2", 12)
        deep_stem       = kwargs.get("deep_stem", True)
        stem_width      = kwargs.get("stem_width", 64)
        output_stride   = kwargs.get("output_stride", 16)
        pretrained      = kwargs.get("pretrained", None)
        bn_eps          = kwargs.get("bn_eps", 1e-5)
        bn_momentum     = kwargs.get("bn_momentum", 0.1)

        assert in_chans_path1 + in_chans_path2 <= in_channels, \
            f"in_chans_path1({in_chans_path1}) + in_chans_path2({in_chans_path2}) > in_channels({in_channels})"
        self.in_chans_path1 = in_chans_path1
        self.in_chans_path2 = in_chans_path2

        # --- 构建骨干 ---
        assert backbone_name in BACKBONE_FN, \
            f"backbone 必须是 {list(BACKBONE_FN.keys())} 之一"
        backbone_fn = BACKBONE_FN[backbone_name]
        self.backbone = backbone_fn(
            pretrained_model=pretrained,
            norm_layer=nn.BatchNorm2d,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
            deep_stem=deep_stem,
            stem_width=stem_width,
            in_chans_path1=in_chans_path1,
            in_chans_path2=in_chans_path2,
        )

        # --- Dilated 设置 ---
        self._apply_dilation(output_stride)

        # --- ASPP 输入通道数（骨干末层输出通道）---
        block = self.backbone.layer4[0]
        aspp_in_channels = 512 * block.expansion   # expansion=4 → 2048

        self.head = DualHead(
            classify_classes=num_classes,
            norm_act=nn.BatchNorm2d,
            bn_momentum=bn_momentum,
            aspp_in_channels=aspp_in_channels,
        )

        self.output_stride = output_stride

    def _apply_dilation(self, output_stride):
        """对卷积层应用空洞卷积以实现指定 output_stride"""
        if output_stride == 16:
            dilate = 2
            for m in self.backbone.layer4.children():
                m.apply(partial(self._nostride_dilate, dilate=dilate))
                dilate *= 2
        elif output_stride == 8:
            # layer3 stride 1 → dilation 2, layer4 stride 1 → dilation 4
            dilate = 2
            for m in self.backbone.layer3.children():
                m.apply(partial(self._nostride_dilate, dilate=dilate))
                dilate *= 2
            for m in self.backbone.layer4.children():
                m.apply(partial(self._nostride_dilate, dilate=dilate))
                dilate *= 2

    @staticmethod
    def _nostride_dilate(m, dilate):
        if isinstance(m, nn.Conv2d):
            if m.stride == (2, 2):
                m.stride = (1, 1)
                if m.kernel_size == (3, 3):
                    m.dilation = (dilate, dilate)
                    m.padding = (dilate, dilate)
            else:
                if m.kernel_size == (3, 3):
                    m.dilation = (dilate, dilate)
                    m.padding = (dilate, dilate)

    def forward(self, x):
        """
        x: (B, total_ch, H, W)
        → 拆分两路 → DualResNet → ASPP → bilinear → (B, num_classes, H, W)
        """
        ori_h, ori_w = x.shape[2:]

        # 拆分通道
        x1 = x[:, :self.in_chans_path1, :, :]
        x2 = x[:, self.in_chans_path1:self.in_chans_path1 + self.in_chans_path2, :, :]

        # 双路编码
        _blocks, merges = self.backbone(x1, x2)

        # ASPP 解码
        pred = self.head(merges, return_aux=False)

        # 恢复原始分辨率
        pred = F.interpolate(pred, size=(ori_h, ori_w), mode='bilinear', align_corners=True)
        return pred


if __name__ == "__main__":
    model = SA_Gate(num_classes=2, in_channels=15,
                    backbone="resnet101", in_chans_path1=3, in_chans_path2=12,
                    deep_stem=True, stem_width=64)
    x = torch.randn(2, 15, 128, 128)
    out = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {out.shape}")

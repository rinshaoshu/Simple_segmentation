"""
CMX (Cross-Modal Fusion) —— 双路 SegFormer 编码器 + MLP 解码器

用法:
    cfg.MODEL_NAME = "cmx"
    cfg.IN_CHANNELS = 15
    cfg.MODEL_PARAMS["cmx"]["in_chans_rgb"] = 3
    cfg.MODEL_PARAMS["cmx"]["in_chans_x"] = 12
    model = build_model(cfg)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from functools import partial


# ============================================================
#  兼容函数（替代 timm）
# ============================================================

def _trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    """截断正态初始化（替代 timm.models.layers.trunc_normal_）"""
    try:
        torch.nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)
    except AttributeError:
        with torch.no_grad():
            tensor.normal_(mean, std)
            tensor.clamp_(min=mean + a * std, max=mean + b * std)


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample（替代 timm）"""

    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


# ============================================================
#  SegFormer Transformer Block 组件
# ============================================================

class CMXDWConv(nn.Module):
    """深度可分离卷积"""
    def __init__(self, dim=768):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.permute(0, 2, 1).reshape(B, C, H, W).contiguous()
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class CMXMlp(nn.Module):
    """MLP with DWConv"""
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = CMXDWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            _trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class CMXAttention(nn.Module):
    """Efficient Self-Attention (with optional spatial reduction)"""
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divisible by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            _trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)
            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
            x_ = self.norm(x_)
            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CMXBlock(nn.Module):
    """Transformer Block: Self-Attention -> Mix FFN"""
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0.,
                 attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, sr_ratio=1):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = CMXAttention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = CMXMlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            _trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))
        return x


class OverlapPatchEmbed(nn.Module):
    """Overlapping Patch Embedding"""
    def __init__(self, img_size=224, patch_size=7, stride=4, in_chans=3, embed_dim=768):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size // 2, patch_size // 2))
        self.norm = nn.LayerNorm(embed_dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            _trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


# ============================================================
#  Feature Rectify Module (FRM)
# ============================================================

class ChannelWeights(nn.Module):
    def __init__(self, dim, reduction=1):
        super().__init__()
        self.dim = dim
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim * 4, self.dim * 4 // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(self.dim * 4 // reduction, self.dim * 2),
            nn.Sigmoid())

    def forward(self, x1, x2):
        B, _, H, W = x1.shape
        x = torch.cat((x1, x2), dim=1)
        avg = self.avg_pool(x).view(B, self.dim * 2)
        max_ = self.max_pool(x).view(B, self.dim * 2)
        y = torch.cat((avg, max_), dim=1)
        y = self.mlp(y).view(B, self.dim * 2, 1)
        channel_weights = y.reshape(B, 2, self.dim, 1, 1).permute(1, 0, 2, 3, 4)
        return channel_weights


class SpatialWeights(nn.Module):
    def __init__(self, dim, reduction=1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(dim * 2, dim // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, 2, kernel_size=1),
            nn.Sigmoid())

    def forward(self, x1, x2):
        x = torch.cat((x1, x2), dim=1)
        spatial_weights = self.mlp(x).reshape(x.shape[0], 2, 1, x.shape[2], x.shape[3]).permute(1, 0, 2, 3, 4)
        return spatial_weights


class FeatureRectifyModule(nn.Module):
    def __init__(self, dim, reduction=1, lambda_c=.5, lambda_s=.5):
        super().__init__()
        self.lambda_c = lambda_c
        self.lambda_s = lambda_s
        self.channel_weights = ChannelWeights(dim=dim, reduction=reduction)
        self.spatial_weights = SpatialWeights(dim=dim, reduction=reduction)

    def forward(self, x1, x2):
        channel_weights = self.channel_weights(x1, x2)
        spatial_weights = self.spatial_weights(x1, x2)
        out_x1 = x1 + self.lambda_c * channel_weights[1] * x2 + self.lambda_s * spatial_weights[1] * x2
        out_x2 = x2 + self.lambda_c * channel_weights[0] * x1 + self.lambda_s * spatial_weights[0] * x1
        return out_x1, out_x2


# ============================================================
#  Feature Fusion Module (FFM)
# ============================================================

class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divisible by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.kv1 = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.kv2 = nn.Linear(dim, dim * 2, bias=qkv_bias)

    def forward(self, x1, x2):
        B, N, C = x1.shape
        q1 = x1.reshape(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()
        q2 = x2.reshape(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()
        k1, v1 = self.kv1(x1).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
        k2, v2 = self.kv2(x2).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()

        ctx1 = (k1.transpose(-2, -1) @ v1) * self.scale
        ctx1 = ctx1.softmax(dim=-2)
        ctx2 = (k2.transpose(-2, -1) @ v2) * self.scale
        ctx2 = ctx2.softmax(dim=-2)

        x1 = (q1 @ ctx2).permute(0, 2, 1, 3).reshape(B, N, C).contiguous()
        x2 = (q2 @ ctx1).permute(0, 2, 1, 3).reshape(B, N, C).contiguous()
        return x1, x2


class CrossPath(nn.Module):
    def __init__(self, dim, reduction=1, num_heads=None, norm_layer=nn.LayerNorm):
        super().__init__()
        self.channel_proj1 = nn.Linear(dim, dim // reduction * 2)
        self.channel_proj2 = nn.Linear(dim, dim // reduction * 2)
        self.act1 = nn.ReLU(inplace=True)
        self.act2 = nn.ReLU(inplace=True)
        self.cross_attn = CrossAttention(dim // reduction, num_heads=num_heads)
        self.end_proj1 = nn.Linear(dim // reduction * 2, dim)
        self.end_proj2 = nn.Linear(dim // reduction * 2, dim)
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)

    def forward(self, x1, x2):
        y1, u1 = self.act1(self.channel_proj1(x1)).chunk(2, dim=-1)
        y2, u2 = self.act2(self.channel_proj2(x2)).chunk(2, dim=-1)
        v1, v2 = self.cross_attn(u1, u2)
        y1 = torch.cat((y1, v1), dim=-1)
        y2 = torch.cat((y2, v2), dim=-1)
        out_x1 = self.norm1(x1 + self.end_proj1(y1))
        out_x2 = self.norm2(x2 + self.end_proj2(y2))
        return out_x1, out_x2


class ChannelEmbed(nn.Module):
    def __init__(self, in_channels, out_channels, reduction=1, norm_layer=nn.BatchNorm2d):
        super().__init__()
        self.out_channels = out_channels
        self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.channel_embed = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // reduction, kernel_size=1, bias=True),
            nn.Conv2d(out_channels // reduction, out_channels // reduction,
                      kernel_size=3, stride=1, padding=1, bias=True, groups=out_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // reduction, out_channels, kernel_size=1, bias=True),
            norm_layer(out_channels))
        self.norm = norm_layer(out_channels)

    def forward(self, x, H, W):
        B, N, _C = x.shape
        x = x.permute(0, 2, 1).reshape(B, _C, H, W).contiguous()
        residual = self.residual(x)
        x = self.channel_embed(x)
        out = self.norm(residual + x)
        return out


class FeatureFusionModule(nn.Module):
    def __init__(self, dim, reduction=1, num_heads=None, norm_layer=nn.BatchNorm2d):
        super().__init__()
        self.cross = CrossPath(dim=dim, reduction=reduction, num_heads=num_heads)
        self.channel_emb = ChannelEmbed(in_channels=dim * 2, out_channels=dim,
                                        reduction=reduction, norm_layer=norm_layer)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            _trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x1, x2):
        B, C, H, W = x1.shape
        x1 = x1.flatten(2).transpose(1, 2)
        x2 = x2.flatten(2).transpose(1, 2)
        x1, x2 = self.cross(x1, x2)
        merge = torch.cat((x1, x2), dim=-1)
        merge = self.channel_emb(merge, H, W)
        return merge


# ============================================================
#  MLP Decoder (All-MLP, from SegFormer)
# ============================================================

class MLP(nn.Module):
    """Linear Embedding"""
    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)
        return x


class DecoderHead(nn.Module):
    def __init__(self, in_channels=None, num_classes=40, dropout_ratio=0.1,
                 norm_layer=nn.BatchNorm2d, embed_dim=768, align_corners=False):
        super().__init__()
        if in_channels is None:
            in_channels = [64, 128, 320, 512]
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.align_corners = align_corners
        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio > 0 else None

        c1_in, c2_in, c3_in, c4_in = self.in_channels

        self.linear_c4 = MLP(input_dim=c4_in, embed_dim=embed_dim)
        self.linear_c3 = MLP(input_dim=c3_in, embed_dim=embed_dim)
        self.linear_c2 = MLP(input_dim=c2_in, embed_dim=embed_dim)
        self.linear_c1 = MLP(input_dim=c1_in, embed_dim=embed_dim)

        self.linear_fuse = nn.Sequential(
            nn.Conv2d(in_channels=embed_dim * 4, out_channels=embed_dim, kernel_size=1),
            norm_layer(embed_dim),
            nn.ReLU(inplace=True))

        self.linear_pred = nn.Conv2d(embed_dim, self.num_classes, kernel_size=1)

    def forward(self, inputs):
        c1, c2, c3, c4 = inputs
        n = c1.shape[0]

        _c4 = self.linear_c4(c4).permute(0, 2, 1).reshape(n, -1, c4.shape[2], c4.shape[3])
        _c4 = F.interpolate(_c4, size=c1.size()[2:], mode='bilinear', align_corners=self.align_corners)

        _c3 = self.linear_c3(c3).permute(0, 2, 1).reshape(n, -1, c3.shape[2], c3.shape[3])
        _c3 = F.interpolate(_c3, size=c1.size()[2:], mode='bilinear', align_corners=self.align_corners)

        _c2 = self.linear_c2(c2).permute(0, 2, 1).reshape(n, -1, c2.shape[2], c2.shape[3])
        _c2 = F.interpolate(_c2, size=c1.size()[2:], mode='bilinear', align_corners=self.align_corners)

        _c1 = self.linear_c1(c1).permute(0, 2, 1).reshape(n, -1, c1.shape[2], c1.shape[3])

        _c = self.linear_fuse(torch.cat([_c4, _c3, _c2, _c1], dim=1))
        if self.dropout is not None:
            _c = self.dropout(_c)
        x = self.linear_pred(_c)
        return x


# ============================================================
#  双路 SegFormer 编码器 (RGBXTransformer)
# ============================================================

class RGBXTransformer(nn.Module):
    """双路 SegFormer 编码器，每路独立，每 stage 后做 FRM + FFM 融合"""

    def __init__(self, img_size=224, in_chans_rgb=3, in_chans_x=3, embed_dims=None,
                 num_heads=None, mlp_ratios=None, qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.,
                 norm_layer=nn.LayerNorm, norm_fuse=nn.BatchNorm2d,
                 depths=None, sr_ratios=None):
        super().__init__()
        if embed_dims is None:
            embed_dims = [64, 128, 320, 512]
        if depths is None:
            depths = [3, 4, 6, 3]
        if num_heads is None:
            num_heads = [1, 2, 5, 8]
        if mlp_ratios is None:
            mlp_ratios = [4, 4, 4, 4]
        if sr_ratios is None:
            sr_ratios = [8, 4, 2, 1]

        self.depths = depths

        # --- Patch Embed: RGB 分支 ---
        self.patch_embed1 = OverlapPatchEmbed(img_size=img_size, patch_size=7, stride=4,
                                              in_chans=in_chans_rgb, embed_dim=embed_dims[0])
        self.patch_embed2 = OverlapPatchEmbed(img_size=img_size // 4, patch_size=3, stride=2,
                                              in_chans=embed_dims[0], embed_dim=embed_dims[1])
        self.patch_embed3 = OverlapPatchEmbed(img_size=img_size // 8, patch_size=3, stride=2,
                                              in_chans=embed_dims[1], embed_dim=embed_dims[2])
        self.patch_embed4 = OverlapPatchEmbed(img_size=img_size // 16, patch_size=3, stride=2,
                                              in_chans=embed_dims[2], embed_dim=embed_dims[3])

        # --- Patch Embed: X 分支 ---
        self.extra_patch_embed1 = OverlapPatchEmbed(img_size=img_size, patch_size=7, stride=4,
                                                    in_chans=in_chans_x, embed_dim=embed_dims[0])
        self.extra_patch_embed2 = OverlapPatchEmbed(img_size=img_size // 4, patch_size=3, stride=2,
                                                    in_chans=embed_dims[0], embed_dim=embed_dims[1])
        self.extra_patch_embed3 = OverlapPatchEmbed(img_size=img_size // 8, patch_size=3, stride=2,
                                                    in_chans=embed_dims[1], embed_dim=embed_dims[2])
        self.extra_patch_embed4 = OverlapPatchEmbed(img_size=img_size // 16, patch_size=3, stride=2,
                                                    in_chans=embed_dims[2], embed_dim=embed_dims[3])

        # --- Transformer Blocks ---
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0

        def _make_blocks(dim, n_heads, mlp_r, dpr_start, depth, sr):
            return nn.ModuleList([
                CMXBlock(dim=dim, num_heads=n_heads, mlp_ratio=mlp_r, qkv_bias=qkv_bias,
                         qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate,
                         drop_path=dpr[dpr_start + i], norm_layer=norm_layer, sr_ratio=sr)
                for i in range(depth)])

        self.block1 = _make_blocks(embed_dims[0], num_heads[0], mlp_ratios[0], cur, depths[0], sr_ratios[0])
        self.extra_block1 = _make_blocks(embed_dims[0], num_heads[0], mlp_ratios[0], cur, depths[0], sr_ratios[0])
        self.norm1 = norm_layer(embed_dims[0])
        self.extra_norm1 = norm_layer(embed_dims[0])
        cur += depths[0]

        self.block2 = _make_blocks(embed_dims[1], num_heads[1], mlp_ratios[1], cur, depths[1], sr_ratios[1])
        self.extra_block2 = _make_blocks(embed_dims[1], num_heads[1], mlp_ratios[1], cur, depths[1], sr_ratios[1])
        self.norm2 = norm_layer(embed_dims[1])
        self.extra_norm2 = norm_layer(embed_dims[1])
        cur += depths[1]

        self.block3 = _make_blocks(embed_dims[2], num_heads[2], mlp_ratios[2], cur, depths[2], sr_ratios[2])
        self.extra_block3 = _make_blocks(embed_dims[2], num_heads[2], mlp_ratios[2], cur, depths[2], sr_ratios[2])
        self.norm3 = norm_layer(embed_dims[2])
        self.extra_norm3 = norm_layer(embed_dims[2])
        cur += depths[2]

        self.block4 = _make_blocks(embed_dims[3], num_heads[3], mlp_ratios[3], cur, depths[3], sr_ratios[3])
        self.extra_block4 = _make_blocks(embed_dims[3], num_heads[3], mlp_ratios[3], cur, depths[3], sr_ratios[3])
        self.norm4 = norm_layer(embed_dims[3])
        self.extra_norm4 = norm_layer(embed_dims[3])

        # --- 跨模态融合模块 (每 stage 各一) ---
        self.FRMs = nn.ModuleList([
            FeatureRectifyModule(dim=embed_dims[0], reduction=1),
            FeatureRectifyModule(dim=embed_dims[1], reduction=1),
            FeatureRectifyModule(dim=embed_dims[2], reduction=1),
            FeatureRectifyModule(dim=embed_dims[3], reduction=1),
        ])

        self.FFMs = nn.ModuleList([
            FeatureFusionModule(dim=embed_dims[0], reduction=1, num_heads=num_heads[0], norm_layer=norm_fuse),
            FeatureFusionModule(dim=embed_dims[1], reduction=1, num_heads=num_heads[1], norm_layer=norm_fuse),
            FeatureFusionModule(dim=embed_dims[2], reduction=1, num_heads=num_heads[2], norm_layer=norm_fuse),
            FeatureFusionModule(dim=embed_dims[3], reduction=1, num_heads=num_heads[3], norm_layer=norm_fuse),
        ])

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            _trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x_rgb, x_e):
        """
        x_rgb: (B, C_rgb, H, W)
        x_e:   (B, C_x, H, W)
        返回: [fused_stage1, fused_stage2, fused_stage3, fused_stage4]
        """
        B = x_rgb.shape[0]
        outs = []

        # ---- Stage 1 ----
        x_rgb, H, W = self.patch_embed1(x_rgb)
        x_e, _, _ = self.extra_patch_embed1(x_e)
        for blk in self.block1:
            x_rgb = blk(x_rgb, H, W)
        for blk in self.extra_block1:
            x_e = blk(x_e, H, W)
        x_rgb = self.norm1(x_rgb)
        x_e = self.extra_norm1(x_e)
        x_rgb = x_rgb.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        x_e = x_e.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        x_rgb, x_e = self.FRMs[0](x_rgb, x_e)
        outs.append(self.FFMs[0](x_rgb, x_e))

        # ---- Stage 2 ----
        x_rgb, H, W = self.patch_embed2(x_rgb)
        x_e, _, _ = self.extra_patch_embed2(x_e)
        for blk in self.block2:
            x_rgb = blk(x_rgb, H, W)
        for blk in self.extra_block2:
            x_e = blk(x_e, H, W)
        x_rgb = self.norm2(x_rgb)
        x_e = self.extra_norm2(x_e)
        x_rgb = x_rgb.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        x_e = x_e.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        x_rgb, x_e = self.FRMs[1](x_rgb, x_e)
        outs.append(self.FFMs[1](x_rgb, x_e))

        # ---- Stage 3 ----
        x_rgb, H, W = self.patch_embed3(x_rgb)
        x_e, _, _ = self.extra_patch_embed3(x_e)
        for blk in self.block3:
            x_rgb = blk(x_rgb, H, W)
        for blk in self.extra_block3:
            x_e = blk(x_e, H, W)
        x_rgb = self.norm3(x_rgb)
        x_e = self.extra_norm3(x_e)
        x_rgb = x_rgb.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        x_e = x_e.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        x_rgb, x_e = self.FRMs[2](x_rgb, x_e)
        outs.append(self.FFMs[2](x_rgb, x_e))

        # ---- Stage 4 ----
        x_rgb, H, W = self.patch_embed4(x_rgb)
        x_e, _, _ = self.extra_patch_embed4(x_e)
        for blk in self.block4:
            x_rgb = blk(x_rgb, H, W)
        for blk in self.extra_block4:
            x_e = blk(x_e, H, W)
        x_rgb = self.norm4(x_rgb)
        x_e = self.extra_norm4(x_e)
        x_rgb = x_rgb.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        x_e = x_e.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        x_rgb, x_e = self.FRMs[3](x_rgb, x_e)
        outs.append(self.FFMs[3](x_rgb, x_e))

        return outs


# ============================================================
#  Backbone 变体配置
# ============================================================

BACKBONE_CONFIGS = {
    "mit_b0": dict(
        embed_dims=[32, 64, 160, 256], num_heads=[1, 2, 5, 8],
        mlp_ratios=[4, 4, 4, 4], depths=[2, 2, 2, 2], sr_ratios=[8, 4, 2, 1],
        drop_rate=0.0, drop_path_rate=0.1,
    ),
    "mit_b1": dict(
        embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8],
        mlp_ratios=[4, 4, 4, 4], depths=[2, 2, 2, 2], sr_ratios=[8, 4, 2, 1],
        drop_rate=0.0, drop_path_rate=0.1,
    ),
    "mit_b2": dict(
        embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8],
        mlp_ratios=[4, 4, 4, 4], depths=[3, 4, 6, 3], sr_ratios=[8, 4, 2, 1],
        drop_rate=0.0, drop_path_rate=0.1,
    ),
    "mit_b3": dict(
        embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8],
        mlp_ratios=[4, 4, 4, 4], depths=[3, 4, 18, 3], sr_ratios=[8, 4, 2, 1],
        drop_rate=0.0, drop_path_rate=0.1,
    ),
    "mit_b4": dict(
        embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8],
        mlp_ratios=[4, 4, 4, 4], depths=[3, 8, 27, 3], sr_ratios=[8, 4, 2, 1],
        drop_rate=0.0, drop_path_rate=0.1,
    ),
    "mit_b5": dict(
        embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8],
        mlp_ratios=[4, 4, 4, 4], depths=[3, 6, 40, 3], sr_ratios=[8, 4, 2, 1],
        drop_rate=0.0, drop_path_rate=0.1,
    ),
}


def _make_backbone(backbone_name, img_size, in_chans_rgb, in_chans_x, norm_fuse):
    """根据名称构建 RGBXTransformer 实例"""
    cfg = BACKBONE_CONFIGS.get(backbone_name, BACKBONE_CONFIGS["mit_b2"])
    return RGBXTransformer(
        img_size=img_size, in_chans_rgb=in_chans_rgb, in_chans_x=in_chans_x,
        embed_dims=cfg["embed_dims"], num_heads=cfg["num_heads"],
        mlp_ratios=cfg["mlp_ratios"], qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        depths=cfg["depths"], sr_ratios=cfg["sr_ratios"],
        drop_rate=cfg["drop_rate"], drop_path_rate=cfg["drop_path_rate"],
        norm_fuse=norm_fuse,
    )


# ============================================================
#  CMX 主模型（Encoder + Decoder + 上采样）
# ============================================================

class CMX(nn.Module):
    """CMX: Cross-Modal Fusion 语义分割模型

    输入: (B, in_channels, H, W)  单 tensor
    内部按 in_chans_rgb / in_chans_x 拆分成两路 → 双路编码器 → MLP 解码器 → bilinear 上采样

    配置示例 (config.py):
        "cmx": {
            "backbone":         "mit_b2",
            "in_chans_rgb":     3,
            "in_chans_x":       12,
            "decoder_embed_dim": 512,
            "dropout_ratio":    0.0,
        }
    """

    __model_name__ = "cmx"

    def __init__(self, num_classes=2, in_channels=15, **kwargs):
        super().__init__()

        # --- 解析参数 ---
        backbone_name      = kwargs.get("backbone", "mit_b2")
        in_chans_rgb       = kwargs.get("in_chans_rgb", 3)
        in_chans_x         = kwargs.get("in_chans_x", 12)
        decoder_embed_dim  = kwargs.get("decoder_embed_dim", 512)
        dropout_ratio      = kwargs.get("dropout_ratio", 0.0)
        norm_fuse          = nn.BatchNorm2d  # FFM 融合用

        # 校验通道数
        assert in_chans_rgb + in_chans_x <= in_channels, \
            f"in_chans_rgb({in_chans_rgb}) + in_chans_x({in_chans_x}) > in_channels({in_channels})"
        self.in_chans_rgb = in_chans_rgb
        self.in_chans_x = in_chans_x

        # --- 编码器 ---
        img_size = 224  # 通用大小，实际运行时由 OverlapPatchEmbed 动态适配
        self.encoder = _make_backbone(
            backbone_name, img_size=img_size,
            in_chans_rgb=in_chans_rgb, in_chans_x=in_chans_x,
            norm_fuse=norm_fuse,
        )

        # --- 解码器 ---
        backbone_cfg = BACKBONE_CONFIGS.get(backbone_name, BACKBONE_CONFIGS["mit_b2"])
        embed_dims = backbone_cfg["embed_dims"]
        self.decoder = DecoderHead(
            in_channels=embed_dims, num_classes=num_classes,
            dropout_ratio=dropout_ratio, norm_layer=nn.BatchNorm2d,
            embed_dim=decoder_embed_dim,
        )

    def forward(self, x):
        """
        x: (B, total_channels, H, W)
        → split → encoder → decoder → upsample → (B, num_classes, H, W)
        """
        ori_size = x.shape[2:]

        # 拆分通道
        x_rgb = x[:, :self.in_chans_rgb, :, :]
        x_e   = x[:, self.in_chans_rgb:self.in_chans_rgb + self.in_chans_x, :, :]

        # 编码 + 融合
        features = self.encoder(x_rgb, x_e)

        # 解码（输出 1/4 分辨率）
        out = self.decoder(features)

        # 恢复原图分辨率
        out = F.interpolate(out, size=ori_size, mode='bilinear', align_corners=False)
        return out

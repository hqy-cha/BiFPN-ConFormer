# References:
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# DeiT: https://github.com/facebookresearch/deit
# ConvMAE: https://github.com/Alpha-VL/ConvMAE
# --------------------------------------------------------

import torch
import torch.nn as nn
from functools import partial

from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.models.helpers import load_pretrained
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from timm.models.resnet import resnet26d, resnet50d
from timm.models.registry import register_model

import pdb
from typing import Union
import copy
import torch.nn.functional as F


def _cfg(url='', **kwargs):
    return {
        'url': url,
        'num_classes': 1000, 'input_size': (3, 224, 224), 'pool_size': None,
        'crop_pct': .9, 'interpolation': 'bicubic',
        'mean': IMAGENET_DEFAULT_MEAN, 'std': IMAGENET_DEFAULT_STD,
        'first_conv': 'patch_embed.proj', 'classifier': 'head',
        **kwargs
    }


default_cfgs = {
    # patch models
    'vit_small_patch16_224': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/vit_small_p16_224-15ec54c9.pth',
    ),
    'vit_base_patch16_224': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth',
        mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
    ),
    'vit_base_patch16_384': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_384-83fb41ba.pth',
        input_size=(3, 384, 384), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), crop_pct=1.0),
    'vit_base_patch32_384': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p32_384-830016f5.pth',
        input_size=(3, 384, 384), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), crop_pct=1.0),
    'vit_large_patch16_224': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_large_p16_224-4ee7a4dc.pth',
        mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    'vit_large_patch16_384': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_large_p16_384-b3be5167.pth',
        input_size=(3, 384, 384), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), crop_pct=1.0),
    'vit_large_patch32_384': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_large_p32_384-9b920ba8.pth',
        input_size=(3, 384, 384), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), crop_pct=1.0),
    'vit_huge_patch16_224': _cfg(),
    'vit_huge_patch32_384': _cfg(input_size=(3, 384, 384)),
    # hybrid models
    'vit_small_resnet26d_224': _cfg(),
    'vit_small_resnet50d_s3_224': _cfg(),
    'vit_base_resnet26d_224': _cfg(),
    'vit_base_resnet50d_224': _cfg(),
}


class BasicConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True,
                 bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU(inplace=True) if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class SpatialGate(nn.Module):
    """generation spatial attention mask"""

    def __init__(self, out_channels):
        super(SpatialGate, self).__init__()
        self.conv = nn.ConvTranspose2d(out_channels, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = self.conv(x)
        return torch.sigmoid(x)


"""
核心作用：
通过转置卷积（Deconvolution）将通道维度压缩为1
生成空间维度的注意力掩码（H×W）
使用sigmoid激活将输出限制在[0,1]范围
工作流程： 输入：[B, C, H, W] → 转置卷积 → [B, 1, H, W] → sigmoid → 空间注意力掩码[B, 1, H, W]
"""


class ChannelGate(nn.Module):
    """generation channel attention mask"""

    def __init__(self, out_channels):
        super(ChannelGate, self).__init__()
        self.conv1 = nn.Conv2d(out_channels, out_channels // 16, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(out_channels // 16, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = nn.AdaptiveAvgPool2d(output_size=1)(x)
        x = F.relu(self.conv1(x), inplace=True)
        x = torch.sigmoid(self.conv2(x))
        return x




class SpatialAttention(nn.Module):
    """可尺度空间注意力 (替换SpatialGate)"""

    def __init__(self, channel, scales=[3, 5, 7]):
        super().__init__()
        self.scales = scales

        # 多尺度卷积组 (输出通道数保持为1)
        self.conv_group = nn.ModuleList([
            nn.Conv2d(channel, 1, kernel_size=1)  # 每个分支输出1通道
            for _ in range(len(scales))
        ])

        # 共享融合卷积 (输入通道数=scale数量)
        self.fusion_conv = nn.Conv2d(len(scales), 1, kernel_size=3, padding=1)

        # 保证输出激活范围与原始SpatialGate一致
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, H, W = x.shape
        att_maps = []

        # 多尺度特征提取
        for s, conv in zip(self.scales, self.conv_group):
            # 自适应池化到不同尺度
            pooled = F.adaptive_avg_pool2d(x, (H // s, W // s))
            # 1x1卷积生成注意力
            att = conv(pooled)

            att = F.interpolate(att, (H, W), mode='bilinear', align_corners=False)
            att_maps.append(att)


        fused = torch.cat(att_maps, dim=1)  # [B, num_scales, H, W]
        output = self.fusion_conv(fused)  # [B, 1, H, W]
        return self.sigmoid(output)


class ChannelAttention(nn.Module):
    def __init__(self, channel, reductions=[4, 8, 16]):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channel, channel // r, 1, bias=False),
                nn.LayerNorm([channel // r, 1, 1]),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel // r, channel, 1, bias=False)
            ) for r in reductions
        ])
        self.fusion = nn.Conv2d(len(reductions) * channel, channel, 1)

    def forward(self, x):
        B, C, _, _ = x.shape
        branch_outs = [branch(x) for branch in self.branches]
        fused = torch.cat(branch_outs, dim=1)  # [B, 3C, 1, 1]
        weights = torch.sigmoid(self.fusion(fused))  # [B, C, 1, 1]
        return weights


class SimpleFPA(nn.Module):
    def __init__(self, in_planes, out_planes):
        """
        Feature Pyramid Attention
        :type channels: int
        """
        super(SimpleFPA, self).__init__()
        self.channels_cond = in_planes
        # Master branch
        self.conv_master = BasicConv(in_planes, out_planes, kernel_size=1, stride=1)
        # Global pooling branch
        self.conv_gpb = BasicConv(in_planes, out_planes, kernel_size=1, stride=1)

    def forward(self, x):
        """
        :param x: Shape: [b, 2048, h, w]
        :return: out: Feature maps. Shape: [b, 2048, h, w]
        """
        # Master branch
        x_master = self.conv_master(x)
        # Global pooling branch
        x_gpb = nn.AvgPool2d(x.shape[2:])(x).view(x.shape[0], self.channels_cond, 1, 1)
        x_gpb = self.conv_gpb(x_gpb)
        out = x_master + x_gpb
        return out


class PyramidFeatures(nn.Module):
    """Feature pyramid module with top-down feature pathway"""

    def __init__(self, B3_size, B4_size, B5_size, feature_size=256):
        super(PyramidFeatures, self).__init__()

        self.P5_1 = SimpleFPA(B5_size, feature_size)
        self.P5_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)

        self.P4_1 = nn.Conv2d(B4_size, feature_size, kernel_size=1, stride=1, padding=0)
        self.P4_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)

        self.P3_1 = nn.Conv2d(B3_size, feature_size, kernel_size=1, stride=1, padding=0)
        self.P3_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)

    def forward(self, inputs):
        B3, B4, B5 = inputs

        P5_x = self.P5_1(B5)
        P5_upsampled_x = F.interpolate(P5_x, scale_factor=2)
        P5_x = self.P5_2(P5_x)

        P4_x = self.P4_1(B4)
        P4_x = P5_upsampled_x + P4_x
        P4_upsampled_x = F.interpolate(P4_x, scale_factor=2)
        P4_x = self.P4_2(P4_x)

        P3_x = self.P3_1(B3)
        P3_x = P3_x + P4_upsampled_x
        P3_x = self.P3_2(P3_x)

        return [P3_x, P4_x, P5_x]


"""class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.se = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_result = self.maxpool(x)
        avg_result = self.avgpool(x)
        max_out = self.se(max_result)
        avg_out = self.se(avg_result)
        output = self.sigmoid(max_out + avg_out)
        return output


class SpatialAttention(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=3, stride=1, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_result, _ = torch.max(x, dim=1, keepdim=True)
        avg_result = torch.mean(x, dim=1, keepdim=True)
        result = torch.cat([max_result, avg_result], 1)
        output = self.conv(result)
        output = self.sigmoid(output)
        return output

"""

class BiFPN(nn.Module):
    """标准BiFPN实现（与BiFPNAttentions路线一致）"""

    def __init__(self, B3_size, B4_size, B5_size, feature_size=256):
        super().__init__()
        self.feature_size = feature_size

        # ===== 基础卷积层 =====
        # P5分支
        self.P5_conv1 = nn.Conv2d(B5_size, feature_size, 1)
        self.P5_conv2 = nn.Conv2d(feature_size, feature_size, 3, padding=1)

        # P4分支
        self.P4_conv1 = nn.Conv2d(B4_size, feature_size, 1)
        self.P4_conv2 = nn.Conv2d(feature_size, feature_size, 3, padding=1)

        # P3分支
        self.P3_conv1 = nn.Conv2d(B3_size, feature_size, 1)
        self.P3_conv2 = nn.Conv2d(feature_size, feature_size, 3, padding=1)

        # ===== 上/下采样层 =====
        self.P5_upsample = nn.ConvTranspose2d(feature_size, feature_size, 2, stride=2)
        self.P4_upsample = nn.ConvTranspose2d(feature_size, feature_size, 2, stride=2)
        self.P3_downsample = nn.MaxPool2d(3, stride=2, padding=1)
        self.P4_downsample = nn.MaxPool2d(3, stride=2, padding=1)

        # ===== 通道调整层（解决通道不匹配问题）=====
        self.B5_conv = nn.Conv2d(B5_size, feature_size, 1)

        # ===== 可学习权重（与BiFPNAttentions一致） =====
        # 自顶向下权重（2个参数）
        self.w_top = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        # 自底向上权重（3个参数）
        self.w_bottom = nn.Parameter(torch.ones(3, dtype=torch.float32), requires_grad=True)
        self.epsilon = 1e-4

    def safe_normalize(self, weights):
        """稳定的权重归一化：ReLU约束非负 + 除法保护"""
        weights = F.relu(weights)
        return weights / (weights.sum() + self.epsilon)

    def forward(self, inputs):
        B3, B4, B5 = inputs

        # ===== 自顶向下路径 =====
        # P5处理
        P5_processed = F.relu(self.P5_conv1(B5))
        P5_up = self.P5_upsample(P5_processed)  # 上采样到P4尺寸

        # P4融合（2个输入）
        P4_processed = F.relu(self.P4_conv1(B4))
        w = self.w_top / (self.w_top.sum() + self.epsilon)
        P4_fused = w[0] * P4_processed + w[1] * P5_up
        P4_fused = F.relu(P4_fused)

        # P4上采样到P3尺寸
        P4_up = self.P4_upsample(P4_fused)

        # P3融合（2个输入）
        P3_processed = F.relu(self.P3_conv1(B3))
        w = self.w_top / (self.w_top.sum() + self.epsilon)
        P3_fused = w[0] * P3_processed + w[1] * P4_up
        P3_fused = F.relu(P3_fused)

        # ===== 自底向上路径 =====
        # P3下采样
        P3_down = self.P3_downsample(P3_fused)

        # P4融合（3个输入，与BiFPNAttentions一致）
        w = self.w_bottom / (self.w_bottom.sum() + self.epsilon)
        P4_refined = w[0] * P4_fused + w[1] * P3_down + w[2] * P4_processed
        P4_refined = F.relu(P4_refined)

        # P4下采样
        P4_down = self.P4_downsample(P4_refined)

        # P5融合（3个输入，与BiFPNAttentions一致）
        # 对原始B5进行1x1卷积使其通道数与其它特征一致
        B5_processed = F.relu(self.B5_conv(B5))
        w = self.w_bottom / (self.w_bottom.sum() + self.epsilon)
        P5_refined = w[0] * P5_processed + w[1] * P4_down + w[2] * B5_processed
        P5_refined = F.relu(P5_refined)

        return [P3_fused, P4_refined, P5_refined]




class PyramidAttentions(nn.Module):
    """Attention pyramid module with bottom-up attention pathway"""

    def __init__(self, channel_size=256):
        super(PyramidAttentions, self).__init__()

        # 替换为新的注意力模块
        self.A3_1 = SpatialAttention(channel_size, scales=[3, 5, 7])  # 多尺度空间注意力
        self.A3_2 = ChannelAttention(channel_size, reduction=16)  # 渐进通道注意力

        self.A4_1 = SpatialAttention(channel_size, scales=[3, 5, 7])
        self.A4_2 = ChannelAttention(channel_size, reduction=16)

        self.A5_1 = SpatialAttention(channel_size, scales=[3, 5, 7])
        self.A5_2 = ChannelAttention(channel_size, reduction=16)
        """
        self.A3_1 = SpatialGate(channel_size)
        self.A3_2 = ChannelGate(channel_size)

        self.A4_1 = SpatialGate(channel_size)
        self.A4_2 = ChannelGate(channel_size)

        self.A5_1 = SpatialGate(channel_size)
        self.A5_2 = ChannelGate(channel_size)
        """

    def forward(self, inputs):
        F3, F4, F5 = inputs

        A3_spatial = self.A3_1(F3)  # S1
        A3_channel = self.A3_2(F3)  # C1
        A3 = A3_spatial * F3 + A3_channel * F3

        A4_spatial = self.A4_1(F4)  # S2
        A4_channel = self.A4_2(F4)
        A4_channel = (A4_channel + A3_channel) / 2  # C2
        A4 = A4_spatial * F4 + A4_channel * F4

        A5_spatial = self.A5_1(F5)  # S3
        A5_channel = self.A5_2(F5)
        A5_channel = (A5_channel + A4_channel) / 2  # C3
        A5 = A5_spatial * F5 + A5_channel * F5

        return [A3, A4, A5]


class BiFPNAttentions(nn.Module):
    """Attention pyramid with BiFPN-style bidirectional fusion"""

    def __init__(self, channel_size=256):
        super().__init__()
        self.channel_size = channel_size

        # 上采样模块
        self.upsample_p5 = nn.ConvTranspose2d(channel_size, channel_size, 2, stride=2)
        self.upsample_p4 = nn.ConvTranspose2d(channel_size, channel_size, 2, stride=2)

        # 下采样模块
        self.downsample_p3 = nn.MaxPool2d(3, stride=2, padding=1)
        self.downsample_p4 = nn.MaxPool2d(3, stride=2, padding=1)

        # 注意力模块
        self.spatial_gates = nn.ModuleDict({
            'P3': SpatialAttention(channel_size, scales=[3, 5, 7]),  # 添加多尺度参数
            'P4': SpatialAttention(channel_size, scales=[3, 5, 7]),
            'P5': SpatialAttention(channel_size, scales=[3, 5, 7])
        })
        self.channel_gates = nn.ModuleDict({
            'P3': ChannelAttention(channel_size),  # 保持与原始相同的压缩率
            'P4': ChannelAttention(channel_size),
            'P5': ChannelAttention(channel_size)
        })
        """
            'P3': SMSA(channel_size, scales=[3, 5, 7]),  # 添加多尺度参数
            'P4': SMSA(channel_size, scales=[3, 5, 7]),
            'P5': SMSA(channel_size, scales=[3, 5, 7])

            'P3': PCSA(channel_size),  # 保持与原始相同的压缩率
            'P4': PCSA(channel_size),
            'P5': PCSA(channel_size)
        """
        # 可学习权重参数
        self.w_top = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.w_bottom = nn.Parameter(torch.ones(3, dtype=torch.float32), requires_grad=True)
        self.epsilon = 1e-4

    def apply_attention(self, x, level):
        """应用空间+通道注意力"""
        spatial_att = self.spatial_gates[level](x)
        channel_att = self.channel_gates[level](x)
        return x * spatial_att + x * channel_att

    def forward(self, inputs):
        P3, P4, P5 = inputs

        # ===== 自顶向下路径 =====
        # P5处理
        P5_att = self.apply_attention(P5, 'P5')
        P5_up = self.upsample_p5(P5_att)  # 上采样到P4尺寸

        # P4融合
        P4_att = self.apply_attention(P4, 'P4')
        w = self.w_top / (self.w_top.sum() + self.epsilon)
        P4_fused = w[0] * P4_att + w[1] * P5_up
        P4_fused = F.relu(P4_fused)

        # P4上采样到P3尺寸
        P4_up = self.upsample_p4(P4_fused)

        # P3融合
        P3_att = self.apply_attention(P3, 'P3')
        w = self.w_top / (self.w_top.sum() + self.epsilon)
        P3_fused = w[0] * P3_att + w[1] * P4_up
        P3_fused = F.relu(P3_fused)

        # ===== 自底向上路径 =====
        # P3下采样
        P3_down = self.downsample_p3(P3_fused)

        # P4融合
        w = self.w_bottom / (self.w_bottom.sum() + self.epsilon)
        P4_refined = w[0] * P4_fused + w[1] * P3_down + w[2] * P4_att
        P4_refined = F.relu(P4_refined)

        # P4下采样
        P4_down = self.downsample_p4(P4_refined)

        # P5融合
        w = self.w_bottom / (self.w_bottom.sum() + self.epsilon)
        P5_refined = w[0] * P5_att + w[1] * P4_down + w[2] * P5
        P5_refined = F.relu(P5_refined)

        return [P3_fused, P4_refined, P5_refined]


class GCNCombiner(nn.Module):
    def __init__(self,
                 total_num_selects: int,
                 num_classes: int,
                 fpn_size: Union[int, None] = None):
        super(GCNCombiner, self).__init__()
        ### auto-proj
        self.fpn_size = fpn_size
        self.proj_size = fpn_size
        num_joints = total_num_selects // 32
        self.param_pool0 = nn.Linear(total_num_selects, num_joints)

        A = torch.eye(num_joints) / 100 + 1 / 100
        self.adj1 = nn.Parameter(copy.deepcopy(A))
        self.conv1 = nn.Conv1d(self.proj_size, self.proj_size, 1)
        self.batch_norm1 = nn.BatchNorm1d(self.proj_size)

        self.conv_q1 = nn.Conv1d(self.proj_size, self.proj_size // 4, 1)
        self.conv_k1 = nn.Conv1d(self.proj_size, self.proj_size // 4, 1)
        self.alpha1 = nn.Parameter(torch.zeros(1))

        ### merge information
        self.param_pool1 = nn.Linear(num_joints, 1)

        #### class predict
        self.dropout = nn.Dropout(p=0.1)
        self.classifier = nn.Linear(self.proj_size, num_classes)

        self.tanh = nn.Tanh()

    def forward(self, x):
        """
        """
        hs = []
        for name in x:
            if self.fpn_size is None:
                hs.append(getattr(self, "proj_" + name)(x[name]))
            else:
                hs.append(x[name])
        hs = torch.cat(hs, dim=1).transpose(1, 2).contiguous()  # B, S', C --> B, C, S

        hs = self.param_pool0(hs)
        ### adaptive adjacency
        q1 = self.conv_q1(hs).mean(1)
        k1 = self.conv_k1(hs).mean(1)
        A1 = self.tanh(q1.unsqueeze(-1) - k1.unsqueeze(1))
        A1 = self.adj1 + A1 * self.alpha1
        ### graph convolution
        hs = self.conv1(hs)
        hs = torch.matmul(hs, A1)
        hs = self.batch_norm1(hs)
        ### predict
        hs = self.param_pool1(hs)
        hs = self.dropout(hs)
        hs = hs.flatten(1)
        hs = self.classifier(hs)
        return hs


"""
GCNCombiner
输入特征x: Dict{"P3": [B,100,C], "P4": [B,50,C], "P5": [B,25,C]}
    │
    ├─特征拼接 → [B,175,C] → 转置为[B,C,175]
    │
    ├─自动投影 → [B,C,num_joints]（如175→5）
    │
    ├─计算自适应邻接矩阵A1
    │   ├─Q/K生成 → [B,C/4,num_joints]
    │   └─A1 = 基础邻接矩阵 + α·tanh(Q-K)
    │
    ├─图卷积 → [B,C,num_joints] × [num_joints,num_joints] → [B,C,num_joints]
    │
    ├─特征聚合 → [B,C,1] → 展平为[B,C]
    │
    └─分类预测 → [B,num_classes]
"""


class WeaklySelector(nn.Module):
    def __init__(self,
                 num_select: dict,
                 fpn_size: Union[int, None] = None):
        super(WeaklySelector, self).__init__()
        self.num_select = num_select
        self.fpn_size = fpn_size

    def forward(self, x, logits=None):
        selections = {}
        for name in x:
            if len(x[name].size()) == 4:
                B, C, H, W = x[name].size()
                x[name] = x[name].view(B, C, H * W).permute(0, 2, 1).contiguous()

            C = x[name].size(-1)

            probs = torch.softmax(logits[name], dim=-1)

            selections[name] = []
            preds_1 = []
            preds_0 = []
            num_select = self.num_select[name]

            for bi in range(logits[name].size(0)):  # 遍历batch中的每个样本
                max_ids, _ = torch.max(probs[bi], dim=-1)  # 获取当前样本的最大类别置信度
                confs, ranks = torch.sort(max_ids, descending=True)  # 按置信度降序排序
                sf = x[name][bi][ranks[:num_select]]  # 截取前num_select个特征# 选中特征 [num_select, C]
                nf = x[name][bi][ranks[num_select:]]  # 丢弃特征 [N-num_select, C]
                selections[name].append(sf)  # [num_selected, C]
                preds_1.append(logits[name][bi][ranks[:num_select]])  # 选中预测
                preds_0.append(logits[name][bi][ranks[num_select:]])  # 丢弃预测
            selections[name] = torch.stack(selections[name])
            preds_1 = torch.stack(preds_1)
            preds_0 = torch.stack(preds_0)
            logits["select_" + name] = preds_1
            logits["drop_" + name] = preds_0
        return selections


"""
输入特征图 P3: [B, 256, 56, 56] → 展平为[B, 3136, 256]
预测logits: [B, 3136, num_classes]
          │
          ├─计算每个位置的最大概率 → [B, 3136]
          │
          ├─降序排序 → 得到重要度排名
          │
          ├─截取前K个位置的特征 → [B, K, 256]
          │
          └─记录选中/丢弃的预测 → 用于后续损失计算
"""


class CMlp(nn.Module):
    # taken from https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class CBlock(nn.Module):
    # taken from https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.conv1 = nn.Conv2d(dim, dim, 1)
        self.conv2 = nn.Conv2d(dim, dim, 1)
        self.attn = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)

        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = CMlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, mask=None):
        if mask is not None:
            x = x + self.drop_path(self.conv2(self.attn(
                mask * self.conv1(self.norm1(x.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2).contiguous()))))
        else:
            x = x + self.drop_path(self.conv2(
                self.attn(self.conv1(self.norm1(x.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2).contiguous()))))
        x = x + self.drop_path(
            self.mlp(self.norm2(x.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2).contiguous()))
        return x


"""
CBlock
输入 x: [B, C, H, W]

→ LayerNorm([H,W,C]) → Conv1×1 → DepthwiseConv5×5 → Conv1×1 → DropPath → Add(x)

→ LayerNorm([H,W,C]) → Conv1×1 → GELU → Conv1×1 → DropPath → Add(x)

输出: [B, C, H, W]
"""


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1).contiguous()) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).contiguous().reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


"""
Attention
输入 [B, 196, 768]
    │
    ├─QKV线性投影─→ [B, 196, 2304] (768 * 3)
    │
    ├─分头处理────→ 3×[B, 12头, 196, 64] (768/12=64)
    │
    ├─注意力计算───→ [B, 12, 196, 196] (196×196注意力图)
    │
    ├─加权求和─────→ [B, 12, 196, 64] 
    │
    └─合并投影─────→ [B, 196, 768]
"""


class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)
        self.act = nn.GELU()

    def forward(self, x):
        B, C, H, W = x.shape
        # FIXME look at relaxing size constraints
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x)  # Step 1: 卷积切片 → 将图像转为 patch embeddings # [B, embed_dim, H/p, W/p]
        x = self.norm(x.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2).contiguous()  # Step 2: LayerNorm + 维度调整
        # [B, H/p, W/p, embed_dim
        return self.act(x)  # Step 3: 激活函数


"""
假设输入是 [1, 3, 224, 224]，使用默认参数：
patch_size = 16
embed_dim = 768
则输出为 [1, 768, 14, 14]，表示 196 个 (14×14) tokens，每个 token 的维度是 768。
"""


class HybridEmbed(nn.Module):
    """ CNN Feature Map Embedding
    Extract feature map from CNN, flatten, project to embedding dim.
    """

    def __init__(self, backbone, img_size=224, feature_size=None, in_chans=3, embed_dim=768):
        super().__init__()
        assert isinstance(backbone, nn.Module)
        img_size = to_2tuple(img_size)
        self.img_size = img_size
        self.backbone = backbone
        if feature_size is None:
            with torch.no_grad():
                # FIXME this is hacky, but most reliable way of determining the exact dim of the output feature
                # map for all networks, the feature metadata has reliable channel and stride info, but using
                # stride to calc feature dim requires info about padding of each stage that isn't captured.
                training = backbone.training
                if training:
                    backbone.eval()
                o = self.backbone(torch.zeros(1, in_chans, img_size[0], img_size[1]))[-1]
                feature_size = o.shape[-2:]
                feature_dim = o.shape[1]
                backbone.train(training)
        else:
            feature_size = to_2tuple(feature_size)
            feature_dim = self.backbone.feature_info.channels()[-1]
        self.num_patches = feature_size[0] * feature_size[1]
        self.proj = nn.Linear(feature_dim, embed_dim)

    def forward(self, x):
        x = self.backbone(x)[-1]  # 获取 CNN 最后一层的输出特征图
        x = x.flatten(2).transpose(1, 2).contiguous()  # [B, C, H, W] → [B, H*W, C]
        x = self.proj(x)  # 投影到 embedding 维度
        return x


"""
📊 示例：
假设使用 ResNet50 
输入 [1, 3, 224, 224]：
ResNet50 最后一层输出特征图 [1, 2048, 7, 7]
展平后变为 [1, 49, 2048]
经过线性层 [proj] 映射为 [1, 49, 768]，
作为 Transformer 输入
"""


class ConvViT(nn.Module):
    """ Vision Transformer with support for patch or hybrid CNN input stage
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., hybrid_backbone=None, norm_layer=nn.LayerNorm):
        super().__init__()
        self.num_classes = num_classes
        num_selects = {
            "layer1": 128,
            "layer2": 64,
            "layer3": 32
        }
        fpn_size = 256
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models

        self.selector = WeaklySelector(num_selects, fpn_size)
        total_num_selects = sum([num_selects[name] for name in num_selects])  # sum

        self.combiner = GCNCombiner(total_num_selects, num_classes, fpn_size)

        if hybrid_backbone is not None:
            self.patch_embed = HybridEmbed(
                hybrid_backbone, img_size=img_size, in_chans=in_chans, embed_dim=embed_dim)
        else:
            self.patch_embed1 = PatchEmbed(
                img_size=img_size[0], patch_size=patch_size[0], in_chans=in_chans, embed_dim=embed_dim[0])
            self.patch_embed2 = PatchEmbed(
                img_size=img_size[1], patch_size=patch_size[1], in_chans=embed_dim[0], embed_dim=embed_dim[1])
            self.patch_embed3 = PatchEmbed(
                img_size=img_size[2], patch_size=patch_size[2], in_chans=embed_dim[1], embed_dim=embed_dim[2])
        num_patches = self.patch_embed3.num_patches
        self.patch_embed4 = nn.Linear(embed_dim[2], embed_dim[2])
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim[2]))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depth))]  # stochastic depth decay rule
        self.blocks1 = nn.ModuleList([
            CBlock(
                dim=embed_dim[0], num_heads=num_heads, mlp_ratio=mlp_ratio[0], qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth[0])])
        self.blocks2 = nn.ModuleList([
            CBlock(
                dim=embed_dim[1], num_heads=num_heads, mlp_ratio=mlp_ratio[1], qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[depth[0] + i], norm_layer=norm_layer)
            for i in range(depth[1])])
        self.blocks3 = nn.ModuleList([
            Block(
                dim=embed_dim[2], num_heads=num_heads, mlp_ratio=mlp_ratio[2], qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[depth[0] + depth[1] + i], norm_layer=norm_layer)
            for i in range(depth[2])])

        self.fpn = BiFPN(embed_dim[0], embed_dim[1], embed_dim[2])
        self.apn = BiFPNAttentions(channel_size=256)
        self.build_fpn_classifier(fpn_size, num_classes)

        self.norm = norm_layer(embed_dim[-1])

        trunc_normal_(self.pos_embed, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}

    def get_classifier(self):
        return self.head

    def build_fpn_classifier(self, fpn_size: int, num_classes: int):
        """
        The results of our experiments show that linear classifier in this case may cause some problem.
        """
        names = ["layer1", 'layer2', "layer3"]
        for name in names:
            m = nn.Sequential(
                nn.Conv1d(fpn_size, fpn_size, 1),
                nn.BatchNorm1d(fpn_size),
                nn.ReLU(),
                nn.Conv1d(fpn_size, num_classes, 1)
            )
            self.add_module("fpn_classifier_" + name, m)
        """
        执行结果：
        创建三个子模块：
        self.fpn_classifier_layer1
        self.fpn_classifier_layer2
        self.fpn_classifier_layer3
        """

    def fpn_predict(self, x: dict, logits: dict):
        """
        x: [B, C, H, W] or [B, S, C]
           [B, C, H, W] --> [B, H*W, C]
        """
        # 遍历特征字典中的每个层级（如："layer1", "layer2", "layer3"
        for name in x:
            ### predict on each features point
            # 处理4D特征（标准卷积特征：[B, C, H, W]
            if len(x[name].size()) == 4:
                B, C, H, W = x[name].size()
                # 展平空间维度：[B, C, H, W] -> [B, C, H*W]
                logit = x[name].reshape(B, C, H * W)
            # 处理3D特征（已处理过的序列特征：[B, S, C]）
            elif len(x[name].size()) == 3:
                # 维度置换：[B, S, C] -> [B, C, S]
                logit = x[name].transpose(1, 2).contiguous()
            # 使用对应的层级分类器进行预测 # 示例：self.fpn_classifier_layer1
            logits[name] = getattr(self, "fpn_classifier_" + name)(logit)  # 执行该层分类器的前向计算
            """
            假设输入 x = {"layer1": [B, 256, 56, 56], "layer2": [B, 256, 28, 28], "layer3": [B, 256, 14, 14]}：
            build_fpn_classifier：
            为 layer1 创建 fpn_classifier_layer1，结构为 Conv1d(256→256) → BN → ReLU → Conv1d(256→num_classes)。
            fpn_predict：
            处理 "layer1"：
            展平为 [B, 256, 56*56=3136]。
            调用 fpn_classifier_layer1，输出 [B, num_classes, 3136]。      
            转置为 [B, 3136, num_classes]，存入 logits["layer1"]。
            类似处理其他层级，最终 logits 包含所有层级的预测结果。
            """
            # 将输出维度还原为：[B, S, num_classes]
            logits[name] = logits[name].transpose(1, 2).contiguous()  # transpose

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(self, x):
        B = x.shape[0]
        x = self.patch_embed1(x)
        x = self.pos_drop(x)
        for blk in self.blocks1:
            x = blk(x)
        for blk in self.blocks2:
            x = blk(x)
        x = self.patch_embed3(x)
        x = x.flatten(2).permute(0, 2, 1)
        x = x + self.pos_embed
        for blk in self.blocks3:
            x = blk(x)
        x = self.norm(x)
        return x.mean(1)

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x

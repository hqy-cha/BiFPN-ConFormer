# References:
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# DeiT: https://github.com/facebookresearch/deit
# MAE: https://github.com/facebookresearch/mae
# ConvMAE: https://github.com/Alpha-VL/ConvMAE
# --------------------------------------------------------

from functools import partial
import torch
import torch.nn as nn
import pdb
import vision_transformer


class ConvViT(vision_transformer.ConvViT):
    """ Vision Transformer with support for global average pooling
    """

    def __init__(self, global_pool=False, **kwargs):
        super(ConvViT, self).__init__(**kwargs)
        self.global_pool = global_pool
        if self.global_pool:
            norm_layer = kwargs['norm_layer']
            embed_dim = kwargs['embed_dim']
            self.fc_norm = norm_layer(embed_dim[-1])

            del self.norm  # remove the original norm

    """
        Input x: [B, 3, 224, 224]
       ↓ patch_embed1 (Conv) 若embed_dim=256 patch_size=4
x:             [B, 256, 56, 56]   ← E1
       ↓ blocks1 (CBlock ×2)
x:             [B, 256, 56, 56]
       ↓ patch_embed2 (Conv) 若embed_dim=384 patch_size=2
x:             [B, 384, 28, 28]
       ↓ blocks2 (CBlock ×2)
x:             [B, 384, 28, 28]
       ↓ patch_embed3 (Conv)  若embed_dim=768 patch_size=2
x:             [B, 768, 14, 14]
       ↓ flatten + permute
x:             [B, 196, 768]      ← [B, H*W, C]
       ↓ patch_embed4 (Linear)是一个 nn.Linear(embed_dim, embed_dim)，用于进一步处理。不改变张量形状，仍为 [B, 196, 768]
x:             [B, 196, 768]
       ↓ pos_embed
x:             [B, 196, 768]
       ↓ blocks3 (Transformer Block ×11)
x:             [B, 196, 768]
       ↓ permute + view
stage3_embed:  [B, 768, 14, 14]   ← E3
    """

    def forward_features(self, x):
        B = x.shape[0] # Stage 1: 浅层CNN特征提取
        x = self.patch_embed1(x)  # 通过卷积操作将输入分割为补丁，并对展平的补丁进行线性投影 # [B,3,224,224] → [B,256,56,56] (4x4卷积,patch_size=4
        x = self.pos_drop(x) # 位置编码的Dropout
        for blk in self.blocks1:  # cblock 2个CBlock处理 → 保持维度[B,256,56,56]
            x = blk(x)
        """
          class CBlock 结构：
     → LayerNorm → 1x1卷积 → 5x5深度卷积 → 1x1卷积 → 残差连接
     → LayerNorm → MLP（Conv2d实现） → 残差连接
        """
        stage1_embed = x   # E1: 浅层局部特征 (论文中的conv1特征)
        # Stage 2: 中层CNN特征
        x = self.patch_embed2(x) # 2x2卷积 → [B,384,28,28]
        for blk in self.blocks2:  # cblock # 2个CBlock → [B,384,28,28]
            x = blk(x)

        stage2_embed = x  # 论文中E2 # E2: 中层语义特征 (论文中的conv2特征)
        # Stage 3: Transformer特征
        x = self.patch_embed3(x)  # 卷积切片 # 2x2卷积 → [B,768,14,14]
        x = x.flatten(2).permute(0, 2, 1).contiguous() # [B,768,14,14] → [B,196,768]
        x = self.patch_embed4(x)  # 线性投影# 线性投影 → [B,196,768]
        x = x + self.pos_embed  # 加入位置编码 # 加入可学习位置编码

        for blk in self.blocks3:  # block实现transformer的Attention机制 # 11个Transformer Block → [B,196,768]
            x = blk(x)
        """
         class Block 结构：
        → LayerNorm → MultiHeadAttention → 残差连接
        → LayerNorm → MLP → 残差连接
        """
        # 特征重组
        stage3_embed = x.permute(0, 2, 1).view(-1, 768, 14, 14)  # 论文中E3# [B,768,14,14]

        features = (stage1_embed, stage2_embed, stage3_embed) # 三阶段特征

        return features

    def forward(self, x):
        features = self.forward_features(x)  # 生成三个特征E1,E2,E3
        xf = {}
        logits = {}
        feature1, feature2, feature3 = features
        # print("feature1.shape",feature1.shape)

        f3, f4, f5 = self.fpn([feature1, feature2, feature3])  # 三个特征融合形成特征金字塔包含三个特征F1,F2,F3
        a3, a4, a5 = self.apn([f3, f4, f5])  # 根据三个融合的特征在生成注意力金字塔
        xf["layer1"] = a3
        xf['layer2'] = a4
        xf['layer3'] = a5
        # 存放在xf字典中
        self.fpn_predict(xf, logits)  # 生成预测层
        selects = self.selector(xf, logits)
        comb_outs = self.combiner(selects)
        logits['comb_outs'] = comb_outs

        return logits


def convvit_base_patch16(**kwargs):
    model = ConvViT(
        img_size=[224, 56, 28], patch_size=[4, 2, 2], embed_dim=[256, 384, 768], depth=[2, 2, 11], num_heads=12,
        mlp_ratio=[4, 4, 4], qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model

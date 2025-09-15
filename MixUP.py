import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 放在所有import之前

import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import torch
import numpy as np
from PIL import Image
from timm.data.mixup import Mixup
import torchvision.transforms as T


def denormalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """将归一化后的张量转换为可显示的图像"""
    tensor = tensor.clone()
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor.permute(1, 2, 0).numpy()  # CHW -> HWC


def load_and_preprocess(image_path, img_size=224):
    """加载并预处理单张图像"""
    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    img = Image.open(image_path).convert('RGB')
    return transform(img)


def visualize_custom_mixup(image1_path, image2_path):
    # 加载两张图像
    img1 = load_and_preprocess(image1_path)
    img2 = load_and_preprocess(image2_path)

    # 创建假批次数据 (batch_size=2)
    images = torch.stack([img1, img2])
    labels = torch.LongTensor([0, 1])  # 假设两个不同类别

    # 初始化Mixup配置（调整参数以增强可视化效果）
    mixup_fn = Mixup(
        mixup_alpha=0.5,
        cutmix_alpha=0,
        cutmix_minmax=(0.3, 0.7),  # 限制切割区域比例
        prob=1.0,
        switch_prob=0,
        mode='batch',
        label_smoothing=0.0,
        num_classes=2
    )

    # 应用Mixup
    mixed_images, mixed_labels = mixup_fn(images, labels)

    # 创建可视化窗口
    plt.figure(figsize=(12, 6))

    # 显示原始图像1
    plt.subplot(1, 3, 1)
    orig_img1 = denormalize(images[0])
    plt.imshow(np.clip(orig_img1, 0, 1))
    plt.title(f'Original 1\nLabel: {labels[0].item()}')
    plt.axis('off')

    # 显示原始图像2
    plt.subplot(1, 3, 2)
    orig_img2 = denormalize(images[1])
    plt.imshow(np.clip(orig_img2, 0, 1))
    plt.title(f'Original 2\nLabel: {labels[1].item()}')
    plt.axis('off')

    # 处理混合结果
    if isinstance(mixed_labels, tuple):
        # CutMix情况
        lam = mixed_labels[0][0].item()
        mix_idx = mixed_labels[1][0].item()
    elif mixed_labels.dim() == 2:
        # Mixup情况（二维概率分布）
        lam = mixed_labels[0][0].item()  # 直接获取第一个样本的λ值
        mix_idx = 1  # 默认第二个样本作为混合源
    else:
        # 单维混合比例（特殊情况）
        lam = mixed_labels[0].item()
        mix_idx = 1

    # 显示混合结果（只取第一个结果）
    plt.subplot(1, 3, 3)
    mixed_img = denormalize(mixed_images[0])
    plt.imshow(np.clip(mixed_img, 0, 1))
    plt.title(f'Mixed Result\nλ={lam:.2f}')
    plt.axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    # 手动输入图片路径（替换为你的实际路径）
    image1_path = input("请输入第一张图片路径：").strip()
    image2_path = input("请输入第二张图片路径：").strip()

    # 示例路径（测试时可取消注释）
    # image1_path = "path/to/your/image1.jpg"
    # image2_path = "path/to/your/image2.jpg"

    visualize_custom_mixup(image1_path, image2_path)

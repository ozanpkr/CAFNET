import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class SEBlock(nn.Module):
    """
    Implements a Squeeze-and-Excitation (SE) block for channel-wise attention.

    The SE block performs:
    1. Squeeze: Global Average Pooling to gather spatial information into a channel descriptor.
    2. Excitation: Two fully-connected layers (or 1x1 convolutions) to learn channel-wise
       dependencies, followed by a sigmoid to generate channel weights.
    3. Scale: Element-wise multiplication of the input feature map with the learned weights.
    """

    def __init__(self, channels, reduction=16):
        """
        Initializes the SE Block.

        Args:
            channels (int): The number of input and output channels.
            reduction (int): The reduction ratio for the intermediate layer's channels.
        """
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Forward pass of the SE Block.

        Args:
            x (torch.Tensor): Input feature map.

        Returns:
            torch.Tensor: Feature map scaled by channel-wise attention weights.
        """
        return x * self.fc(x)


class ResNet18Attention(nn.Module):
    """
    ResNet-18 tabanlı model.
    layer2 ve layer3 çıkışlarına SE attention eklenmiştir.
    Ayrıca return_feats=True olduğunda ara seviye özellikleri döndürür.
    """

    def __init__(self, num_classes=10):
        super().__init__()

        resnet = models.resnet18(weights=None)

        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool
        )

        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3

        self.att2 = SEBlock(128)
        self.att3 = SEBlock(256)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)

        self.proj2 = nn.Linear(128, 64)
        self.proj3 = nn.Linear(256, 64)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)

        x2 = self.att2(self.layer2(x))
        x3 = self.att3(self.layer3(x2))

        out = self.avgpool(x3)
        out = torch.flatten(out, 1)
        logits = self.fc(out)

        feat2 = F.adaptive_avg_pool2d(x2, 1).flatten(1)
        feat3 = F.adaptive_avg_pool2d(x3, 1).flatten(1)
        feat2 = F.normalize(self.proj2(feat2), dim=1)
        feat3 = F.normalize(self.proj3(feat3), dim=1)

        return logits, feat2, feat3


class ResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        self.resnet = models.resnet18(weights=None)
        self.resnet.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        logits = self.resnet.forward(x)
        return logits, None, None


class MobileNetV3Attention(nn.Module):
    """
    MobileNetV3 + özgün SE ve ara katman projeksiyon yapısı.
    Layer2 ve Layer3 çıkışlarına SE attention yeniden uygulanır.
    Ayrıca return_feats=True olduğunda orta seviye temsilleri döndürür.
    """

    def __init__(self, num_classes=10, reduction=16):
        super().__init__()

        mobilenet = models.mobilenet_v3_small(weights=None)
        feat_dims = [24, 48, 576]

        self.stage1 = mobilenet.features[:4]
        self.stage2 = mobilenet.features[4:9]

        self.att2 = SEBlock(feat_dims[0], reduction)
        self.att3 = SEBlock(feat_dims[1], reduction)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(feat_dims[1], num_classes)

        self.proj2 = nn.Linear(feat_dims[0], 64)
        self.proj3 = nn.Linear(feat_dims[1], 64)

    def forward(self, x):
        x2 = self.stage1(x)
        x2 = self.att2(x2)

        x3 = self.stage2(x2)
        x3 = self.att3(x3)

        out = self.avgpool(x3)
        out = torch.flatten(out, 1)
        logits = self.fc(out)

        feat2 = F.adaptive_avg_pool2d(x2, 1).flatten(1)
        feat3 = F.adaptive_avg_pool2d(x3, 1).flatten(1)
        feat2 = F.normalize(self.proj2(feat2), dim=1)
        feat3 = F.normalize(self.proj3(feat3), dim=1)

        return logits, feat2, feat3


class MobileNetV3(nn.Module):

    def __init__(self, num_classes=10):
        super().__init__()
        self.mobilenet = models.mobilenet_v3_small(weights=None)
        self.mobilenet.classifier[3] = nn.Linear(1024, num_classes)

    def forward(self, x):
        logits = self.mobilenet.forward(x)
        return logits, None, None

"""Six-class defaults. Keep original module names for attention checkpoints."""

from torch import nn
from torch.nn import functional as F
from torchvision import models


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class ECA(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, 3, padding=1, bias=False)

    def forward(self, x):
        weights = self.conv(x.mean((2, 3)).unsqueeze(1)).sigmoid()
        return x * weights.transpose(1, 2).unsqueeze(-1)


class Compact(nn.Module):
    def __init__(self, widths, num_classes, attention, projections, reduction):
        super().__init__()
        a, b = widths
        block = {
            "none": lambda c: nn.Identity(),
            "se": lambda c: SEBlock(c, reduction),
            "eca": lambda c: ECA(),
        }[attention]
        self.att2, self.att3 = block(a), block(b)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(b, num_classes)
        self.proj2 = nn.Linear(a, 64) if projections else None
        self.proj3 = nn.Linear(b, 64) if projections else None

    def forward(self, x):
        early, late = self.features(x)
        pooled = self.avgpool(late).flatten(1)
        logits = self.fc(pooled)
        if self.proj2 is None:
            return logits, None, None
        return (
            logits,
            F.normalize(self.proj2(self.avgpool(early).flatten(1))),
            F.normalize(self.proj3(pooled)),
        )


class ResNet18Attention(Compact):
    def __init__(self, num_classes=6, reduction=16, attention="se", projections=True):
        net = models.resnet18(weights=None)
        super().__init__((128, 256), num_classes, attention, projections, reduction)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3

    def features(self, x):
        early = self.att2(self.layer2(self.layer1(self.stem(x))))
        return early, self.att3(self.layer3(early))


class MobileNetV3Attention(Compact):
    def __init__(self, num_classes=6, reduction=16, attention="se", projections=True):
        net = models.mobilenet_v3_small(weights=None)
        super().__init__((24, 48), num_classes, attention, projections, reduction)
        self.stage1, self.stage2 = net.features[:4], net.features[4:9]

    def features(self, x):
        early = self.att2(self.stage1(x))
        return early, self.att3(self.stage2(early))


class ResNet18(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.resnet = models.resnet18(weights=None, num_classes=num_classes)

    def forward(self, x):
        return self.resnet(x), None, None


class MobileNetV3(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.mobilenet = models.mobilenet_v3_small(
            weights=None, num_classes=num_classes
        )

    def forward(self, x):
        return self.mobilenet(x), None, None


LEGACY = ("resnet18", "mobilenet", "shuffle", "efficient")
HEAVY = (
    "cpubone_b2_bfrobust",
    "cpubone_b3",
    "convnextv2_tiny",
    "fastvit_sa24",
    "repvit_m2_3",
)
EDGE = (
    "cpubone_nano",
    "efficientvim_m1",
    "ghostnetv3_050",
    "repvit_m0_9",
    "fastvit_t8",
    "efficientvit_b0",
)
BACKBONES = LEGACY + HEAVY + EDGE
COMPACT = LEGACY[:2] + HEAVY
VARIANTS = ("full", "cut", "se", "con", "cafnet", "eca", "eca-con")


class StageCAFNET(Compact):
    """Keep the stem and first two or three stages. Gate the last two sequentially."""

    def __init__(self, net, classes, attention, projections, depth):
        if depth not in (2, 3):
            raise ValueError("depth must be 2 or 3")
        widths = [f["num_chs"] for f in net.feature_info[depth - 2 : depth]]
        super().__init__(widths, classes, attention, projections, 16)
        self.early = nn.Sequential(net.stem, *list(net.stages)[: depth - 1])
        self.late = net.stages[depth - 1]

    def features(self, x):
        early = self.att2(self.early(x))
        return early, self.att3(self.late(early))


def build(backbone, variant, classes=6, inference=False, depth=2):
    if backbone in HEAVY + EDGE:
        import timm

        net = timm.create_model(backbone, pretrained=False, num_classes=classes)
        if variant == "full":
            return net
    if variant == "full":
        factory = {
            "resnet18": ResNet18,
            "mobilenet": MobileNetV3,
            "shuffle": models.shufflenet_v2_x1_0,
            "efficient": models.efficientnet_b0,
        }
        return factory[backbone](num_classes=classes)
    if backbone not in COMPACT or variant not in VARIANTS:
        raise ValueError("This reference model only supports the full variant")
    factory = ResNet18Attention if backbone == "resnet18" else MobileNetV3Attention
    attention = (
        "eca"
        if variant.startswith("eca")
        else "se"
        if variant in ("se", "cafnet")
        else "none"
    )
    projections = not inference and variant in ("con", "cafnet", "eca-con")
    if backbone in HEAVY:
        return StageCAFNET(net, classes, attention, projections, depth)
    return factory(classes, attention=attention, projections=projections)

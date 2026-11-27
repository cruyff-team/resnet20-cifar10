"""CIFAR-10 ResNet of He et al. 2015, "Deep Residual Learning for Image Recognition", Sec. 4.2.
6n+2 layers: 3x3 conv(16) -> 3 stages x n basic blocks (16/32/64 filters, maps 32/16/8)
-> global average pool -> 10-way FC. Option A shortcuts (identity, zero-padded channels,
stride-2 subsampling). BN right after each conv, before ReLU (Sec. 3.4); second ReLU after
the addition (Sec. 3.1). He init [13] for weights."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.stride, self.pad = stride, cout - cin

    def shortcut(self, x):  # option A: identity, subsample by stride 2, zero-pad new channels
        if self.stride != 1:
            x = x[:, :, ::self.stride, ::self.stride]
        if self.pad:
            x = F.pad(x, (0, 0, 0, 0, 0, self.pad))
        return x

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(y + self.shortcut(x))


class CifarResNet(nn.Module):
    def __init__(self, n=3, num_classes=10):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(16)
        layers, cin = [], 16
        for i, c in enumerate([16, 32, 64]):
            for j in range(n):
                layers.append(Block(cin, c, 2 if (i > 0 and j == 0) else 1))
                cin = c
        self.blocks = nn.Sequential(*layers)
        self.fc = nn.Linear(64, num_classes)
        for m in self.modules():   # He et al. [13]: zero-mean Gaussian, std sqrt(2 / fan_in)
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)))
        x = self.blocks(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)   # softmax is folded into the cross-entropy loss

    def n_weighted_layers(self):
        return sum(isinstance(m, (nn.Conv2d, nn.Linear)) for m in self.modules())


def load_cifar(root):
    """Returns uint8 NCHW tensors (train 50k, test 10k) and int64 labels, via torchvision."""
    import torchvision
    tr = torchvision.datasets.CIFAR10(root, train=True, download=True)
    te = torchvision.datasets.CIFAR10(root, train=False, download=True)
    f = lambda d: torch.from_numpy(np.ascontiguousarray(d.data.transpose(0, 3, 1, 2)))
    return f(tr), torch.tensor(tr.targets), f(te), torch.tensor(te.targets)


def per_pixel_mean(x_train_u8):
    """Per-pixel mean (3x32x32) over all training images, in [0,1] units."""
    return x_train_u8.double().div(255).mean(0).float()


@torch.no_grad()
def evaluate(model, X, Y, bs=1000):
    """X already mean-subtracted float. Returns (mean CE loss, #misclassified). Single 32x32 view."""
    model.eval()
    loss, wrong = 0.0, 0
    for i in range(0, len(X), bs):
        out = model(X[i:i + bs])
        loss += F.cross_entropy(out, Y[i:i + bs], reduction="sum").item()
        wrong += (out.argmax(1) != Y[i:i + bs]).sum().item()
    return loss / len(X), wrong

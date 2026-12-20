"""EEGNet-8,2 (Lawhern et al. 2018), SPEC section 3."""
import torch
import torch.nn as nn


class EEGNet(nn.Module):
    def __init__(self, n_ch=64, n_times=480, n_classes=2, F1=8, D=2, F2=16, k1=64, k2=16, p=0.25):
        super().__init__()
        self.pad1 = nn.ZeroPad2d((k1 // 2 - 1, k1 // 2, 0, 0))
        self.conv1 = nn.Conv2d(1, F1, (1, k1), bias=False)            # temporal filters (learned band-pass)
        self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise = nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False)  # spatial filters
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4)); self.drop1 = nn.Dropout(p)
        self.pad2 = nn.ZeroPad2d((k2 // 2 - 1, k2 // 2, 0, 0))
        self.sep_depth = nn.Conv2d(F1 * D, F1 * D, (1, k2), groups=F1 * D, bias=False)
        self.sep_point = nn.Conv2d(F1 * D, F2, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8)); self.drop2 = nn.Dropout(p)
        self.act = nn.ELU()
        self.classifier = nn.Linear(F2 * (n_times // 32), n_classes)   # 16*15 = 240 -> 2

    def forward(self, x):
        x = self.bn1(self.conv1(self.pad1(x)))
        x = self.drop1(self.pool1(self.act(self.bn2(self.depthwise(x)))))
        x = self.sep_point(self.sep_depth(self.pad2(x)))
        x = self.drop2(self.pool2(self.act(self.bn3(x))))
        return self.classifier(torch.flatten(x, 1))                    # logits


def apply_max_norm(model):
    with torch.no_grad():
        model.depthwise.weight.copy_(torch.renorm(model.depthwise.weight, p=2, dim=0, maxnorm=1.0))
        model.classifier.weight.copy_(torch.renorm(model.classifier.weight, p=2, dim=0, maxnorm=0.25))

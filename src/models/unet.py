import torch
import torch.nn as nn
import torch.nn.functional as F

class UNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=3):
        super(UNet, self).__init__()
        self.encoder1 = self.contract_block(in_channels, 64)
        self.encoder2 = self.contract_block(64, 128)
        self.encoder3 = self.contract_block(128, 256)
        self.middle = self.contract_block(256, 512)
        self.decoder3 = self.expand_block(512, 256)
        self.decoder2 = self.expand_block(256, 128)
        self.decoder1 = self.expand_block(128, 64)
        self.final = nn.Conv2d(64, out_channels, kernel_size=1)

    def contract_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(out_channels),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(out_channels),
            nn.MaxPool2d(2)
        )

    def expand_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(out_channels),
            nn.ConvTranspose2d(out_channels, out_channels, kernel_size=2, stride=2)
        )

    def forward(self, x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        m = self.middle(e3)
        d3 = self.decoder3(m) + e3
        d2 = self.decoder2(d3) + e2
        d1 = self.decoder1(d2) + e1
        out = self.final(d1)
        out = F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=False)
        return out
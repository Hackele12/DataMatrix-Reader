# Copyright (c) 2026 Alexandros Kremidas
"""
unet_binarizer.py — Kompaktes U-Net zur KI-gestützten Binarisierung von verwaschenen DataMatrix-Codes.

Architektur:
  - Encoder: 3 Stufen (1→16→32→64) mit Conv+BN+ReLU + MaxPool
  - Bottleneck: 64→64
  - Decoder: 3 Stufen (64→32→16→1) mit ConvTranspose + Skip-Connections
  - ~200K Parameter, <1MB ONNX
  
Input:  Graustufenbild (1, 128, 128) — DMX-Crop von YOLO
Output: Binärbild (1, 128, 128) — saubere schwarz/weiß Module

Inferenz:
  - CPU (ONNX Runtime): ~8-12ms
  - GPU (CUDA): <1ms
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Doppelter Convolution-Block: Conv → BN → ReLU → Conv → BN → ReLU."""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.block(x)


class MicroUNet(nn.Module):
    """
    Kompaktes U-Net für DataMatrix-Binarisierung.
    
    Speziell designed für:
    - Sehr kleine Eingabe (128×128) → DataMatrix-Codes sind typischerweise 100-200px
    - Binäre Ausgabe (schwarz/weiß) → Sigmoid-Aktivierung
    - Ätz-Rausch-Unterdrückung → Skip-Connections bewahren Kanten
    
    Parameter-Budget: ~200K (vs. Standard U-Net ~31M)
    """
    
    def __init__(self, in_channels: int = 1, out_channels: int = 1):
        super().__init__()
        
        # --- Encoder ---
        self.enc1 = ConvBlock(in_channels, 16)   # 128×128 → 16×128×128
        self.pool1 = nn.MaxPool2d(2)              # → 16×64×64
        
        self.enc2 = ConvBlock(16, 32)             # → 32×64×64
        self.pool2 = nn.MaxPool2d(2)              # → 32×32×32
        
        self.enc3 = ConvBlock(32, 64)             # → 64×32×32
        self.pool3 = nn.MaxPool2d(2)              # → 64×16×16
        
        # --- Bottleneck ---
        self.bottleneck = ConvBlock(64, 64)       # → 64×16×16
        
        # --- Decoder ---
        self.up3 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)  # → 64×32×32
        self.dec3 = ConvBlock(128, 32)            # 64+64=128 → 32×32×32 (Skip)
        
        self.up2 = nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2)  # → 32×64×64
        self.dec2 = ConvBlock(64, 16)             # 32+32=64 → 16×64×64 (Skip)
        
        self.up1 = nn.ConvTranspose2d(16, 16, kernel_size=2, stride=2)  # → 16×128×128
        self.dec1 = ConvBlock(32, 16)             # 16+16=32 → 16×128×128 (Skip)
        
        # --- Output ---
        self.out_conv = nn.Conv2d(16, out_channels, kernel_size=1)
        # Sigmoid wird im Training via BCEWithLogitsLoss angewendet,
        # bei der Inferenz explizit.
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        
        # Bottleneck
        b = self.bottleneck(self.pool3(e3))
        
        # Decoder mit Skip-Connections
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        
        return self.out_conv(d1)
    
    def predict(self, x):
        """Inferenz mit Sigmoid-Aktivierung (gibt Wahrscheinlichkeiten 0-1 zurück)."""
        with torch.no_grad():
            logits = self.forward(x)
            return torch.sigmoid(logits)
    
    def count_parameters(self) -> int:
        """Zählt die trainierbaren Parameter."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model() -> MicroUNet:
    """Erstellt ein neues MicroUNet-Modell mit Gewichts-Initialisierung."""
    model = MicroUNet(in_channels=1, out_channels=1)
    
    # Kaiming-Initialisierung für Conv-Schichten
    for m in model.modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    
    return model


if __name__ == "__main__":
    # Kurzer Selbsttest
    model = create_model()
    print(f"MicroUNet Parameter: {model.count_parameters():,}")
    
    # Test-Inferenz
    dummy_input = torch.randn(1, 1, 128, 128)
    output = model.predict(dummy_input)
    print(f"Input:  {dummy_input.shape}")
    print(f"Output: {output.shape}")
    print(f"Output Range: [{output.min():.4f}, {output.max():.4f}]")

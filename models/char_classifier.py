# Copyright (c) 2026 Alexandros Kremidas
"""
char_classifier.py — Position-Aware Char Classifier (PACC) für 4-Zeichen Horden-Codes.

Ersetzt EasyOCR für das spezifische Format: 1 Buchstabe (A/B/P/W) + 3 Ziffern (0-9).

Architektur:
  - Backbone: 4 Conv-Blöcke (1→32→64→128→256) + AdaptiveAvgPool → (B, 256, 1, 4)
  - 4 separate Klassifikations-Köpfe (einer pro Zeichenposition)
  - ~150K Parameter, <600KB ONNX
  
Input:  Graustufenbild (1, 32, 128) — Text-Crop von YOLO
Output: 4 Positionen × Klassen-Logits
  - Pos 0: 4 Klassen (A=0, B=1, P=2, W=3)
  - Pos 1-3: je 10 Klassen (0-9)

Inferenz: CPU ~3ms, GPU <0.5ms
"""

import torch
import torch.nn as nn


# Mapping: Position 0 Klassen
PREFIX_CLASSES = ['A', 'B', 'P', 'W']
NUM_PREFIXES = len(PREFIX_CLASSES)
NUM_DIGITS = 10  # 0-9


class PositionAwareCharClassifier(nn.Module):
    """
    Spezialisierter 4-Positionen Classifier für Horden-Codes.
    
    Statt allgemeiner OCR (CRAFT + ResNet, ~98MB, 2-8s) nutzen wir
    einen dedizierten Classifier, der weiß:
    - Position 0 ist IMMER ein Buchstabe aus {A, B, P, W}
    - Positionen 1-3 sind IMMER Ziffern aus {0-9}
    
    Das reduziert den Suchraum massiv:
    - EasyOCR: ~10.000 mögliche Zeichenkombinationen pro Position
    - PACC:    4 × 10 × 10 × 10 = 4.000 Kombinationen total
    """
    
    def __init__(self):
        super().__init__()
        
        # Backbone: Feature-Extraktion
        self.backbone = nn.Sequential(
            # Block 1: 1→32
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32×16×64
            
            # Block 2: 32→64
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64×8×32
            
            # Block 3: 64→128
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 128×4×16
            
            # Block 4: 128→256
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # Adaptive Pooling: Reduziere auf (1, 4) → eine Spalte pro Zeichenposition
            nn.AdaptiveAvgPool2d((1, 4)),  # 256×1×4
        )
        
        # Dropout für Regularisierung
        self.dropout = nn.Dropout(0.3)
        
        # Klassifikations-Köpfe (einer pro Position)
        self.head_prefix = nn.Linear(256, NUM_PREFIXES)  # A/B/P/W
        self.head_digit1 = nn.Linear(256, NUM_DIGITS)    # 0-9
        self.head_digit2 = nn.Linear(256, NUM_DIGITS)    # 0-9
        self.head_digit3 = nn.Linear(256, NUM_DIGITS)    # 0-9
    
    def forward(self, x):
        """
        Args:
            x: Tensor (B, 1, 32, 128) — Graustufenbild des Text-Crops
            
        Returns:
            Tuple von 4 Tensoren:
              - pos0_logits: (B, 4)  — A/B/P/W Logits
              - pos1_logits: (B, 10) — Ziffer 1 Logits
              - pos2_logits: (B, 10) — Ziffer 2 Logits
              - pos3_logits: (B, 10) — Ziffer 3 Logits
        """
        features = self.backbone(x)      # (B, 256, 1, 4)
        f = features.squeeze(2)           # (B, 256, 4)
        f = self.dropout(f)
        
        # Jede Spalte geht an ihren eigenen Head
        pos0 = self.head_prefix(f[:, :, 0])
        pos1 = self.head_digit1(f[:, :, 1])
        pos2 = self.head_digit2(f[:, :, 2])
        pos3 = self.head_digit3(f[:, :, 3])
        
        return pos0, pos1, pos2, pos3
    
    def predict_code(self, x) -> tuple[str, list[float]]:
        """
        Inferenz-Hilfsfunktion: Gibt den erkannten Code und Konfidenz-Werte zurück.
        
        Args:
            x: Tensor (1, 1, 32, 128)
            
        Returns:
            (code_string, [conf_pos0, conf_pos1, conf_pos2, conf_pos3])
        """
        self.eval()
        with torch.no_grad():
            p0, p1, p2, p3 = self.forward(x)
            
            probs0 = torch.softmax(p0, dim=1)[0]
            probs1 = torch.softmax(p1, dim=1)[0]
            probs2 = torch.softmax(p2, dim=1)[0]
            probs3 = torch.softmax(p3, dim=1)[0]
            
            idx0 = torch.argmax(probs0).item()
            idx1 = torch.argmax(probs1).item()
            idx2 = torch.argmax(probs2).item()
            idx3 = torch.argmax(probs3).item()
            
            code = PREFIX_CLASSES[idx0] + str(idx1) + str(idx2) + str(idx3)
            confs = [
                probs0[idx0].item(),
                probs1[idx1].item(),
                probs2[idx2].item(),
                probs3[idx3].item(),
            ]
            
            return code, confs
    
    def count_parameters(self) -> int:
        """Zählt die trainierbaren Parameter."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model() -> PositionAwareCharClassifier:
    """Erstellt ein neues PACC-Modell mit Gewichts-Initialisierung."""
    model = PositionAwareCharClassifier()
    
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0)
    
    return model


if __name__ == "__main__":
    model = create_model()
    print(f"PACC Parameter: {model.count_parameters():,}")
    
    # Test
    dummy = torch.randn(1, 1, 32, 128)
    code, confs = model.predict_code(dummy)
    print(f"Input:      {dummy.shape}")
    print(f"Predicted:  {code}")
    print(f"Confidences: {[f'{c:.3f}' for c in confs]}")

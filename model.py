"""
model.py
--------
Chess move rating predictor.

v3: Dropout reduced from 0.5/0.4 → 0.35/0.25 in head,
    conv dropout reduced from 0.2 → 0.1.
    Previous run showed no overfitting so regularization was too strong.
"""

import torch
import torch.nn as nn
from config import NUM_CLASSES, BOARD_PLANES


class _ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, pad=1, dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel, padding=pad, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class BoardEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            _ConvBnRelu(BOARD_PLANES, 64,  dropout=0.05),
            _ConvBnRelu(64,          128,  dropout=0.1),
            _ConvBnRelu(128,         128,  dropout=0.1),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pool(x)
        return x.flatten(1)


class ChessRatingNet(nn.Module):
    SCALAR_DIM = 12

    def __init__(self):
        super().__init__()
        self.board_enc = BoardEncoder()

        self.scalar_enc = nn.Sequential(
            nn.Linear(self.SCALAR_DIM, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )

        # 128 + 128 + 64 = 320
        self.head = nn.Sequential(
            nn.Linear(320, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, board_a, board_b, scalars):
        enc_a = self.board_enc(board_a)
        enc_b = self.board_enc(board_b)
        enc_s = self.scalar_enc(scalars)
        x = torch.cat([enc_a, enc_b, enc_s], dim=1)
        return self.head(x)


def build_model() -> ChessRatingNet:
    return ChessRatingNet()


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)




#python train_model.py --epochs 60 --lr 1e-4 --batch-size 1024 --workers 2 --patience 10
#python train_model.py --epochs 60 --lr 1e-4 --batch-size 1024 --workers 2 --patience 10
import torch.nn as nn
from .data import N_FEATURES, CLASSES


class CNNBiLSTM(nn.Module):
    def __init__(self, n_features=N_FEATURES, n_classes=len(CLASSES), conv_ch=32, hidden=64):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, conv_ch, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(conv_ch, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):                       # x: (B, F)
        z = self.conv(x.unsqueeze(1))           # (B, C, F//2)
        out, _ = self.lstm(z.permute(0, 2, 1))  # (B, F//2, 2H)
        return self.fc(self.drop(out[:, -1, :]))

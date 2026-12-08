import torch
import torch.nn as nn
class CNNBiLSTM(nn.Module):
    def __init__(self, n_mels=80, num_classes=31, hidden_size=128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2))
        )
        self.bilstm = nn.LSTM(
            input_size=64 * (n_mels // 4),
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        x=self.cnn(x)
        x = x.permute(0, 3, 1, 2)
        x = x.reshape(x.size(0), x.size(1), -1)
        x, _ = self.bilstm(x)
        x = self.fc(x)
        
        return x

if __name__ == "__main__":
    model = CNNBiLSTM()
    x = torch.randn(1, 1, 80, 343)
    cikti = model(x)
    print(cikti.shape)
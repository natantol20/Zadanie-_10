import torch
from torch import nn

class MLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.layers(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 10)
        )

    def forward(self, x):
        return self.layers(x)
    
class CNN_Dropout(nn.Module):
    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(64 * 7 * 7, 10)
        )

    def forward(self, x):
        return self.layers(x)
if __name__ == "__main__":
    x = torch.rand(64, 1, 28, 28)

    for model in [MLP(), CNN(), CNN_Dropout()]:
        output = model(x)
        parameters = sum(p.numel() for p in model.parameters())

        print("Model:", model.__class__.__name__)
        print("Rozmer výstupu:", output.shape)
        print("Počet parametrov:", parameters)
        print()
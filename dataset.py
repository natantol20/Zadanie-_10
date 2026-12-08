import torch
from torchvision import datasets, transforms

transform = transforms.ToTensor()

train_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)

print("Trénovacie obrázky:", len(train_data))
print("Testovacie obrázky:", len(test_data))

import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for i in range(10):
    index = (train_data.targets == i).nonzero()[0].item()
    image, label = train_data[index]

    axes[i // 5, i % 5].imshow(image.squeeze(), cmap="gray")
    axes[i // 5, i % 5].set_title(train_data.classes[label])
    axes[i // 5, i % 5].axis("off")

plt.tight_layout()

image, label = train_data[0]

print("Rozmer obrázka:", image.shape)
print("Minimálna hodnota pixela:", image.min().item())
print("Maximálna hodnota pixela:", image.max().item())

for i in range(10):
    count = (train_data.targets == i).sum().item()
    print(train_data.classes[i], ":", count)

if __name__ == "__main__":
    plt.show()

from torch.utils.data import random_split

train_dataset, val_dataset = random_split(
    train_data,
    [50000, 10000],
    generator=torch.Generator().manual_seed(42)
)

print("Tréning:", len(train_dataset))
print("Validácia:", len(val_dataset))
print("Testovanie:", len(test_data))


from torch.utils.data import DataLoader

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False
)

test_loader = DataLoader(
    test_data,
    batch_size=64,
    shuffle=False
)

images, labels = next(iter(train_loader))

print("Rozmer dávky obrázkov:", images.shape)
print("Rozmer dávky označení:", labels.shape)
print("Počet trénovacích dávok:", len(train_loader))
import torch
from torch import nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import csv

from dataset import train_dataset, val_loader
from models import MLP, CNN, CNN_Dropout

plt.close("all")

criterion = nn.CrossEntropyLoss()

def evaluate(model, loader):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    average_loss = total_loss / total
    accuracy = 100 * correct / total

    return average_loss, accuracy

def train_model(model_class, name, epochs=15):

    torch.manual_seed(42)

    model = model_class()

    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(42)
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    best_val_loss = float("inf")
    best_epoch = 0

    for epoch in range(epochs):

        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / total
        train_accuracy = 100 * correct / total

        val_loss, val_accuracy = evaluate(model, val_loader)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accuracies.append(train_accuracy)
        val_accuracies.append(val_accuracy)

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch + 1

            torch.save(model.state_dict(), f"checkpoints/{name}_best.pth")

        print(f"{name} - Epoch {epoch + 1}/{epochs}")
        print(f"Training loss: {train_loss:.4f}")
        print(f"Validation loss: {val_loss:.4f}")
        print(f"Training accuracy: {train_accuracy:.2f} %")
        print(f"Validation accuracy: {val_accuracy:.2f} %")
        print()

    print("Najlepšia epocha:", best_epoch)
    print("Najnižšia validačná chyba:", best_val_loss)

    with open(f"results/metrics/{name}_history.csv", "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Epoch", "Training loss", "Validation loss",
            "Training accuracy", "Validation accuracy"
        ])

        for i in range(epochs):
            writer.writerow([
                i + 1, train_losses[i], val_losses[i],
                train_accuracies[i], val_accuracies[i]
            ])

    plot_results(
        name, epochs, train_losses, val_losses,
        train_accuracies, val_accuracies
    )

    return model

def plot_results(name, epochs, train_losses, val_losses,
                 train_accuracies, val_accuracies):

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    x = range(1, epochs + 1)

    axes[0].plot(x, train_losses, label="Training")
    axes[0].plot(x, val_losses, label="Validation")
    axes[0].set_title(f"{name} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid()

    axes[1].plot(x, train_accuracies, label="Training")
    axes[1].plot(x, val_accuracies, label="Validation")
    axes[1].set_title(f"{name} - Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy [%]")
    axes[1].legend()
    axes[1].grid()

    plt.tight_layout()

    fig.savefig(f"results/plots/{name}_learning_curves.png", dpi=300)

    plt.close(fig)

if __name__ == "__main__":

    train_model(MLP, "MLP", 15)
    train_model(CNN, "CNN", 15)
    train_model(CNN_Dropout, "CNN_Dropout", 15)
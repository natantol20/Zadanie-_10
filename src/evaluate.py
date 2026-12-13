from os import name

import torch
import matplotlib.pyplot as plt
import csv

from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import ConfusionMatrixDisplay

from dataset import test_loader, test_data
from models import MLP, CNN, CNN_Dropout

plt.close("all")

def show_errors(name, all_labels, all_predictions):

    pairs = [
        (6, 0),
        (0, 6),
        (4, 2),
        (6, 2),
        (6, 4),
        (9, 7)
    ]

    indices = []

    for true_class, predicted_class in pairs:

        matches = [
            i for i in range(len(all_labels))
            if all_labels[i] == true_class
            and all_predictions[i] == predicted_class
        ]

        indices.extend(matches[:2])

    fig, axes = plt.subplots(3, 4, figsize=(13, 9))

    for ax in axes.flat:
        ax.axis("off")

    for ax, index in zip(axes.flat, indices):

        image, label = test_data[index]

        ax.imshow(image.squeeze(), cmap="gray")

        true_name = test_data.classes[label]
        predicted_name = test_data.classes[all_predictions[index]]

        ax.set_title(
            f"True: {true_name}\nPred: {predicted_name}",
            color="red",
            fontsize=10
        )

    fig.suptitle(f"{name} - Misclassified images")

    plt.tight_layout()

    fig.savefig(f"results/plots/{name}_errors.png", dpi=300)

    plt.close(fig)

def test_model(model_class, name):

    model = model_class()

    model.load_state_dict(
        torch.load(f"checkpoints/{name}_best.pth", weights_only=True)
    )

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.tolist())
            all_labels.extend(labels.tolist())

    accuracy = accuracy_score(all_labels, all_predictions)
    macro_f1 = f1_score(all_labels, all_predictions, average="macro")

    parameters = sum(p.numel() for p in model.parameters())

    print("Model:", name)
    print(f"Test accuracy: {accuracy * 100:.2f} %")
    print(f"Macro F1: {macro_f1:.4f}")
    print("Počet parametrov:", parameters)
    print()

    fig, ax = plt.subplots(figsize=(10, 8))

    ConfusionMatrixDisplay.from_predictions(
        all_labels,
        all_predictions,
        display_labels=test_data.classes,
        cmap="Blues",
        xticks_rotation=45,
        ax=ax
    )

    ax.set_title(f"{name} - Confusion Matrix")

    plt.tight_layout()

    fig.savefig(f"results/plots/{name}_confusion_matrix.png", dpi=300)

    plt.close(fig)

    if name == "CNN_Dropout":

        fig, axes = plt.subplots(2, 3, figsize=(10, 6))

        count = 0

        for i in range(len(all_labels)):

            if all_labels[i] != all_predictions[i]:

                image, label = test_data[i]

                ax = axes[count // 3, count % 3]

                ax.imshow(image.squeeze(), cmap="gray")

                ax.set_title(
                    f"True: {test_data.classes[label]}\n"
                    f"Pred: {test_data.classes[all_predictions[i]]}"
                )

                ax.axis("off")

                count += 1

                if count == 6:
                    break

        plt.tight_layout()
        fig.savefig("results/plots/CNN_Dropout_errors.png")
        plt.close(fig)

    return [name, parameters, accuracy * 100, macro_f1]


if __name__ == "__main__":

    results = [
        test_model(MLP, "MLP"),
        test_model(CNN, "CNN"),
        test_model(CNN_Dropout, "CNN_Dropout")
    ]

    with open("results/metrics/test_results.csv", "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Model", "Parameters", "Accuracy [%]", "Macro F1"
        ])

        writer.writerows(results)

        
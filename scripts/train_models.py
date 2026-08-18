from pathlib import Path
import copy
import csv
import gc
import json
import platform
import random
import shutil

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import sklearn
import torch
import torch.nn as nn
import torchvision

from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


# -------------------------
# Paths
# -------------------------

project_path = Path(__file__).resolve().parents[1]

data = project_path / "data" / "split"
train = data / "train"
validation = data / "validation"
test = data / "test"

models_folder = project_path / "models"
results_folder = project_path / "results" / "finetuning"
archive = project_path / "results" / "cifar10_finetuning_results.zip"


# -------------------------
# Training configuration
# -------------------------

model_names = [
    "resnet18",
    "mobilenet_v3_large",
    "efficientnet_b0",
]

image_size = 224
batch_size = 128
max_epochs = 20
early_stopping_patience = 5
learning_rate = 0.0001
weight_decay = 0.0001
num_workers = 2
random_seed = 42

normalization_mean = [
    0.485,
    0.456,
    0.406,
]

normalization_std = [
    0.229,
    0.224,
    0.225,
]


# -------------------------
# Reproducibility
# -------------------------

def set_seed():
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)


# -------------------------
# Dataset
# -------------------------

def load_datasets():
    folders = [train, validation, test]

    for folder in folders:
        if not folder.exists():
            raise FileNotFoundError(
                f"Dataset folder not found: {folder}\n"
                "Run scripts/prepare_data.py first."
            )

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=normalization_mean,
            std=normalization_std,
        ),
    ])

    evaluation_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=normalization_mean,
            std=normalization_std,
        ),
    ])

    train_dataset = datasets.ImageFolder(
        train,
        transform=train_transform,
    )

    validation_dataset = datasets.ImageFolder(
        validation,
        transform=evaluation_transform,
    )

    test_dataset = datasets.ImageFolder(
        test,
        transform=evaluation_transform,
    )

    if train_dataset.class_to_idx != validation_dataset.class_to_idx:
        raise ValueError("Training and validation classes do not match.")

    if train_dataset.class_to_idx != test_dataset.class_to_idx:
        raise ValueError("Training and test classes do not match.")

    return (
        train_dataset,
        validation_dataset,
        test_dataset,
        evaluation_transform,
    )


def load_data(
    train_dataset,
    validation_dataset,
    test_dataset,
):
    loader_settings = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **loader_settings,
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **loader_settings,
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_settings,
    )

    return train_loader, validation_loader, test_loader


# -------------------------
# Models
# -------------------------

def create_model(model_name, number_of_classes, pretrained=True):
    if model_name == "resnet18":
        if pretrained:
            weights = models.ResNet18_Weights.DEFAULT
        else:
            weights = None

        model = models.resnet18(weights=weights)

        model.fc = nn.Linear(
            model.fc.in_features,
            number_of_classes,
        )

    elif model_name == "mobilenet_v3_large":
        if pretrained:
            weights = models.MobileNet_V3_Large_Weights.DEFAULT
        else:
            weights = None

        model = models.mobilenet_v3_large(weights=weights)

        model.classifier[3] = nn.Linear(
            model.classifier[3].in_features,
            number_of_classes,
        )

    elif model_name == "efficientnet_b0":
        if pretrained:
            weights = models.EfficientNet_B0_Weights.DEFAULT
        else:
            weights = None

        model = models.efficientnet_b0(weights=weights)

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            number_of_classes,
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model


def load_checkpoint(
    model_name,
    checkpoint_path,
    class_names,
    device,
):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise ValueError(
            f"{checkpoint_path} does not contain model_state_dict."
        )

    if checkpoint.get("model_name") not in [None, model_name]:
        raise ValueError(
            f"The checkpoint does not belong to {model_name}."
        )

    saved_classes = checkpoint.get("class_names")

    if saved_classes and list(saved_classes) != list(class_names):
        raise ValueError(
            f"The saved classes for {model_name} do not match the dataset."
        )

    model = create_model(
        model_name,
        len(class_names),
        pretrained=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    best_epoch = checkpoint.get("best_epoch", 0)
    best_accuracy = checkpoint.get(
        "best_validation_accuracy",
        0.0,
    )

    return model, best_epoch, best_accuracy


# -------------------------
# Training
# -------------------------

def run_epoch(
    model,
    loader,
    loss_function,
    device,
    optimizer=None,
):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(
                device,
                non_blocking=True,
            )

            labels = labels.to(
                device,
                non_blocking=True,
            )

            if training:
                optimizer.zero_grad()

            predictions = model(images)
            loss = loss_function(
                predictions,
                labels,
            )

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)

            predicted_labels = predictions.argmax(dim=1)

            correct += (
                predicted_labels == labels
            ).sum().item()

            total += labels.size(0)

    return (
        total_loss / total,
        correct / total,
    )


def save_history(history, model_folder):
    with open(
        model_folder / "training_history.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            history,
            file,
            indent=4,
        )

    with open(
        model_folder / "training_history.csv",
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "train_loss",
            "val_loss",
            "train_accuracy",
            "val_accuracy",
            "learning_rate",
        ])

        for i in range(len(history["epoch"])):
            writer.writerow([
                history["epoch"][i],
                history["train_loss"][i],
                history["val_loss"][i],
                history["train_accuracy"][i],
                history["val_accuracy"][i],
                history["learning_rate"][i],
            ])


def plot_history(history, model_name, model_folder):
    epochs = history["epoch"]

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
    )

    axes[0].plot(
        epochs,
        history["train_loss"],
        marker="o",
        label="Training",
    )

    axes[0].plot(
        epochs,
        history["val_loss"],
        marker="o",
        label="Validation",
    )

    axes[0].set_title(f"{model_name}: loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(
        epochs,
        np.array(history["train_accuracy"]) * 100,
        marker="o",
        label="Training",
    )

    axes[1].plot(
        epochs,
        np.array(history["val_accuracy"]) * 100,
        marker="o",
        label="Validation",
    )

    axes[1].set_title(f"{model_name}: accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    figure.tight_layout()

    figure.savefig(
        model_folder / "learning_curves.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(figure)


def train_model(
    model_name,
    train_loader,
    validation_loader,
    class_names,
    device,
):
    model_folder = results_folder / model_name
    checkpoint_folder = models_folder / model_name
    checkpoint_path = (
        checkpoint_folder
        / f"{model_name}_cifar10.pth"
    )

    model_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    model = create_model(
        model_name,
        len(class_names),
        pretrained=True,
    ).to(device)

    loss_function = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.3,
        patience=2,
        min_lr=0.000001,
    )

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "learning_rate": [],
    }

    best_accuracy = -1.0
    best_epoch = 0
    best_weights = copy.deepcopy(model.state_dict())

    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            loss_function,
            device,
            optimizer,
        )

        validation_loss, validation_accuracy = run_epoch(
            model,
            validation_loader,
            loss_function,
            device,
        )

        current_learning_rate = optimizer.param_groups[0]["lr"]

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(validation_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(validation_accuracy)
        history["learning_rate"].append(current_learning_rate)

        print(
            f"{model_name} | "
            f"epoch {epoch:02d}/{max_epochs} | "
            f"train loss {train_loss:.4f} | "
            f"train accuracy {train_accuracy:.2%} | "
            f"validation loss {validation_loss:.4f} | "
            f"validation accuracy {validation_accuracy:.2%}"
        )

        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            best_epoch = epoch
            best_weights = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        scheduler.step(validation_accuracy)

        if epochs_without_improvement >= early_stopping_patience:
            print(
                "Early stopping: validation accuracy did not "
                f"improve for {early_stopping_patience} epochs."
            )
            break

    model.load_state_dict(best_weights)

    checkpoint = {
        "model_name": model_name,
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "class_to_idx": {
            class_name: index
            for index, class_name in enumerate(class_names)
        },
        "image_size": image_size,
        "normalization_mean": normalization_mean,
        "normalization_std": normalization_std,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_accuracy,
    }

    torch.save(
        checkpoint,
        checkpoint_path,
    )

    save_history(
        history,
        model_folder,
    )

    plot_history(
        history,
        model_name,
        model_folder,
    )

    print(
        f"Best {model_name} checkpoint: "
        f"epoch {best_epoch}, "
        f"validation accuracy {best_accuracy:.2%}"
    )

    print("Checkpoint saved:", checkpoint_path)

    return model, best_epoch, best_accuracy


# -------------------------
# Test evaluation
# -------------------------

def evaluate_model(
    model,
    model_name,
    test_loader,
    class_names,
    device,
):
    model.eval()

    true_labels = []
    predicted_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(
                device,
                non_blocking=True,
            )

            predictions = model(images)

            true_labels.extend(
                labels.tolist()
            )

            predicted_labels.extend(
                predictions
                .argmax(dim=1)
                .cpu()
                .tolist()
            )

    report = classification_report(
        true_labels,
        predicted_labels,
        target_names=class_names,
        output_dict=True,
        digits=4,
        zero_division=0,
    )

    model_folder = results_folder / model_name

    with open(
        model_folder / "classification_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    report_rows = []

    for label, values in report.items():
        if isinstance(values, dict):
            report_rows.append({
                "class": label,
                "precision": values["precision"],
                "recall": values["recall"],
                "f1_score": values["f1-score"],
                "support": values["support"],
            })

    with open(
        model_folder / "classification_report.csv",
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        fieldnames = [
            "class",
            "precision",
            "recall",
            "f1_score",
            "support",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(report_rows)

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
    )

    np.savetxt(
        model_folder / "confusion_matrix.csv",
        matrix,
        fmt="%d",
        delimiter=",",
    )

    figure = plt.figure(
        figsize=(10, 8)
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )

    plt.title(
        f"{model_name}: test confusion matrix"
    )

    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.tight_layout()

    figure.savefig(
        model_folder / "confusion_matrix.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(figure)

    test_accuracy = report["accuracy"]
    test_macro_f1 = report["macro avg"]["f1-score"]

    print(
        f"{model_name} test accuracy: "
        f"{test_accuracy:.2%}"
    )

    print(
        classification_report(
            true_labels,
            predicted_labels,
            target_names=class_names,
            digits=3,
            zero_division=0,
        )
    )

    return test_accuracy, test_macro_f1


# -------------------------
# Grad-CAM
# -------------------------

def gradcam_layer(model_name, model):
    if model_name == "resnet18":
        return model.layer4[-1]

    if model_name == "mobilenet_v3_large":
        return model.features[-1]

    if model_name == "efficientnet_b0":
        return model.features[-1]

    raise ValueError(
        f"No Grad-CAM layer configured for {model_name}"
    )


def create_gradcam(
    model,
    model_name,
    image_tensor,
    device,
):
    activations = []
    gradients = []

    layer = gradcam_layer(
        model_name,
        model,
    )

    def save_gradient(gradient):
        gradients.append(gradient)

    def save_activation(module, inputs, output):
        activations.append(output)
        output.register_hook(save_gradient)

    hook = layer.register_forward_hook(
        save_activation
    )

    model.eval()
    model.zero_grad()

    image = (
        image_tensor
        .unsqueeze(0)
        .to(device)
    )

    output = model(image)

    predicted_class = (
        output.argmax(dim=1).item()
    )

    confidence = torch.softmax(
        output,
        dim=1,
    )[0, predicted_class].item()

    output[
        0,
        predicted_class,
    ].backward()

    activation = activations[0].detach()
    gradient = gradients[0].detach()

    weights = gradient.mean(
        dim=(2, 3),
        keepdim=True,
    )

    heatmap = (
        weights * activation
    ).sum(dim=1)

    heatmap = torch.relu(heatmap)[0]

    heatmap -= heatmap.min()

    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    heatmap = (
        heatmap
        .cpu()
        .numpy()
    )

    hook.remove()

    return (
        heatmap,
        predicted_class,
        confidence,
    )


def save_gradcam(
    model,
    model_name,
    test_dataset,
    evaluation_transform,
    class_names,
    device,
    number_of_examples=6,
):
    model_folder = results_folder / model_name

    selected_indices = np.linspace(
        0,
        len(test_dataset.samples) - 1,
        number_of_examples,
        dtype=int,
    )

    figure, axes = plt.subplots(
        2,
        number_of_examples,
        figsize=(
            3 * number_of_examples,
            6,
        ),
    )

    for column, sample_index in enumerate(selected_indices):
        image_path, true_index = (
            test_dataset.samples[sample_index]
        )

        with Image.open(image_path) as opened_image:
            original_image = opened_image.convert("RGB")

        image_tensor = evaluation_transform(
            original_image
        )

        heatmap, predicted_index, confidence = (
            create_gradcam(
                model,
                model_name,
                image_tensor,
                device,
            )
        )

        resized_image = original_image.resize(
            (image_size, image_size)
        )

        resized_heatmap = Image.fromarray(
            np.uint8(heatmap * 255)
        ).resize(
            (image_size, image_size)
        )

        axes[0, column].imshow(
            resized_image
        )

        axes[0, column].set_title(
            f"True: {class_names[true_index]}\n"
            f"Pred: {class_names[predicted_index]} "
            f"({confidence:.1%})"
        )

        axes[0, column].axis("off")

        axes[1, column].imshow(
            resized_image
        )

        axes[1, column].imshow(
            resized_heatmap,
            cmap="jet",
            alpha=0.45,
        )

        axes[1, column].set_title(
            "Grad-CAM"
        )

        axes[1, column].axis("off")

    figure.suptitle(
        f"{model_name}: regions influencing predictions",
        fontsize=14,
    )

    figure.tight_layout()

    figure.savefig(
        model_folder / "gradcam_examples.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(figure)


# -------------------------
# Final comparison
# -------------------------

def save_comparison(results):
    with open(
        results_folder / "model_comparison.csv",
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        fieldnames = [
            "model",
            "best_epoch",
            "validation_accuracy",
            "test_accuracy",
            "test_macro_f1",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(results)

    with open(
        results_folder / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=4,
        )

    names = [
        result["model"]
        for result in results
    ]

    validation_scores = [
        result["validation_accuracy"] * 100
        for result in results
    ]

    test_scores = [
        result["test_accuracy"] * 100
        for result in results
    ]

    positions = np.arange(len(names))
    width = 0.35

    figure = plt.figure(
        figsize=(9, 5)
    )

    plt.bar(
        positions - width / 2,
        validation_scores,
        width,
        label="Validation",
    )

    plt.bar(
        positions + width / 2,
        test_scores,
        width,
        label="Test",
    )

    plt.xticks(
        positions,
        names,
        rotation=10,
    )

    plt.ylabel("Accuracy (%)")
    plt.title("Fine-tuned model comparison")
    plt.ylim(0, 100)
    plt.legend()

    plt.grid(
        axis="y",
        alpha=0.25,
    )

    plt.tight_layout()

    figure.savefig(
        results_folder / "model_comparison.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(figure)


# -------------------------
# Run information
# -------------------------

def save_run_information(
    device,
    class_names,
    train_dataset,
    validation_dataset,
    test_dataset,
):
    information = {
        "data_folder": str(
            data.relative_to(project_path)
        ),
        "models_folder": str(
            models_folder.relative_to(project_path)
        ),
        "results_folder": str(
            results_folder.relative_to(project_path)
        ),
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "sklearn_version": sklearn.__version__,
        "classes": class_names,
        "dataset_sizes": {
            "train": len(train_dataset),
            "validation": len(validation_dataset),
            "test": len(test_dataset),
        },
        "settings": {
            "models": model_names,
            "image_size": image_size,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "early_stopping_patience": early_stopping_patience,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "seed": random_seed,
        },
    }

    with open(
        results_folder / "run_information.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            information,
            file,
            indent=4,
        )


def create_archive():
    if archive.exists():
        archive.unlink()

    shutil.make_archive(
        str(archive.with_suffix("")),
        "zip",
        root_dir=results_folder,
    )


# -------------------------
# Main
# -------------------------

def main():
    set_seed()

    models_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("Using device:", device)

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    (
        train_dataset,
        validation_dataset,
        test_dataset,
        evaluation_transform,
    ) = load_datasets()

    class_names = train_dataset.classes

    print("Classes:", class_names)
    print("Training images:", len(train_dataset))
    print("Validation images:", len(validation_dataset))
    print("Testing images:", len(test_dataset))

    (
        train_loader,
        validation_loader,
        test_loader,
    ) = load_data(
        train_dataset,
        validation_dataset,
        test_dataset,
    )

    save_run_information(
        device,
        class_names,
        train_dataset,
        validation_dataset,
        test_dataset,
    )

    results = []

    for model_name in model_names:
        print()
        print("-------------------------")
        print("Model:", model_name)
        print("-------------------------")

        model_folder = results_folder / model_name

        model_folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        checkpoint_path = (
            models_folder
            / model_name
            / f"{model_name}_cifar10.pth"
        )

        if checkpoint_path.exists():
            print(
                "Existing checkpoint found:",
                checkpoint_path,
            )

            print(
                "Skipping fine-tuning."
            )

            (
                model,
                best_epoch,
                best_validation_accuracy,
            ) = load_checkpoint(
                model_name,
                checkpoint_path,
                class_names,
                device,
            )

        else:
            print(
                "No checkpoint found. "
                "Starting fine-tuning."
            )

            (
                model,
                best_epoch,
                best_validation_accuracy,
            ) = train_model(
                model_name,
                train_loader,
                validation_loader,
                class_names,
                device,
            )

        (
            test_accuracy,
            test_macro_f1,
        ) = evaluate_model(
            model,
            model_name,
            test_loader,
            class_names,
            device,
        )

        save_gradcam(
            model,
            model_name,
            test_dataset,
            evaluation_transform,
            class_names,
            device,
        )

        results.append({
            "model": model_name,
            "best_epoch": best_epoch,
            "validation_accuracy": best_validation_accuracy,
            "test_accuracy": test_accuracy,
            "test_macro_f1": test_macro_f1,
        })

        del model
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    save_comparison(results)
    create_archive()

    print()
    print("-------------------------")
    print("Finished")
    print("-------------------------")
    print("Models:", models_folder)
    print("Results:", results_folder)
    print("Archive:", archive)


if __name__ == "__main__":
    main()

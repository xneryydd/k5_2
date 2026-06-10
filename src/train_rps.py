from __future__ import annotations

import argparse
import json
import random
import urllib.request
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARCHIVE_DIR = DATA_DIR / "archives"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = PROJECT_ROOT / "models"

TRAIN_URL = "https://storage.googleapis.com/learning-datasets/rps.zip"
TEST_URL = "https://storage.googleapis.com/learning-datasets/rps-test-set.zip"
CLASS_NAMES = ["paper", "rock", "scissors"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and validate a TensorFlow rock-paper-scissors classifier."
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run one epoch with fewer steps for an environment smoke test.",
    )
    return parser.parse_args()


def download_file(url: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        print(f"使用已下载文件: {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"下载数据集: {url}")

    def report(block_count: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        percent = min(100, block_count * block_size * 100 // total_size)
        print(f"\r下载进度: {percent:3d}%", end="", flush=True)

    urllib.request.urlretrieve(url, temporary, reporthook=report)
    print()
    temporary.replace(destination)


def extract_archive(archive: Path, expected_dir: Path) -> None:
    if expected_dir.is_dir() and any(expected_dir.iterdir()):
        print(f"使用已解压数据: {expected_dir}")
        return
    print(f"解压数据集: {archive.name}")
    with zipfile.ZipFile(archive) as zip_file:
        zip_file.extractall(DATA_DIR)


def prepare_data() -> tuple[Path, Path]:
    train_archive = ARCHIVE_DIR / "rps.zip"
    test_archive = ARCHIVE_DIR / "rps-test-set.zip"
    train_dir = DATA_DIR / "rps"
    test_dir = DATA_DIR / "rps-test-set"

    download_file(TRAIN_URL, train_archive)
    download_file(TEST_URL, test_archive)
    extract_archive(train_archive, train_dir)
    extract_archive(test_archive, test_dir)

    for root in (train_dir, test_dir):
        missing = [name for name in CLASS_NAMES if not (root / name).is_dir()]
        if missing:
            raise RuntimeError(f"{root} 缺少类别目录: {missing}")
    return train_dir, test_dir


def count_images(root: Path) -> dict[str, int]:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
    return {
        class_name: sum(
            not path.name.startswith("._") and path.suffix.lower() in extensions
            for path in (root / class_name).iterdir()
            if path.is_file()
        )
        for class_name in CLASS_NAMES
    }


def create_generators(
    train_dir: Path,
    test_dir: Path,
    image_size: int,
    batch_size: int,
    seed: int,
):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(image_size, image_size),
        batch_size=batch_size,
        class_mode="categorical",
        classes=CLASS_NAMES,
        shuffle=True,
        seed=seed,
    )
    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(image_size, image_size),
        batch_size=batch_size,
        class_mode="categorical",
        classes=CLASS_NAMES,
        shuffle=False,
    )
    return train_generator, test_generator


def save_sample_grid(train_dir: Path, output_path: Path, seed: int) -> None:
    rng = random.Random(seed)
    fig, axes = plt.subplots(3, 4, figsize=(10, 8))
    for row, class_name in enumerate(CLASS_NAMES):
        image_paths = [
            path
            for path in sorted((train_dir / class_name).glob("*.png"))
            if not path.name.startswith("._")
        ]
        selected = rng.sample(image_paths, k=min(4, len(image_paths)))
        for column, image_path in enumerate(selected):
            image = tf.keras.utils.load_img(image_path)
            axes[row, column].imshow(image)
            axes[row, column].set_title(class_name)
            axes[row, column].axis("off")
    fig.suptitle("Rock-Paper-Scissors Dataset Samples", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_model(image_size: int) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(image_size, image_size, 3)),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(512, activation="relu"),
            tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax"),
        ],
        name="rock_paper_scissors_cnn",
    )
    model.compile(
        optimizer=tf.keras.optimizers.RMSprop(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_model_summary(model: tf.keras.Model, output_path: Path) -> None:
    lines: list[str] = []
    model.summary(print_fn=lines.append)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_history(history: tf.keras.callbacks.History, output_path: Path) -> None:
    epochs = range(1, len(history.history["accuracy"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, history.history["accuracy"], marker="o", label="Train")
    axes[0].plot(epochs, history.history["val_accuracy"], marker="o", label="Test")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history.history["loss"], marker="o", label="Train")
    axes[1].plot(epochs, history.history["val_loss"], marker="o", label="Test")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def confusion_matrix(
    true_labels: np.ndarray, predicted_labels: np.ndarray, class_count: int
) -> np.ndarray:
    matrix = np.zeros((class_count, class_count), dtype=int)
    for true_label, predicted_label in zip(true_labels, predicted_labels):
        matrix[int(true_label), int(predicted_label)] += 1
    return matrix


def plot_confusion_matrix(matrix: np.ndarray, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted label",
        ylabel="True label",
        title="Test-set Confusion Matrix",
    )
    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_predictions(
    test_generator,
    probabilities: np.ndarray,
    output_path: Path,
    seed: int,
) -> None:
    rng = random.Random(seed)
    sample_count = min(12, len(test_generator.filepaths))
    indices = rng.sample(range(len(test_generator.filepaths)), sample_count)
    fig, axes = plt.subplots(3, 4, figsize=(11, 8))
    for axis, index in zip(axes.flat, indices):
        path = Path(test_generator.filepaths[index])
        true_label = CLASS_NAMES[int(test_generator.classes[index])]
        predicted_index = int(np.argmax(probabilities[index]))
        predicted_label = CLASS_NAMES[predicted_index]
        confidence = float(probabilities[index, predicted_index])
        axis.imshow(tf.keras.utils.load_img(path))
        axis.set_title(
            f"True: {true_label}\nPred: {predicted_label} ({confidence:.1%})",
            color="green" if true_label == predicted_label else "red",
            fontsize=9,
        )
        axis.axis("off")
    fig.suptitle("Model Predictions on Test Images", fontsize=15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def export_tflite(model: tf.keras.Model, output_path: Path) -> None:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    output_path.write_bytes(converter.convert())


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 32:
        raise ValueError("epochs、batch-size 必须大于 0，image-size 必须至少为 32。")

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    for directory in (DATA_DIR, ARCHIVE_DIR, OUTPUT_DIR, MODEL_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    print(f"TensorFlow 版本: {tf.__version__}")
    print(f"可用设备: {[device.name for device in tf.config.list_physical_devices()]}")

    train_dir, test_dir = prepare_data()
    train_counts = count_images(train_dir)
    test_counts = count_images(test_dir)
    print(f"训练集图片数: {train_counts}")
    print(f"测试集图片数: {test_counts}")
    save_sample_grid(train_dir, OUTPUT_DIR / "dataset_samples.png", args.seed)

    train_generator, test_generator = create_generators(
        train_dir,
        test_dir,
        args.image_size,
        args.batch_size,
        args.seed,
    )
    model = build_model(args.image_size)
    save_model_summary(model, OUTPUT_DIR / "model_summary.txt")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
        ),
    ]
    fit_options: dict[str, int] = {}
    epochs = args.epochs
    if args.quick:
        epochs = 1
        fit_options["steps_per_epoch"] = min(3, len(train_generator))
        fit_options["validation_steps"] = min(2, len(test_generator))

    history = model.fit(
        train_generator,
        validation_data=test_generator,
        epochs=epochs,
        callbacks=callbacks,
        **fit_options,
    )

    test_generator.reset()
    test_loss, test_accuracy = model.evaluate(test_generator, verbose=1)
    test_generator.reset()
    probabilities = model.predict(test_generator, verbose=1)
    predicted_labels = np.argmax(probabilities, axis=1)
    true_labels = test_generator.classes
    matrix = confusion_matrix(true_labels, predicted_labels, len(CLASS_NAMES))

    plot_history(history, OUTPUT_DIR / "training_curves.png")
    plot_confusion_matrix(matrix, OUTPUT_DIR / "confusion_matrix.png")
    plot_predictions(
        test_generator, probabilities, OUTPUT_DIR / "prediction_samples.png", args.seed
    )

    keras_path = MODEL_DIR / "rps_classifier.keras"
    tflite_path = MODEL_DIR / "rps_classifier.tflite"
    labels_path = MODEL_DIR / "labels.txt"
    model.save(keras_path)
    export_tflite(model, tflite_path)
    labels_path.write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")

    report = {
        "tensorflow_version": tf.__version__,
        "classes": CLASS_NAMES,
        "class_indices": train_generator.class_indices,
        "train_image_counts": train_counts,
        "test_image_counts": test_counts,
        "epochs_requested": args.epochs,
        "epochs_completed": len(history.history["loss"]),
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "confusion_matrix": matrix.tolist(),
        "history": {
            key: [float(value) for value in values]
            for key, values in history.history.items()
        },
    }
    (OUTPUT_DIR / "experiment_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n实验完成")
    print(f"测试集准确率: {test_accuracy:.2%}")
    print(f"Keras 模型: {keras_path}")
    print(f"TFLite 模型: {tflite_path}")
    print(f"实验图与指标: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

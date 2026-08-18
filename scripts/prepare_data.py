from pathlib import Path
import pickle
from PIL import Image
import random
import shutil


# -------------------------
# Paths
# -------------------------

data = Path("data")

batches = data / "raw_batches" / "cifar-10-batches-py"
meta = batches / "batches.meta"

images = data / "images"

split = data / "split"
train = split / "train"
val = split / "validation"
test = split / "test"


# -------------------------
# Split configuration
# -------------------------

train_ratio = 0.80
validation_ratio = 0.10
test_ratio = 0.10

random_seed = 42


def load_classes():
    with open(meta, "rb") as f:
        batch = pickle.load(f, encoding="bytes")

    classes = [
        label.decode("utf-8")
        for label in batch[b"label_names"]
    ]

    return classes


def extract_images(classes):
    images.mkdir(parents=True, exist_ok=True)

    for label in classes:
        (images / label).mkdir(exist_ok=True)

    for file in sorted(batches.glob("*_batch*")):
        print("Extracting:", file.name)

        with open(file, "rb") as f:
            batch = pickle.load(f, encoding="bytes")

        for im in range(batch[b"data"].shape[0]):

            label = classes[batch[b"labels"][im]]

            R = batch[b"data"][im][:1024]
            G = batch[b"data"][im][1024:2048]
            B = batch[b"data"][im][2048:3072]

            file_name = batch[b"filenames"][im].decode("utf-8")

            img = Image.new("RGB", (32, 32))

            slot = 0

            for i in range(32):
                for j in range(32):
                    img.putpixel(
                        (j, i),
                        (R[slot], G[slot], B[slot])
                    )
                    slot += 1

            img.save(images / label / file_name)


def rename_images():
    for folder in images.iterdir():

        if not folder.is_dir():
            continue

        files = sorted(folder.glob("*.png"))

        for number, file in enumerate(files):
            new_name = f"{number:06d}.png"
            new_path = folder / new_name

            if file != new_path:
                file.rename(new_path)


def split_dataset():
    train.mkdir(parents=True, exist_ok=True)
    val.mkdir(parents=True, exist_ok=True)
    test.mkdir(parents=True, exist_ok=True)

    random.seed(random_seed)

    for class_folder in sorted(images.iterdir()):

        if not class_folder.is_dir():
            continue

        class_name = class_folder.name

        files = sorted(class_folder.glob("*.png"))

        random.shuffle(files)

        train_end = int(len(files) * train_ratio)
        val_end = train_end + int(len(files) * validation_ratio)

        train_files = files[:train_end]
        val_files = files[train_end:val_end]
        test_files = files[val_end:]

        train_class = train / class_name
        val_class = val / class_name
        test_class = test / class_name

        train_class.mkdir(exist_ok=True)
        val_class.mkdir(exist_ok=True)
        test_class.mkdir(exist_ok=True)

        for file in train_files:
            shutil.copy2(file, train_class / file.name)

        for file in val_files:
            shutil.copy2(file, val_class / file.name)

        for file in test_files:
            shutil.copy2(file, test_class / file.name)

        print(
            class_name,
            "train:", len(train_files),
            "validation:", len(val_files),
            "test:", len(test_files)
        )


def main():
    classes = load_classes()

    extract_images(classes)
    rename_images()
    split_dataset()


if __name__ == "__main__":
    main()
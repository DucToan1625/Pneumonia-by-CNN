
from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.config import (
    DATA_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    NUM_WORKERS,
    SEED
)


def get_transforms(split):

    if split == "train":
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomRotation(7),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5],
                std=[0.5]
            )
        ])

    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5],
            std=[0.5]
        )
    ])


def get_datasets():

    datasets_dict = {}

    for split in ["train", "val", "test"]:

        folder = DATA_DIR / split

        if not folder.exists():
            raise FileNotFoundError(
                f"Khong tim thay thu muc: {folder}"
            )

        datasets_dict[split] = datasets.ImageFolder(
            root=str(folder),
            transform=get_transforms(split)
        )

    # Dam bao thu tu nhan dong nhat
    expected_classes = ["NORMAL", "PNEUMONIA"]

    for split, dataset in datasets_dict.items():

        if dataset.classes != expected_classes:
            raise ValueError(
                f"Thu tu class khong dung tai {split}: "
                f"{dataset.classes}"
            )

    return datasets_dict


def get_dataloaders():

    datasets_dict = get_datasets()

    loaders = {}

    for split, dataset in datasets_dict.items():

        generator = None

        if split == "train":
            import torch
            generator = torch.Generator()
            generator.manual_seed(SEED)

        loaders[split] = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=(split == "train"),
            num_workers=NUM_WORKERS,
            pin_memory=False,
            generator=generator
        )

    return loaders


if __name__ == "__main__":

    loaders = get_dataloaders()

    print("========== DATASET INFORMATION ==========")

    for split, loader in loaders.items():

        print(f"\n{split.upper()}")
        print("So anh:", len(loader.dataset))
        print("So batch:", len(loader))

        images, labels = next(iter(loader))

        print("Image shape:", images.shape)
        print("Label shape:", labels.shape)
        print("Image min:", images.min().item())
        print("Image max:", images.max().item())
        print("Class mapping:", loader.dataset.class_to_idx)

    print("\nDATA LOADER HOAT DONG BINH THUONG!")

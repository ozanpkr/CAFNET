import os

import splitfolders
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class CustomDataset:
    """
    A utility class to handle dataset preparation for image classification.
    It checks if the split directories exist and, if not, uses `splitfolders`
    to create them. It then loads the datasets using PyTorch's ImageFolder
    and provides DataLoader properties.
    """

    def __init__(self, root_dir, transform=None):
        """
        Initializes the CustomDataset handler.

        Args:
            root_dir (str): The desired output directory for the train/val/test splits.
            transform (torchvision.transforms.Compose, optional): Custom transformations
                                                                 to apply to the images.
        """
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.num_classes_ = 0

        try:
            if not os.path.isdir(root_dir):
                raise FileNotFoundError(f"Root directory '{root_dir}' not found.")
        except FileNotFoundError as e:
            print(e)
            print("Splitting data using splitfolders...")
            splitfolders.ratio(
                input="raw-data",
                output=root_dir,
                seed=1337,
                ratio=(0.8, 0.1, 0.1),
                group_prefix=None,
                move=False
            )

        self.root_dir = root_dir
        self.train_dir = os.path.join(self.root_dir, "train")
        self.val_dir = os.path.join(self.root_dir, "val")
        self.test_dir = os.path.join(self.root_dir, "test")

        if not os.path.isdir(self.train_dir):
            raise FileNotFoundError(f"Training data directory '-{self.train_dir}-' not found.")
        if not os.path.isdir(self.val_dir):
            raise FileNotFoundError(f"Validation data directory '-{self.val_dir}-' not found.")
        if not os.path.isdir(self.test_dir):
            raise FileNotFoundError(f"Test data directory '-{self.test_dir}-' not found.")

        self.transform = transform
        self.__setup()

    def __setup(self):
        """
        Internal method to define default transforms and load the datasets
        using torchvision.datasets.ImageFolder.
        """
        if self.transform is None:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                    ),
                ]
            )

        self.train_dataset = datasets.ImageFolder(
            root=self.train_dir, transform=self.transform
        )
        self.val_dataset = datasets.ImageFolder(
            root=self.val_dir, transform=self.transform
        )
        self.test_dataset = datasets.ImageFolder(
            root=self.test_dir, transform=self.transform
        )
        self.num_classes_ = len(self.train_dataset.classes)

    @property
    def train_loader(self):
        """
        Returns the DataLoader for the training dataset.
        """
        return DataLoader(
            self.train_dataset,
            batch_size=16,
            shuffle=True,  # Shuffle training data for better generalization
            pin_memory=True,  # Use pinned memory for faster GPU data transfer
            num_workers=8
        )

    @property
    def val_loader(self):
        """
        Returns the DataLoader for the validation dataset.
        """
        return DataLoader(
            self.val_dataset,
            batch_size=8,
            shuffle=False,  # Do not shuffle validation data
            pin_memory=True,
            num_workers=8
        )

    @property
    def test_loader(self):
        """
        Returns the DataLoader for the testing dataset.
        """
        return DataLoader(
            self.test_dataset,
            batch_size=8,
            shuffle=False,  # Do not shuffle testing data
            pin_memory=True,
            num_workers=8
        )

    @property
    def num_classes(self):
        """
        Returns the number of classes in the dataset.
        """
        return self.num_classes_

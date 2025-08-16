import os

from PIL import Image
from torch.utils.data import Dataset
from transformers import SegformerImageProcessor

# BDD100K semantic segmentation has 19 classes
BDD_CLASSES = [
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
]

id2label = {i: label for i, label in enumerate(BDD_CLASSES)}
label2id = {label: i for i, label in id2label.items()}

# BDD100K official color map
BDD_COLOR_MAP = [
    (128, 64, 128),
    (244, 35, 232),
    (70, 70, 70),
    (102, 102, 156),
    (190, 153, 153),
    (153, 153, 153),
    (250, 170, 30),
    (220, 220, 0),
    (107, 142, 35),
    (152, 251, 152),
    (70, 130, 180),
    (220, 20, 60),
    (255, 0, 0),
    (0, 0, 142),
    (0, 0, 70),
    (0, 60, 100),
    (0, 80, 100),
    (0, 0, 230),
    (119, 11, 32),
]

def create_transform(is_train, image_processor: SegformerImageProcessor):
    def transform(sample):
        inputs = image_processor(
            images=sample["image"],
            segmentation_maps=sample["mask"],
            return_tensors="pt",
        )
        return {
            "image": inputs["pixel_values"].squeeze(0),
            "mask": inputs["labels"].squeeze(0),
        }

    return transform

class Bdd100kDataset(Dataset):
    """
    PyTorch Dataset class for loading BDD100K semantic segmentation data.
    """

    def __init__(self, root_dir, split="train", transform=None):
        """
        Args:
            root_dir (string): Root directory of the BDD100K dataset.
            split (string): The dataset split, 'train' or 'val'.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform

        self.images_dir = os.path.join(self.root_dir, "images", "10k", self.split)
        self.masks_dir = os.path.join(
            self.root_dir, "labels", "sem_seg", "masks", self.split
        )

        # Get a sorted list of image filenames
        self.image_filenames = sorted(
            [f for f in os.listdir(self.images_dir) if f.endswith(".jpg")]
        )

        # Verify that each image has a corresponding mask
        self.samples = []
        for img_name in self.image_filenames:
            mask_name = img_name.split(".")[0] + "_train_id.png"
            mask_path = os.path.join(self.masks_dir, mask_name)
            if os.path.exists(mask_path):
                self.samples.append(
                    (os.path.join(self.images_dir, img_name), mask_path)
                )
            else:
                print(
                    f"Warning: Mask not found for image {img_name} with path {mask_path}"
                )

    def __len__(self):
        """
        Returns the total number of samples in the dataset.
        """
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Fetches the sample at the given index.

        Args:
            idx (int): The index of the sample.

        Returns:
            A tuple (image, mask) where image is the input image and mask is the segmentation mask.
        """
        img_path, mask_path = self.samples[idx]

        # Load image and mask
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        sample = {"image": image, "mask": mask}

        if self.transform:
            sample = self.transform(sample)

        return sample["image"], sample["mask"]

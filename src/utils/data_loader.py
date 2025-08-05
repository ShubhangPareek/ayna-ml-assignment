import os
import json
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset
import torch

COLOR_MAP = {
    "red": [1, 0, 0],
    "green": [0, 1, 0],
    "blue": [0, 0, 1],
    "yellow": [1, 1, 0],
    "purple": [0.5, 0, 0.5],
    "orange": [1, 0.5, 0],
    "cyan": [0, 1, 1],
    "magenta": [1, 0, 1]
}

class PolygonDataset(Dataset):
    def __init__(self, json_path, input_dir, output_dir, transform=None):
        self.transform = transform
        with open(json_path) as f:
            self.data = json.load(f)
        self.input_dir = input_dir
        self.output_dir = output_dir

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Load grayscale polygon input
        input_img_path = os.path.join(self.input_dir, item['input_polygon'])
        input_img = Image.open(input_img_path).convert("L")

        # Convert color name to RGB tensor
        color_vec = torch.tensor(COLOR_MAP[item['colour']], dtype=torch.float32).view(3, 1, 1)
        color_vec = color_vec.expand(3, input_img.size[1], input_img.size[0])

        if self.transform:
            input_img = self.transform(input_img)

        # 1 channel grayscale + 3 channel color = 4 channel input
        input_combined = torch.cat([input_img, color_vec], dim=0)

        # Load target image (RGB)
        output_img_path = os.path.join(self.output_dir, item['output_image'])
        output_img = Image.open(output_img_path).convert("RGB")
        output_img = self.transform(output_img) if self.transform else output_img

        return input_combined, output_img
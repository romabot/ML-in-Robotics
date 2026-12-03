import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

class CustomDatasetAugmented(Dataset):

    def __init__(self, data, mode):
        super().__init__()
        self.images, self.masks = data
        self.mode = mode
        self.len_ = len(self.images)

        if self.mode == 'train':
            self.transformGeom = v2.Compose([
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomRotation(degrees=12),
            ])
        else:
            self.transformGeom = None

    def __len__(self):
        return self.len_

    def __getitem__(self, index):
        image = self.images[index]
        mask = self.masks[index]

        if self.mode == 'train' and self.transformGeom is not None:
            combined = torch.cat([image, mask], dim=0)

            seed = np.random.randint(0, 2**31 - 1)
            torch.manual_seed(seed)
            combined = self.transformGeom(combined)

            image = combined[:3]
            mask = combined[3:]

            mask = (mask > 0.5).float()

        return image, mask
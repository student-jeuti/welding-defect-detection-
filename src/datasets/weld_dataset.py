import os
from typing import Callable, Optional, Tuple
from PIL import Image
from torch.utils.data import Dataset


class ImageFolderDataset(Dataset):
	"""
	Lightweight ImageFolder-like dataset with optional transform.
	Expects directory structure: root/class_x/*.jpg
	"""

	def __init__(self, root_dir: str, transform: Optional[Callable] = None):
		self.root_dir = root_dir
		self.transform = transform
		self.classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
		self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
		self.samples = []
		for cls in self.classes:
			cls_dir = os.path.join(root_dir, cls)
			for fname in os.listdir(cls_dir):
				path = os.path.join(cls_dir, fname)
				if os.path.isfile(path) and fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
					self.samples.append((path, self.class_to_idx[cls]))

	def __len__(self) -> int:
		return len(self.samples)

	def __getitem__(self, index: int) -> Tuple:
		path, label = self.samples[index]
		img = Image.open(path).convert("RGB")
		if self.transform:
			img = self.transform(img)
		return img, label

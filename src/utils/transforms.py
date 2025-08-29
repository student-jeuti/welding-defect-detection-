from torchvision import transforms


def build_transforms(img_size: int, is_train: bool):
	mean = [0.485, 0.456, 0.406]
	std = [0.229, 0.224, 0.225]
	if is_train:
		transform = transforms.Compose([
			transforms.Resize((img_size, img_size)),
			transforms.RandomHorizontalFlip(),
			transforms.RandomVerticalFlip(),
			transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
			transforms.RandomRotation(10),
			transforms.ToTensor(),
			transforms.Normalize(mean, std),
		])
	else:
		transform = transforms.Compose([
			transforms.Resize((img_size, img_size)),
			transforms.ToTensor(),
			transforms.Normalize(mean, std),
		])
	return transform

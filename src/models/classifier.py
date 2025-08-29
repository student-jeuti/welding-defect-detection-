from typing import Tuple
import torch
import torch.nn as nn
import torchvision.models as models


def build_classifier(model_name: str, num_classes: int, pretrained: bool = True) -> Tuple[nn.Module, int]:
	model_name = model_name.lower()
	if model_name == "resnet18":
		model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
		in_features = model.fc.in_features
		model.fc = nn.Linear(in_features, num_classes)
		img_size = 224
	elif model_name == "resnet50":
		model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
		in_features = model.fc.in_features
		model.fc = nn.Linear(in_features, num_classes)
		img_size = 224
	elif model_name == "mobilenet_v3_small":
		model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
		# MobileNet V3 has a different classifier structure
		in_features = model.classifier[-1].in_features
		model.classifier[-1] = nn.Linear(in_features, num_classes)
		img_size = 224
	else:
		raise ValueError(f"Unsupported model: {model_name}")
	return model, img_size


def load_checkpoint(weights_path: str, model: nn.Module) -> nn.Module:
	state = torch.load(weights_path, map_location="cpu")
	if isinstance(state, dict) and "model_state" in state:
		model.load_state_dict(state["model_state"])
	else:
		model.load_state_dict(state)
	return model

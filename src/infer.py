import argparse
import os
from pathlib import Path
from typing import List

import torch
from PIL import Image
from torchvision import transforms

from src.models.classifier import build_classifier, load_checkpoint


def parse_args():
	parser = argparse.ArgumentParser(description="Inference for welding defect classifier")
	parser.add_argument("--weights", type=str, required=True)
	parser.add_argument("--image", type=str)
	parser.add_argument("--folder", type=str)
	parser.add_argument("--model", type=str, default="resnet18")
	parser.add_argument("--img_size", type=int, default=224)
	parser.add_argument("--topk", type=int, default=1)
	return parser.parse_args()


def get_files(folder: str) -> List[Path]:
	p = Path(folder)
	files = [f for f in p.iterdir() if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]]
	return sorted(files)


def main():
	args = parse_args()
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	# Build temporary model to load state and get class names
	model, _ = build_classifier(args.model, num_classes=1, pretrained=False)
	state = torch.load(args.weights, map_location="cpu")
	classes = state.get("classes") if isinstance(state, dict) else None
	if classes is None:
		raise RuntimeError("Saved checkpoint missing 'classes'. Train using src.train to include metadata.")
	model, _ = build_classifier(args.model, num_classes=len(classes), pretrained=False)
	model = load_checkpoint(args.weights, model)
	model.to(device).eval()

	mean = [0.485, 0.456, 0.406]
	std = [0.229, 0.224, 0.225]
	preprocess = transforms.Compose([
		transforms.Resize((args.img_size, args.img_size)),
		transforms.ToTensor(),
		transforms.Normalize(mean, std),
	])

	def predict_one(path: Path):
		img = Image.open(path).convert("RGB")
		t = preprocess(img).unsqueeze(0).to(device)
		with torch.no_grad():
			logits = model(t)
			probs = torch.softmax(logits, dim=1)
			vals, idxs = torch.topk(probs, k=args.topk, dim=1)
		return [(classes[i], float(v)) for v, i in zip(vals[0].cpu(), idxs[0].cpu())]

	targets = []
	if args.image:
		targets = [Path(args.image)]
	elif args.folder:
		targets = get_files(args.folder)
	else:
		raise ValueError("Provide --image or --folder")

	for p in targets:
		preds = predict_one(p)
		print(f"{p}: {preds}")


if __name__ == "__main__":
	main()

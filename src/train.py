import argparse
import os
from pathlib import Path
import time
import yaml

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.models.classifier import build_classifier
from src.utils.transforms import build_transforms
from src.utils.metrics import accuracy_from_logits, classification_report_from_outputs


def parse_args():
	parser = argparse.ArgumentParser(description="Train welding defect classifier")
	parser.add_argument("--data_root", type=str, required=True)
	parser.add_argument("--model", type=str, default="resnet18")
	parser.add_argument("--epochs", type=int, default=20)
	parser.add_argument("--batch_size", type=int, default=32)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--img_size", type=int, default=224)
	parser.add_argument("--out_dir", type=str, default="runs/classifier")
	parser.add_argument("--num_workers", type=int, default=4)
	parser.add_argument("--patience", type=int, default=5)
	return parser.parse_args()


def train_one_epoch(model, loader, criterion, optimizer, device):
	model.train()
	total_loss = 0.0
	total_acc = 0.0
	for images, targets in loader:
		images = images.to(device)
		targets = targets.to(device)
		optimizer.zero_grad()
		logits = model(images)
		loss = criterion(logits, targets)
		loss.backward()
		optimizer.step()
		total_loss += loss.item() * images.size(0)
		total_acc += accuracy_from_logits(logits, targets) * images.size(0)
	return total_loss / len(loader.dataset), total_acc / len(loader.dataset)


def evaluate(model, loader, criterion, device, collect_preds=False):
	model.eval()
	total_loss = 0.0
	total_acc = 0.0
	all_preds = []
	all_targets = []
	with torch.no_grad():
		for images, targets in loader:
			images = images.to(device)
			targets = targets.to(device)
			logits = model(images)
			loss = criterion(logits, targets)
			total_loss += loss.item() * images.size(0)
			total_acc += accuracy_from_logits(logits, targets) * images.size(0)
			if collect_preds:
				all_preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
				all_targets.extend(targets.cpu().tolist())
	avg_loss = total_loss / len(loader.dataset)
	avg_acc = total_acc / len(loader.dataset)
	return avg_loss, avg_acc, all_preds, all_targets


def main():
	args = parse_args()
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	out_dir = Path(args.out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)

	# Datasets and loaders
	train_tf = build_transforms(args.img_size, is_train=True)
	val_tf = build_transforms(args.img_size, is_train=False)
	train_dir = os.path.join(args.data_root, "train")
	val_dir = os.path.join(args.data_root, "val")
	train_ds = ImageFolder(train_dir, transform=train_tf)
	val_ds = ImageFolder(val_dir, transform=val_tf)

	model, expected_size = build_classifier(args.model, num_classes=len(train_ds.classes), pretrained=True)
	if expected_size != args.img_size:
		print(f"Warning: overriding model expected size {expected_size} with {args.img_size}")

	train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
	val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

	model = model.to(device)
	criterion = nn.CrossEntropyLoss()
	optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
	scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

	best_val_acc = 0.0
	epochs_no_improve = 0
	best_path = out_dir / "best.pt"
	last_path = out_dir / "last.pt"

	for epoch in range(1, args.epochs + 1):
		start = time.time()
		tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
		val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
		scheduler.step()

		is_best = val_acc > best_val_acc
		if is_best:
			best_val_acc = val_acc
			epochs_no_improve = 0
			to_save = {"model_state": model.state_dict(), "classes": train_ds.classes, "args": vars(args)}
			torch.save(to_save, best_path)
		else:
			epochs_no_improve += 1
			if epochs_no_improve >= args.patience:
				print("Early stopping")
				break

		# Always save last
		to_save = {"model_state": model.state_dict(), "classes": train_ds.classes, "args": vars(args)}
		torch.save(to_save, last_path)

		print(f"Epoch {epoch}/{args.epochs} | train_loss={tr_loss:.4f} acc={tr_acc:.4f} | val_loss={val_loss:.4f} acc={val_acc:.4f} | time={(time.time()-start):.1f}s")

	# Final evaluation report
	val_loss, val_acc, all_preds, all_targets = evaluate(model, val_loader, criterion, device, collect_preds=True)
	report = classification_report_from_outputs(all_preds, all_targets, train_ds.classes)
	with open(out_dir / "val_report.yaml", "w") as f:
		yaml.safe_dump(report, f)
	print(f"Best val acc: {best_val_acc:.4f}. Report saved to {out_dir/'val_report.yaml'}")


if __name__ == "__main__":
	main()

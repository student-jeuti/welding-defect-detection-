import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
	parser = argparse.ArgumentParser(description="Train YOLOv8 on welding defect dataset")
	parser.add_argument("--data", type=str, required=True, help="Path to dataset YAML (Ultralytics format)")
	parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base model or checkpoint path")
	parser.add_argument("--epochs", type=int, default=50)
	parser.add_argument("--imgsz", type=int, default=640)
	parser.add_argument("--batch", type=int, default=16)
	parser.add_argument("--project", type=str, default="runs/yolo")
	parser.add_argument("--name", type=str, default="exp")
	parser.add_argument("--device", type=str, default="", help="cuda device string, e.g. '0' or '0,1' or 'cpu'")
	return parser.parse_args()


def main():
	args = parse_args()
	Path(args.project).mkdir(parents=True, exist_ok=True)
	model = YOLO(args.model)
	model.train(
		data=args.data,
		epochs=args.epochs,
		imgsz=args.imgsz,
		batch=args.batch,
		project=args.project,
		name=args.name,
		device=args.device or None,
	)


if __name__ == "__main__":
	main()



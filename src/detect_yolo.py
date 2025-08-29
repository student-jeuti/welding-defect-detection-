import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
	parser = argparse.ArgumentParser(description="YOLO detection for welding defects")
	parser.add_argument("--model", type=str, default="yolov8n.pt")
	parser.add_argument("--source", type=str, required=True)
	parser.add_argument("--out_dir", type=str, default="runs/detect")
	parser.add_argument("--conf", type=float, default=0.25)
	return parser.parse_args()


def main():
	args = parse_args()
	out_dir = Path(args.out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)

	model = YOLO(args.model)
	results = model.predict(source=args.source, conf=args.conf, project=str(out_dir), name="yolo")
	print(f"Saved results to {out_dir}")


if __name__ == "__main__":
	main()

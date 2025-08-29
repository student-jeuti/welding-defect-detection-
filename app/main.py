from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from PIL import Image
import io
import torch
from torchvision import transforms
from ultralytics import YOLO

from src.models.classifier import build_classifier, load_checkpoint

app = FastAPI(title="Welding Defect Detection API")

_classifier_model = None
_classifier_classes = None
_classifier_tf = None
_detector = None


def _ensure_classifier(weights_path: str, model_name: str = "resnet18", img_size: int = 224):
	global _classifier_model, _classifier_classes, _classifier_tf
	if _classifier_model is not None:
		return
	state = torch.load(weights_path, map_location="cpu")
	_classifier_classes = state.get("classes")
	if _classifier_classes is None:
		raise RuntimeError("Classifier checkpoint missing classes metadata")
	_classifier_model, _ = build_classifier(model_name, num_classes=len(_classifier_classes), pretrained=False)
	_classifier_model = load_checkpoint(weights_path, _classifier_model)
	_classifier_model.eval()
	mean = [0.485, 0.456, 0.406]
	std = [0.229, 0.224, 0.225]
	_classifier_tf = transforms.Compose([
		transforms.Resize((img_size, img_size)),
		transforms.ToTensor(),
		transforms.Normalize(mean, std),
	])


def _ensure_detector(model_path: str = "yolov8n.pt"):
	global _detector
	if _detector is None:
		_detector = YOLO(model_path)


@app.post("/classify")
async def classify(file: UploadFile = File(...), weights: str = "runs/classifier/best.pt", model: str = "resnet18", img_size: int = 224):
	try:
		_ensure_classifier(weights, model, img_size)
		bytes_data = await file.read()
		img = Image.open(io.BytesIO(bytes_data)).convert("RGB")
		with torch.no_grad():
			inp = _classifier_tf(img).unsqueeze(0)
			probs = torch.softmax(_classifier_model(inp), dim=1)[0]
			conf, idx = torch.max(probs, dim=0)
			return {"label": _classifier_classes[int(idx)], "confidence": float(conf)}
	except Exception as e:
		return JSONResponse(status_code=400, content={"error": str(e)})


@app.post("/detect")
async def detect(file: UploadFile = File(...), model: str = "yolov8n.pt", conf: float = 0.25):
	try:
		_ensure_detector(model)
		bytes_data = await file.read()
		img = Image.open(io.BytesIO(bytes_data)).convert("RGB")
		results = _detector.predict(source=img, conf=conf, verbose=False)
		boxes = []
		if results and len(results) > 0:
			res = results[0]
			if res.boxes is not None:
				for b in res.boxes:
					xyxy = b.xyxy[0].tolist()
					score = float(b.conf[0]) if b.conf is not None else None
					cls_id = int(b.cls[0]) if b.cls is not None else None
					name = _detector.names.get(cls_id) if hasattr(_detector, "names") else str(cls_id)
					boxes.append({"bbox": xyxy, "score": score, "class_id": cls_id, "name": name})
		return {"detections": boxes}
	except Exception as e:
		return JSONResponse(status_code=400, content={"error": str(e)})

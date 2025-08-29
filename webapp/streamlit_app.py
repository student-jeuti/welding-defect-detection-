import io
import sys
from pathlib import Path

# Add src to Python path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import streamlit as st
from PIL import Image
import torch
from torchvision import transforms
from ultralytics import YOLO

from models.classifier import build_classifier, load_checkpoint


@st.cache_resource
def load_classifier(weights: str, model_name: str = "resnet18", img_size: int = 224):
	state = torch.load(weights, map_location="cpu")
	classes = state.get("classes")
	if classes is None:
		raise RuntimeError("Classifier checkpoint missing classes metadata")
	
	# Check if the saved model architecture matches the requested one
	saved_args = state.get("args", {})
	saved_model = saved_args.get("model", "resnet18")
	if saved_model != model_name:
		st.warning(f"⚠️ Saved model was trained with {saved_model}, but you selected {model_name}. This may cause errors.")
		# Use the saved model architecture instead
		model_name = saved_model
	
	model, _ = build_classifier(model_name, num_classes=len(classes), pretrained=False)
	model = load_checkpoint(weights, model)
	model.eval()
	mean = [0.485, 0.456, 0.406]
	std = [0.229, 0.224, 0.225]
	preprocess = transforms.Compose([
		transforms.Resize((img_size, img_size)),
		transforms.ToTensor(),
		transforms.Normalize(mean, std),
	])
	return model, classes, preprocess


@st.cache_resource
def load_detector(model_path: str = "yolov8n.pt"):
	return YOLO(model_path)


st.set_page_config(page_title="Welding Defect Detection", layout="wide")
st.title("Automated Welding Defect Detection (CNN + YOLO)")

with st.sidebar:
	st.header("Models")
	classifier_weights = st.text_input("Classifier weights", value="runs/classifier/best.pt")
	
	# Try to get the actual model architecture from the saved weights
	try:
		state = torch.load(classifier_weights, map_location="cpu")
		saved_args = state.get("args", {})
		saved_model = saved_args.get("model", "resnet18")
		model_index = {"resnet18": 0, "resnet50": 1, "mobilenet_v3_small": 2}.get(saved_model, 0)
	except:
		saved_model = "resnet18"
		model_index = 0
	
	classifier_name = st.selectbox("Classifier architecture", ["resnet18", "resnet50", "mobilenet_v3_small"], index=model_index)
	if 'saved_model' in locals():
		st.info(f"📋 Trained model: {saved_model}")
	
	classifier_imgsz = st.number_input("Classifier img size", min_value=64, max_value=512, value=224, step=32)

	detector_weights = st.text_input("YOLO weights", value="yolov8n.pt")
	det_conf = st.slider("YOLO confidence", min_value=0.05, max_value=0.95, value=0.25, step=0.05)

	load_btn = st.button("Load Models")

if load_btn:
	with st.spinner("Loading models..."):
		try:
			clf_model, clf_classes, clf_preproc = load_classifier(classifier_weights, classifier_name, classifier_imgsz)
			detector = load_detector(detector_weights)
			st.success("Models loaded")
		except Exception as e:
			st.error(f"Error loading models: {e}")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp"])

if uploaded is not None:
	img = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
	st.image(img, caption="Input Image", use_container_width=True)

	col1, col2 = st.columns(2)

	with col1:
		st.subheader("Classification")
		if 'clf_model' not in locals():
			st.info("Load models from sidebar first")
		else:
			inp = clf_preproc(img).unsqueeze(0)
			with torch.no_grad():
				probs = torch.softmax(clf_model(inp), dim=1)[0]
			conf, idx = torch.max(probs, dim=0)
			st.write({"label": clf_classes[int(idx)], "confidence": float(conf)})

	with col2:
		st.subheader("YOLO Detection")
		if 'detector' not in locals():
			st.info("Load models from sidebar first")
		else:
			results = detector.predict(source=img, conf=det_conf, verbose=False)
			if results and len(results) > 0:
				res = results[0]
				st.write(f"Detections: {len(res.boxes) if res.boxes is not None else 0}")
				st.image(res.plot(), caption="Detections", use_container_width=True)
			else:
				st.write("No detections")



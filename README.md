Automated Welding Defect Detection using Computer Vision and Deep Learning

Overview

This project provides a full pipeline to train and serve models for automatic detection and classification of welding defects using Computer Vision and Deep Learning.

Components

- Classification (Transfer Learning with CNN): Train a classifier to label images into defects such as cracks, porosity, incomplete fusion, etc.
- YOLOv8 Object Detection: Localize and classify defect regions within welds.
- Streamlit Web App: Simple UI to upload an image, run classification and detection, and view results.

Directory Structure

```
.
├── README.md
├── requirements.txt
├── src
│   ├── data
│   │   └── dataset.py
│   ├── models
│   │   └── classifier.py
│   └── utils
│       ├── metrics.py
│       ├── transforms.py
│       └── visualize.py
├── train_classifier.py
├── infer_classifier.py
├── yolo
│   ├── train_yolo.py
│   └── infer_yolo.py
└── webapp
    └── streamlit_app.py
```

Setup

1) Python 3.9+ recommended.
2) Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows PowerShell
pip install --upgrade pip
pip install -r requirements.txt
```

Dataset

- Classification expects an ImageFolder layout:

```
data/
  train/
    cracks/
    porosity/
    incomplete_fusion/
    ...
  val/
    cracks/
    porosity/
    incomplete_fusion/
    ...
```

- YOLO expects a dataset YAML (Ultralytics format) pointing to train/val images and labels. See Ultralytics docs for details. A minimal example is documented inline in `yolo/train_yolo.py`.

Training (Classifier)

```bash
python train_classifier.py --data_dir data --epochs 10 --batch_size 32 --model resnet18 --lr 3e-4 --img_size 224 --output_dir runs/classifier
```

Inference (Classifier)

```bash
python infer_classifier.py --checkpoint runs/classifier/best.pt --image path/to/image.jpg --img_size 224
```

Training (YOLOv8)

```bash
python yolo/train_yolo.py --data yolo/dataset.yaml --model yolov8n.pt --epochs 50 --imgsz 640 --project runs/yolo
```

Inference (YOLOv8)

```bash
python yolo/infer_yolo.py --weights runs/yolo/weights/best.pt --source path/to/image_or_dir --imgsz 640 --conf 0.25 --save
```

Web App

```bash
streamlit run webapp/streamlit_app.py
```

Notes

- For CUDA support, install PyTorch following the official instructions matching your GPU/driver.
- Adjust hyperparameters to your dataset scale and class balance.
- The code is written for clarity and extensibility; feel free to customize.

## Automated Welding Defect Detection (CNN + YOLO)

This project provides a complete pipeline for welding defect detection and classification using transfer learning (PyTorch) and YOLO-based localization, plus a FastAPI service for deployment.

### Features
- CNN classifier (transfer learning) for defects: cracks, porosity, incomplete fusion, etc.
- Augmentations and preprocessing for robust training
- Training with metrics, early stopping, checkpointing
- Inference on single image or folders
- YOLO detection for defect localization (Ultralytics)
- FastAPI web service endpoints for classification and detection

### Project Structure
```
.
├─ data/
│  ├─ train/  # class-subfolders
│  ├─ val/    # class-subfolders
│  └─ test/   # optional
├─ src/
│  ├─ datasets/
│  │  └─ weld_dataset.py
│  ├─ models/
│  │  └─ classifier.py
│  ├─ utils/
│  │  ├─ metrics.py
│  │  └─ transforms.py
│  ├─ train.py
│  ├─ infer.py
│  └─ detect_yolo.py
└─ app/
   └─ main.py
```

### Setup
1. Create and activate a virtual environment (Windows PowerShell):
```powershell
python -m venv .venv
. .venv\Scripts\Activate.ps1
```
2. Install dependencies:
```powershell
pip install -r requirements.txt
```
Note: For `torch` on Windows, you may optionally install via the official index for your CUDA/CPU: see PyTorch website.

### Prepare Data
Organize images into class subfolders (ImageFolder-style):
```
data/
  train/
    cracks/
    porosity/
    incomplete_fusion/
  val/
    cracks/
    porosity/
    incomplete_fusion/
```

### Train
```powershell
python -m src.train --data_root data --model resnet18 --epochs 20 --batch_size 32 --img_size 224 --out_dir runs/classifier
```

### Inference (Classifier)
- Single image:
```powershell
python -m src.infer --weights runs/classifier/best.pt --image path/to/img.jpg --img_size 224
```
- Folder batch:
```powershell
python -m src.infer --weights runs/classifier/best.pt --folder path/to/images --img_size 224
```

### Detection (YOLO)
```powershell
python -m src.detect_yolo --model yolov8n.pt --source path/to/images_or_video --out_dir runs/detect
```
Use your fine-tuned YOLO weights by passing `--model path/to/best.pt`.

### API
Run the service:
```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Endpoints:
- POST `/classify` (image file)
- POST `/detect` (image file)

### License
MIT

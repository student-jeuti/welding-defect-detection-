#!/usr/bin/env python3
"""
Dataset download and preparation script for welding defect detection.
Downloads datasets and converts them to the required format for both CNN classification and YOLO detection.
"""

import os
import sys
import argparse
import zipfile
import requests
from pathlib import Path
import shutil
import random
from typing import List, Tuple
import yaml

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

try:
    from PIL import Image
    import numpy as np
except ImportError:
    print("Please install required packages: pip install pillow numpy")
    sys.exit(1)


def download_file(url: str, filename: str) -> bool:
    """Download a file from URL with progress bar."""
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        block_size = 8192
        
        with open(filename, 'wb') as f:
            downloaded = 0
            for data in response.iter_content(block_size):
                f.write(data)
                downloaded += len(data)
                if total_size > 0:
                    percent = (downloaded / total_size) * 100
                    print(f"\rDownloading: {percent:.1f}%", end='', flush=True)
        print()
        return True
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        return False


def extract_zip(zip_path: str, extract_to: str) -> bool:
    """Extract zip file to directory."""
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        return True
    except Exception as e:
        print(f"Error extracting {zip_path}: {e}")
        return False


def prepare_classification_dataset(source_dir: str, output_dir: str, train_split: float = 0.8):
    """Prepare classification dataset from source directory."""
    output_path = Path(output_dir)
    train_path = output_path / "train"
    val_path = output_path / "val"
    
    # Create directories
    train_path.mkdir(parents=True, exist_ok=True)
    val_path.mkdir(parents=True, exist_ok=True)
    
    source_path = Path(source_dir)
    classes = [d for d in source_path.iterdir() if d.is_dir()]
    
    print(f"Found {len(classes)} classes: {[c.name for c in classes]}")
    
    for class_dir in classes:
        class_name = class_dir.name
        
        # Create class directories
        (train_path / class_name).mkdir(exist_ok=True)
        (val_path / class_name).mkdir(exist_ok=True)
        
        # Get all images in class
        images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.jpeg")) + list(class_dir.glob("*.png"))
        random.shuffle(images)
        
        # Split into train/val
        split_idx = int(len(images) * train_split)
        train_images = images[:split_idx]
        val_images = images[split_idx:]
        
        print(f"Class {class_name}: {len(train_images)} train, {len(val_images)} val")
        
        # Copy train images
        for img_path in train_images:
            shutil.copy2(img_path, train_path / class_name / img_path.name)
        
        # Copy val images
        for img_path in val_images:
            shutil.copy2(img_path, val_path / class_name / img_path.name)


def download_kaggle_dataset(dataset_name: str, output_dir: str):
    """Download dataset from Kaggle (requires kaggle CLI)."""
    try:
        import subprocess
        result = subprocess.run([
            "kaggle", "datasets", "download", "-d", dataset_name, 
            "--unzip", "-p", output_dir
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"Successfully downloaded {dataset_name}")
            return True
        else:
            print(f"Error downloading {dataset_name}: {result.stderr}")
            return False
    except FileNotFoundError:
        print("Kaggle CLI not found. Install with: pip install kaggle")
        print("Then configure with: kaggle config set-credentials")
        return False


def create_sample_dataset(output_dir: str, num_samples: int = 100):
    """Create a small synthetic dataset for testing."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create sample classes
    classes = ["cracks", "porosity", "incomplete_fusion", "undercut"]
    
    for class_name in classes:
        class_dir = output_path / class_name
        class_dir.mkdir(exist_ok=True)
        
        # Create synthetic images (simple colored rectangles)
        for i in range(num_samples // len(classes)):
            # Create a simple synthetic image
            img = Image.new('RGB', (224, 224), color=(random.randint(100, 200), 
                                                      random.randint(100, 200), 
                                                      random.randint(100, 200)))
            
            # Add some "defect-like" patterns
            pixels = img.load()
            for x in range(0, 224, 10):
                for y in range(0, 224, 10):
                    if random.random() < 0.1:  # 10% chance of defect pixel
                        pixels[x, y] = (random.randint(0, 50), random.randint(0, 50), random.randint(0, 50))
            
            img.save(class_dir / f"sample_{i:03d}.jpg")
    
    print(f"Created sample dataset with {num_samples} images in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Download and prepare welding defect datasets")
    parser.add_argument("--output", type=str, default="data", help="Output directory")
    parser.add_argument("--dataset", type=str, choices=["sample", "kaggle", "custom"], 
                       default="sample", help="Dataset source")
    parser.add_argument("--kaggle-dataset", type=str, help="Kaggle dataset name (e.g., 'username/dataset-name')")
    parser.add_argument("--source-dir", type=str, help="Source directory for custom dataset")
    parser.add_argument("--format", type=str, choices=["classification", "yolo"], 
                       default="classification", help="Output format")
    parser.add_argument("--train-split", type=float, default=0.8, help="Train/validation split ratio")
    parser.add_argument("--num-samples", type=int, default=100, help="Number of samples for synthetic dataset")
    
    args = parser.parse_args()
    
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if args.dataset == "sample":
        print("Creating sample synthetic dataset...")
        create_sample_dataset(str(output_path), args.num_samples)
        
    elif args.dataset == "kaggle":
        if not args.kaggle_dataset:
            print("Please provide --kaggle-dataset argument")
            return
        print(f"Downloading Kaggle dataset: {args.kaggle_dataset}")
        if download_kaggle_dataset(args.kaggle_dataset, str(output_path)):
            print("Dataset downloaded successfully")
        else:
            print("Failed to download dataset")
            
    elif args.dataset == "custom":
        if not args.source_dir:
            print("Please provide --source-dir argument")
            return
        print(f"Preparing custom dataset from: {args.source_dir}")
        prepare_classification_dataset(args.source_dir, str(output_path), args.train_split)
    
    if args.format == "classification":
        print(f"\nClassification dataset ready at: {output_path}")
        print("Directory structure:")
        print("  data/")
        print("    train/")
        print("      class1/")
        print("      class2/")
        print("    val/")
        print("      class1/")
        print("      class2/")
        
    elif args.format == "yolo":
        print(f"\nYOLO dataset ready at: {output_path}")
        print("Note: You'll need to create YOLO annotations (.txt files) for detection")
        print("Use tools like LabelImg, CVAT, or Roboflow to create annotations")
    
    print(f"\nNext steps:")
    print(f"1. For classification: python -m src.train --data_root {args.output} --epochs 20")
    print(f"2. For YOLO: Edit yolo/dataset.yaml and run: python yolo/train_yolo.py --data yolo/dataset.yaml")


if __name__ == "__main__":
    main()

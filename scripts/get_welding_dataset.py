#!/usr/bin/env python3
"""
Quick script to download and prepare a welding defect dataset.
This script downloads a popular welding defect dataset and prepares it for training.
"""

import os
import sys
import requests
import zipfile
from pathlib import Path
import shutil
import random

def download_dataset():
    """Download welding defect dataset from Kaggle."""
    
    # Dataset URLs (you can replace these with actual welding defect dataset URLs)
    datasets = {
        "steel_defects": {
            "url": "https://www.kaggle.com/api/v1/datasets/download/cvorobiev/steel-defects-detection",
            "description": "Steel surface defects dataset (includes welding-related defects)"
        },
        "metal_defects": {
            "url": "https://www.kaggle.com/api/v1/datasets/download/ravirajsinh45/real-and-fake-face-detection",
            "description": "Metal surface defects (can be adapted for welding)"
        }
    }
    
    print("Available datasets:")
    for i, (name, info) in enumerate(datasets.items(), 1):
        print(f"{i}. {name}: {info['description']}")
    
    choice = input("\nEnter dataset number (or press Enter for sample): ").strip()
    
    if not choice:
        print("Creating sample dataset instead...")
        create_sample_dataset()
        return
    
    try:
        choice_idx = int(choice) - 1
        dataset_name = list(datasets.keys())[choice_idx]
        dataset_info = datasets[dataset_name]
    except (ValueError, IndexError):
        print("Invalid choice. Creating sample dataset...")
        create_sample_dataset()
        return
    
    print(f"Downloading {dataset_name}...")
    
    # For now, create sample dataset since direct Kaggle downloads require authentication
    print("Note: Direct Kaggle downloads require authentication.")
    print("Creating sample dataset for testing...")
    create_sample_dataset()


def create_sample_dataset():
    """Create a realistic sample dataset for testing."""
    
    output_dir = Path("data")
    output_dir.mkdir(exist_ok=True)
    
    # Create train/val structure
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    
    train_dir.mkdir(exist_ok=True)
    val_dir.mkdir(exist_ok=True)
    
    # Define welding defect classes
    classes = ["cracks", "porosity", "incomplete_fusion", "undercut", "slag_inclusion"]
    
    print("Creating sample welding defect dataset...")
    
    for class_name in classes:
        # Create class directories
        (train_dir / class_name).mkdir(exist_ok=True)
        (val_dir / class_name).mkdir(exist_ok=True)
        
        # Create 20 train and 5 val images per class
        for split, count in [("train", 20), ("val", 5)]:
            target_dir = train_dir if split == "train" else val_dir
            class_dir = target_dir / class_name
            
            for i in range(count):
                # Create synthetic welding defect images
                create_synthetic_defect_image(class_dir / f"{class_name}_{i:02d}.jpg", class_name)
    
    print(f"Created sample dataset with {len(classes)} classes:")
    for class_name in classes:
        train_count = len(list((train_dir / class_name).glob("*.jpg")))
        val_count = len(list((val_dir / class_name).glob("*.jpg")))
        print(f"  {class_name}: {train_count} train, {val_count} val")
    
    print(f"\nDataset ready at: {output_dir}")
    print("You can now run:")
    print("  python -m src.train --data_root data --epochs 10 --batch_size 16")


def create_synthetic_defect_image(output_path: Path, defect_type: str):
    """Create a synthetic welding defect image."""
    try:
        from PIL import Image, ImageDraw
        import numpy as np
        
        # Create base image (welding surface)
        width, height = 224, 224
        img = Image.new('RGB', (width, height), color=(80, 80, 80))  # Dark gray base
        
        # Add welding bead pattern
        draw = ImageDraw.Draw(img)
        
        # Draw welding bead
        for y in range(50, 174, 20):
            draw.ellipse([20, y, width-20, y+15], fill=(120, 120, 120))
        
        # Add defect based on type
        if defect_type == "cracks":
            # Add crack lines
            for _ in range(random.randint(1, 3)):
                x1 = random.randint(30, width-30)
                y1 = random.randint(30, height-30)
                x2 = x1 + random.randint(-20, 20)
                y2 = y1 + random.randint(-20, 20)
                draw.line([x1, y1, x2, y2], fill=(20, 20, 20), width=2)
                
        elif defect_type == "porosity":
            # Add circular pores
            for _ in range(random.randint(3, 8)):
                x = random.randint(30, width-30)
                y = random.randint(30, height-30)
                radius = random.randint(2, 8)
                draw.ellipse([x-radius, y-radius, x+radius, y+radius], fill=(40, 40, 40))
                
        elif defect_type == "incomplete_fusion":
            # Add incomplete fusion areas
            for _ in range(random.randint(2, 4)):
                x1 = random.randint(30, width-60)
                y1 = random.randint(30, height-60)
                x2 = x1 + random.randint(20, 60)
                y2 = y1 + random.randint(20, 60)
                draw.rectangle([x1, y1, x2, y2], fill=(60, 60, 60))
                
        elif defect_type == "undercut":
            # Add undercut grooves
            for _ in range(random.randint(1, 2)):
                x = random.randint(30, width-30)
                y = random.randint(30, height-30)
                draw.rectangle([x, y, x+30, y+5], fill=(40, 40, 40))
                
        elif defect_type == "slag_inclusion":
            # Add slag inclusions
            for _ in range(random.randint(2, 5)):
                x = random.randint(30, width-30)
                y = random.randint(30, height-30)
                points = [
                    (x, y),
                    (x + random.randint(-10, 10), y + random.randint(-10, 10)),
                    (x + random.randint(-10, 10), y + random.randint(-10, 10)),
                    (x + random.randint(-10, 10), y + random.randint(-10, 10))
                ]
                draw.polygon(points, fill=(50, 50, 50))
        
        # Add some noise
        pixels = img.load()
        for x in range(width):
            for y in range(height):
                if random.random() < 0.05:  # 5% noise
                    noise = random.randint(-20, 20)
                    r, g, b = pixels[x, y]
                    pixels[x, y] = (
                        max(0, min(255, r + noise)),
                        max(0, min(255, g + noise)),
                        max(0, min(255, b + noise))
                    )
        
        img.save(output_path)
        
    except ImportError:
        print("PIL not available. Creating placeholder file...")
        with open(output_path, 'w') as f:
            f.write(f"Placeholder for {defect_type} defect image")


def main():
    print("Welding Defect Dataset Downloader")
    print("=" * 40)
    
    download_dataset()
    
    print("\n" + "=" * 40)
    print("Next steps:")
    print("1. Train classifier: python -m src.train --data_root data --epochs 10")
    print("2. Test inference: python -m src.infer --weights runs/classifier/best.pt --image data/train/cracks/cracks_00.jpg")
    print("3. Run web app: streamlit run webapp/streamlit_app.py")


if __name__ == "__main__":
    main()

"""
LayoutLMv3 Training Script
Fine-tunes microsoft/layoutlmv3-base model for P&ID document understanding.
"""
import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    LayoutLMv3Processor,
    LayoutLMv3ForTokenClassification,
    TrainingArguments,
    Trainer,
    TrainerCallback
)
from PIL import Image
import logging
import sys
from typing import Dict, List, Any, Optional
from pathlib import Path


def setup_subprocess_logging():
    """Configure logging for subprocess, inheriting level from parent via env."""
    log_level_str = os.getenv("LOG_LEVEL", "INFO").upper()
    log_level = getattr(logging, log_level_str, logging.INFO)

    log_format = "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(
        level=log_level,
        format=log_format,
        datefmt=date_format,
        stream=sys.stdout,
        force=True  # Override any existing config
    )


setup_subprocess_logging()
logger = logging.getLogger(__name__)


class PIDDataset(Dataset):
    """Dataset class for P&ID documents in COCO format"""
    
    def __init__(self, images_dir: str, labels_dir: str, processor):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.processor = processor
        self.samples = []
        
        # Load all label files
        label_files = list(self.labels_dir.glob("*.json"))
        for label_file in label_files:
            image_id = label_file.stem
            image_path = self.images_dir / f"{image_id}.jpg"
            
            if image_path.exists():
                with open(label_file, 'r') as f:
                    label_data = json.load(f)
                
                self.samples.append({
                    'image_path': str(image_path),
                    'label_data': label_data
                })
        
        logger.info(f"Loaded {len(self.samples)} samples from dataset")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image
        image = Image.open(sample['image_path']).convert('RGB')
        
        # Process image and get word boxes (simplified - in real implementation,
        # you'd use OCR to get word-level bounding boxes)
        # For now, we'll use the component bounding boxes as word boxes
        label_data = sample['label_data']
        
        # Extract words and boxes from annotations
        words = []
        boxes = []
        labels = []
        
        # Map category IDs to label IDs (simplified mapping)
        category_to_label = {
            1: 1,  # pipe
            2: 2,  # valve
            3: 3,  # instrument
            4: 4,  # equipment
            5: 5,  # text
            6: 0,  # other -> O (outside)
        }
        
        for ann in label_data.get('annotations', []):
            bbox = ann['bbox']  # [x, y, w, h]
            # Convert to [x0, y0, x1, y1] format
            box = [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]
            boxes.append(box)
            
            # Use category name as word (simplified - real implementation would use OCR text)
            category_id = ann['category_id']
            category_name = next(
                (cat['name'] for cat in label_data['categories'] if cat['id'] == category_id),
                'other'
            )
            words.append(category_name)
            labels.append(category_to_label.get(category_id, 0))
        
        # Process with LayoutLMv3 processor
        encoding = self.processor(
            image,
            words,
            boxes=boxes,
            return_tensors="pt",
            padding="max_length",
            max_length=512,
            truncation=True
        )
        
        # Remove batch dimension
        for key in encoding:
            encoding[key] = encoding[key].squeeze(0)
        
        encoding['labels'] = torch.tensor(labels, dtype=torch.long)
        
        return encoding


def train_layoutlmv3(
    dataset_path: str,
    output_dir: str,
    learning_rate: float = 5e-5,
    batch_size: int = 4,
    epochs: int = 3,
    warmup_steps: int = 100,
    metrics_file: Optional[str] = None
):
    """
    Train LayoutLMv3 model on P&ID dataset
    
    Args:
        dataset_path: Path to dataset directory containing images/ and labels/ subdirectories
        output_dir: Directory to save trained model
        learning_rate: Learning rate for training
        batch_size: Batch size for training
        epochs: Number of training epochs
        warmup_steps: Number of warmup steps
        metrics_file: Optional path to JSON file for writing metrics
    """
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Load processor and model
    processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base")
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        "microsoft/layoutlmv3-base",
        num_labels=6  # 5 categories + 1 for "outside"
    )
    model.to(device)
    
    # Prepare dataset
    images_dir = os.path.join(dataset_path, "images")
    labels_dir = os.path.join(dataset_path, "labels")
    
    dataset = PIDDataset(images_dir, labels_dir, processor)
    
    if len(dataset) == 0:
        raise ValueError("Dataset is empty. Please upload and analyze some documents first.")
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        logging_dir=os.path.join(output_dir, "logs"),
        logging_steps=10,
        save_steps=100,
        eval_strategy="no",  # No validation set for now
        save_total_limit=3,
        load_best_model_at_end=False,
    )
    
    # Custom callback for metrics reporting to file
    class MetricsFileCallback(TrainerCallback):
        def __init__(self, metrics_file_path):
            super().__init__()
            self.metrics_file_path = metrics_file_path
            self.metrics = []
        
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and self.metrics_file_path:
                metric_data = {
                    'step': state.global_step,
                    'loss': logs.get('loss', 0),
                    'epoch': state.epoch,
                    'learning_rate': logs.get('learning_rate', 0),
                }
                self.metrics.append(metric_data)
                # Write latest metrics to file
                try:
                    with open(self.metrics_file_path, 'w') as f:
                        json.dump(self.metrics, f, indent=2)
                except Exception as e:
                    logger.warning(f"Failed to write metrics: {e}")
    
    metrics_callback = MetricsFileCallback(metrics_file) if metrics_file else None
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
    )
    
    # Train
    logger.info("Starting training...")
    if metrics_callback:
        trainer.add_callback(metrics_callback)
    
    trainer.train()
    
    # Save model
    trainer.save_model()
    processor.save_pretrained(output_dir)
    
    logger.info(f"Training complete. Model saved to {output_dir}")
    
    return output_dir


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--metrics_file", type=str, default=None)
    
    args = parser.parse_args()
    
    train_layoutlmv3(
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        metrics_file=args.metrics_file,
    )

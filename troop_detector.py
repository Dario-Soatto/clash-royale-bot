import os
import cv2
import numpy as np
from PIL import ImageGrab
import matplotlib.pyplot as plt
from pathlib import Path
import yaml

class TroopDetector:
    def __init__(self, model_path=None, yaml_path=None):
        """
        Initialize the troop detector
        
        Args:
            model_path: Path to trained YOLOv8 model (None for training mode)
            yaml_path: Path to dataset YAML file
        """
        self.model_path = model_path
        self.yaml_path = yaml_path
        self.model = None
        self.class_names = []
        
        # Game area coordinates (you may need to adjust these)
        self.game_area = {
            'x1': 1090,  # Left boundary
            'y1': 156,   # Top boundary  
            'x2': 2000,  # Right boundary
            'y2': 1796   # Bottom boundary
        }
        
        # Load class names if YAML is provided
        if yaml_path and os.path.exists(yaml_path):
            self.load_class_names()
    
    def load_class_names(self):
        """Load class names from dataset YAML file"""
        try:
            with open(self.yaml_path, 'r') as f:
                data = yaml.safe_load(f)
                self.class_names = data.get('names', [])
            print(f"Loaded {len(self.class_names)} class names")
        except Exception as e:
            print(f"Error loading class names: {e}")
    
    def install_dependencies(self):
        """Install required packages for YOLOv8"""
        import subprocess
        import sys
        
        packages = [
            "ultralytics",
            "torch",
            "torchvision", 
            "torchaudio",
            "pyyaml"
        ]
        
        for package in packages:
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])
                print(f"✅ Installed {package}")
            except subprocess.CalledProcessError as e:
                print(f"❌ Failed to install {package}: {e}")
    
    def setup_training_environment(self):
        """Set up the training environment and verify dataset"""
        try:
            from ultralytics import YOLO
            print("✅ Ultralytics YOLOv8 is available")
            
            # Verify dataset structure
            if self.yaml_path and os.path.exists(self.yaml_path):
                print("✅ Dataset YAML found")
                self.verify_dataset_structure()
            else:
                print("❌ Dataset YAML not found")
                
        except ImportError:
            print("❌ YOLOv8 not installed. Run install_dependencies() first")
    
    def verify_dataset_structure(self):
        """Verify that the dataset structure is correct"""
        with open(self.yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        
        # Check paths
        for split in ['train', 'val', 'test']:
            if split in data:
                path = data[split]
                if os.path.exists(path):
                    print(f"✅ {split} images found: {path}")
                    
                    # Check for corresponding labels
                    labels_path = path.replace('images', 'labels')
                    if os.path.exists(labels_path):
                        print(f"✅ {split} labels found: {labels_path}")
                    else:
                        print(f"❌ {split} labels not found: {labels_path}")
                else:
                    print(f"❌ {split} path not found: {path}")
        
        print(f"✅ Dataset has {data.get('nc', 0)} classes")
    
    def train_model(self, epochs=100, imgsz=640, batch_size=16, model_size='n'):
        """
        Train YOLOv8 model on the troop dataset
        
        Args:
            epochs: Number of training epochs
            imgsz: Image size for training
            batch_size: Batch size
            model_size: YOLOv8 model size ('n', 's', 'm', 'l', 'x')
        """
        try:
            from ultralytics import YOLO
            
            # Initialize model
            model = YOLO(f'yolov8{model_size}.pt')
            print(f"🚀 Starting training with YOLOv8{model_size}")
            
            # Train the model
            results = model.train(
                data=self.yaml_path,
                epochs=epochs,
                imgsz=imgsz,
                batch=batch_size,
                save=True,
                project='clash_royale_training',
                name='troop_detector',
                verbose=True
            )
            
            print("✅ Training completed!")
            print(f"📁 Results saved in: {results.save_dir}")
            
            # Save the best model path
            self.model_path = os.path.join(results.save_dir, 'weights', 'best.pt')
            print(f"🎯 Best model saved: {self.model_path}")
            
            return results
            
        except ImportError:
            print("❌ YOLOv8 not installed. Run install_dependencies() first")
        except Exception as e:
            print(f"❌ Training failed: {e}")
    
    def load_trained_model(self, model_path=None):
        """Load a trained YOLOv8 model for inference"""
        try:
            from ultralytics import YOLO
            
            path = model_path or self.model_path
            if not path or not os.path.exists(path):
                print("❌ Model path not found. Train a model first.")
                return False
            
            self.model = YOLO(path)
            print(f"✅ Model loaded: {path}")
            return True
            
        except ImportError:
            print("❌ YOLOv8 not installed. Run install_dependencies() first")
            return False
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            return False
    
    def take_screenshot(self):
        """Take screenshot and extract game area"""
        screenshot = ImageGrab.grab()
        screenshot_cv = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        
        # Extract game area
        game_area = screenshot_cv[
            self.game_area['y1']:self.game_area['y2'],
            self.game_area['x1']:self.game_area['x2']
        ]
        
        return game_area
    
    def detect_troops(self, image=None, confidence=0.5):
        """
        Detect troops in the game area
        
        Args:
            image: Image to analyze (if None, takes screenshot)
            confidence: Confidence threshold for detections
            
        Returns:
            List of detections with format:
            [{'class': 'ally_knight', 'confidence': 0.85, 'bbox': [x1,y1,x2,y2], 'center': [x,y]}]
        """
        if not self.model:
            print("❌ No model loaded. Load a trained model first.")
            return []
        
        # Get image
        if image is None:
            image = self.take_screenshot()
        
        # Run inference
        results = self.model(image, conf=confidence, verbose=False)
        
        # Parse results
        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    # Extract box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    
                    # Get class name
                    class_name = self.class_names[cls] if cls < len(self.class_names) else f"class_{cls}"
                    
                    # Calculate center
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)
                    
                    detection = {
                        'class': class_name,
                        'confidence': float(conf),
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'center': [center_x, center_y],
                        'size': [int(x2-x1), int(y2-y1)]
                    }
                    detections.append(detection)
        
        return detections
    
    def visualize_detections(self, image, detections, save_path=None):
        """
        Visualize detections on the image
        
        Args:
            image: Input image
            detections: List of detections from detect_troops()
            save_path: Optional path to save the visualization
        """
        vis_image = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class']
            confidence = det['confidence']
            
            # Choose color based on ally/enemy
            if 'ally_' in class_name:
                color = (0, 255, 0)  # Green for allies
            else:
                color = (0, 0, 255)  # Red for enemies
            
            # Draw bounding box
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(vis_image, (x1, y1-label_size[1]-5), (x1+label_size[0], y1), color, -1)
            cv2.putText(vis_image, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            
            # Draw center point
            center_x, center_y = det['center']
            cv2.circle(vis_image, (center_x, center_y), 3, color, -1)
        
        # Save if requested
        if save_path:
            cv2.imwrite(save_path, vis_image)
            print(f"💾 Visualization saved: {save_path}")
        
        return vis_image
    
    def get_troop_state(self):
        """
        Get current troop state for RL environment
        
        Returns:
            Dictionary with ally and enemy troop positions and types
        """
        detections = self.detect_troops()
        
        state = {
            'ally_troops': [],
            'enemy_troops': [],
            'total_troops': len(detections)
        }
        
        for det in detections:
            troop_info = {
                'type': det['class'],
                'position': det['center'],
                'confidence': det['confidence'],
                'size': det['size']
            }
            
            if 'ally_' in det['class']:
                state['ally_troops'].append(troop_info)
            else:
                state['enemy_troops'].append(troop_info)
        
        return state
    
    def analyze_battlefield(self):
        """
        Provide a high-level analysis of the current battlefield
        """
        state = self.get_troop_state()
        
        analysis = {
            'ally_count': len(state['ally_troops']),
            'enemy_count': len(state['enemy_troops']),
            'total_troops': state['total_troops'],
            'ally_types': list(set([t['type'] for t in state['ally_troops']])),
            'enemy_types': list(set([t['type'] for t in state['enemy_troops']])),
        }
        
        # Calculate average positions
        if state['ally_troops']:
            ally_positions = [t['position'] for t in state['ally_troops']]
            analysis['ally_center'] = [
                int(np.mean([p[0] for p in ally_positions])),
                int(np.mean([p[1] for p in ally_positions]))
            ]
        
        if state['enemy_troops']:
            enemy_positions = [t['position'] for t in state['enemy_troops']]
            analysis['enemy_center'] = [
                int(np.mean([p[0] for p in enemy_positions])),
                int(np.mean([p[1] for p in enemy_positions]))
            ]
        
        return analysis

def create_training_script():
    """Create a standalone training script"""
    script_content = '''#!/usr/bin/env python3
"""
Clash Royale Troop Detection Training Script
"""

from troop_detector import TroopDetector
import argparse

def main():
    parser = argparse.ArgumentParser(description='Train Clash Royale troop detector')
    parser.add_argument('--yaml', required=True, help='Path to dataset YAML file')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--size', default='n', choices=['n','s','m','l','x'], help='Model size')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = TroopDetector(yaml_path=args.yaml)
    
    # Install dependencies if needed
    print("🔧 Checking dependencies...")
    detector.install_dependencies()
    
    # Setup training environment
    print("🔧 Setting up training environment...")
    detector.setup_training_environment()
    
    # Train model
    print("🚀 Starting training...")
    results = detector.train_model(
        epochs=args.epochs,
        batch_size=args.batch,
        model_size=args.size,
        imgsz=args.imgsz
    )
    
    print("✅ Training complete!")

if __name__ == "__main__":
    main()
'''
    
    with open('train_troops.py', 'w') as f:
        f.write(script_content)
    
    print("📝 Created training script: train_troops.py")

def test_troop_detection():
    """Test the troop detection system"""
    # This assumes you have a trained model
    model_path = "clash_royale_training/troop_detector/weights/best.pt"
    yaml_path = "path/to/your/dataset.yaml"  # Update this path
    
    detector = TroopDetector(model_path=model_path, yaml_path=yaml_path)
    
    if detector.load_trained_model():
        print("🔍 Taking screenshot and detecting troops...")
        
        # Detect troops
        detections = detector.detect_troops()
        print(f"Found {len(detections)} troops")
        
        # Print detections
        for det in detections:
            print(f"  {det['class']}: {det['confidence']:.2f} at {det['center']}")
        
        # Get battlefield analysis
        analysis = detector.analyze_battlefield()
        print(f"\n📊 Battlefield Analysis:")
        print(f"  Ally troops: {analysis['ally_count']}")
        print(f"  Enemy troops: {analysis['enemy_count']}")
        print(f"  Ally types: {analysis.get('ally_types', [])}")
        print(f"  Enemy types: {analysis.get('enemy_types', [])}")
        
        # Visualize
        image = detector.take_screenshot()
        vis_image = detector.visualize_detections(image, detections, "troop_detection_result.png")
        
        return detections, analysis
    else:
        print("❌ Could not load model for testing")

if __name__ == "__main__":
    print("🎮 Clash Royale Troop Detector")
    print("This module provides troop detection capabilities for your RL bot")
    print("Use the following workflow:")
    print("1. detector.install_dependencies()")
    print("2. detector.setup_training_environment()")  
    print("3. detector.train_model()")
    print("4. detector.load_trained_model()")
    print("5. detector.detect_troops()")
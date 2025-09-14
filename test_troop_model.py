"""
Test script for the trained Clash Royale troop detection model
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import random
from troop_detector import TroopDetector

class ModelTester:
    def __init__(self, model_path, yaml_path, test_images_dir):
        """
        Initialize the model tester
        
        Args:
            model_path: Path to the trained model (.pt file)
            yaml_path: Path to dataset YAML file
            test_images_dir: Directory containing test images
        """
        self.model_path = model_path
        self.yaml_path = yaml_path
        self.test_images_dir = test_images_dir
        
        # Initialize detector
        self.detector = TroopDetector(model_path=model_path, yaml_path=yaml_path)
        
        # Load model
        if not self.detector.load_trained_model():
            raise Exception("Failed to load trained model")
        
        print(f"✅ Model loaded successfully!")
        print(f"📁 Test images directory: {test_images_dir}")
    
    def get_random_test_images(self, num_images=10):
        """Get random test images"""
        image_files = [f for f in os.listdir(self.test_images_dir) if f.endswith('.jpg')]
        
        if len(image_files) < num_images:
            print(f"Warning: Only {len(image_files)} test images available")
            num_images = len(image_files)
        
        selected_images = random.sample(image_files, num_images)
        return selected_images
    
    def load_ground_truth(self, image_name):
        """Load ground truth labels for an image"""
        label_file = image_name.replace('.jpg', '.txt')
        label_path = os.path.join(self.test_images_dir.replace('images', 'labels'), label_file)
        
        ground_truth = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        ground_truth.append({
                            'class_id': class_id,
                            'x_center': x_center,
                            'y_center': y_center,
                            'width': width,
                            'height': height
                        })
        
        return ground_truth
    
    def convert_yolo_to_bbox(self, yolo_coords, img_width, img_height):
        """Convert YOLO format to bounding box coordinates"""
        x_center, y_center, width, height = yolo_coords
        
        x1 = int((x_center - width/2) * img_width)
        y1 = int((y_center - height/2) * img_height)
        x2 = int((x_center + width/2) * img_width)
        y2 = int((y_center + height/2) * img_height)
        
        return [x1, y1, x2, y2]
    
    def test_single_image(self, image_name, confidence=0.3, show_ground_truth=True):
        """Test model on a single image"""
        image_path = os.path.join(self.test_images_dir, image_name)
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ Could not load image: {image_name}")
            return None
        
        img_height, img_width = image.shape[:2]
        
        print(f"\n🔍 Testing image: {image_name}")
        print(f"📏 Image size: {img_width}x{img_height}")
        
        # Run detection
        detections = self.detector.detect_troops(image=image, confidence=confidence)
        print(f"🎯 Found {len(detections)} detections")
        
        # Load ground truth
        ground_truth = self.load_ground_truth(image_name) if show_ground_truth else []
        print(f"📋 Ground truth: {len(ground_truth)} objects")
        
        # Create visualization
        vis_image = image.copy()
        
        # Draw predictions in green
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class']
            confidence_score = det['confidence']
            
            # Choose color based on ally/enemy
            if 'ally' in class_name.lower():
                color = (0, 255, 0)  # Green for allies
            else:
                color = (0, 0, 255)  # Red for enemies
            
            # Draw prediction box
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_name}: {confidence_score:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(vis_image, (x1, y1-label_size[1]-5), (x1+label_size[0], y1), color, -1)
            cv2.putText(vis_image, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        
        # Draw ground truth in blue (if available)
        if show_ground_truth and ground_truth:
            for gt in ground_truth:
                # Convert YOLO format to bbox
                bbox = self.convert_yolo_to_bbox(
                    [gt['x_center'], gt['y_center'], gt['width'], gt['height']],
                    img_width, img_height
                )
                x1, y1, x2, y2 = bbox
                
                # Draw ground truth box in blue
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), (255, 0, 0), 2)
                
                # Get class name
                class_name = self.detector.class_names[gt['class_id']] if gt['class_id'] < len(self.detector.class_names) else f"class_{gt['class_id']}"
                cv2.putText(vis_image, f"GT: {class_name}", (x1, y2+15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        
        # Print detection summary
        if detections:
            print("🎯 Detections:")
            for i, det in enumerate(detections):
                print(f"  {i+1}. {det['class']}: {det['confidence']:.3f} at {det['center']}")
        
        return {
            'image_name': image_name,
            'image': image,
            'vis_image': vis_image,
            'detections': detections,
            'ground_truth': ground_truth,
            'stats': {
                'predictions': len(detections),
                'ground_truth': len(ground_truth)
            }
        }
    
    def test_multiple_images(self, num_images=5, confidence=0.3, save_results=True):
        """Test model on multiple random images"""
        print(f"🧪 Testing model on {num_images} random images...")
        print("="*60)
        
        # Get random test images
        test_images = self.get_random_test_images(num_images)
        results = []
        
        for i, image_name in enumerate(test_images):
            print(f"\n📸 Image {i+1}/{len(test_images)}: {image_name}")
            result = self.test_single_image(image_name, confidence=confidence)
            if result:
                results.append(result)
        
        # Create summary visualization
        if results and save_results:
            self.create_results_grid(results, save_path="test_results_grid.png")
        
        # Print overall summary
        self.print_summary(results)
        
        return results
    
    def create_results_grid(self, results, save_path="test_results.png"):
        """Create a grid visualization of test results"""
        num_images = len(results)
        cols = min(3, num_images)
        rows = (num_images + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 5*rows))
        if rows == 1 and cols == 1:
            axes = [axes]
        elif rows == 1 or cols == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()
        
        for i, result in enumerate(results):
            if i < len(axes):
                # Convert BGR to RGB for matplotlib
                vis_image_rgb = cv2.cvtColor(result['vis_image'], cv2.COLOR_BGR2RGB)
                
                axes[i].imshow(vis_image_rgb)
                axes[i].set_title(f"{result['image_name']}\nPred: {result['stats']['predictions']}, GT: {result['stats']['ground_truth']}")
                axes[i].axis('off')
        
        # Hide unused subplots
        for i in range(len(results), len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"💾 Results grid saved as: {save_path}")
    
    def print_summary(self, results):
        """Print testing summary"""
        if not results:
            print("❌ No results to summarize")
            return
        
        total_predictions = sum(r['stats']['predictions'] for r in results)
        total_ground_truth = sum(r['stats']['ground_truth'] for r in results)
        
        print(f"\n📊 TESTING SUMMARY")
        print("="*50)
        print(f"🖼️  Images tested: {len(results)}")
        print(f"🎯 Total predictions: {total_predictions}")
        print(f"📋 Total ground truth: {total_ground_truth}")
        print(f"📈 Avg predictions per image: {total_predictions/len(results):.1f}")
        print(f"📈 Avg ground truth per image: {total_ground_truth/len(results):.1f}")
        
        # Count class predictions
        class_counts = {}
        for result in results:
            for det in result['detections']:
                class_name = det['class']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        if class_counts:
            print(f"\n🏷️  Most detected classes:")
            sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
            for class_name, count in sorted_classes[:10]:  # Top 10
                print(f"   {class_name}: {count}")
    
    def test_confidence_thresholds(self, image_name, thresholds=[0.1, 0.3, 0.5, 0.7, 0.9]):
        """Test different confidence thresholds on a single image"""
        print(f"🎚️  Testing confidence thresholds on {image_name}")
        
        image_path = os.path.join(self.test_images_dir, image_name)
        image = cv2.imread(image_path)
        
        results = {}
        for threshold in thresholds:
            detections = self.detector.detect_troops(image=image, confidence=threshold)
            results[threshold] = len(detections)
            print(f"   Confidence {threshold}: {len(detections)} detections")
        
        return results

def main():
    """Main testing function"""
    # Configuration
    model_path = "/Users/dariosoatto/clash/clash_royale_troops_best.pt"
    yaml_path = "/Users/dariosoatto/clash/dataset/data.yaml"
    test_images_dir = "/Users/dariosoatto/clash/dataset/test/images"
    
    print("🎮 Clash Royale Troop Detection Model Testing")
    print("="*60)
    
    try:
        # Initialize tester
        tester = ModelTester(model_path, yaml_path, test_images_dir)
        
        # Test on multiple images
        results = tester.test_multiple_images(
            num_images=8,  # Test on 8 random images
            confidence=0.3,  # 30% confidence threshold
            save_results=True
        )
        
        # Test confidence thresholds on one image
        if results:
            print(f"\n🎚️  Testing different confidence thresholds...")
            first_image = results[0]['image_name']
            tester.test_confidence_thresholds(first_image)
        
        print(f"\n✅ Testing completed successfully!")
        
    except Exception as e:
        print(f"❌ Testing failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

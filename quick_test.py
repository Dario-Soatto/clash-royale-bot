"""
Quick test script for immediate model validation
"""

from troop_detector import TroopDetector
import cv2
import os
import random

def quick_test():
    """Quick test of the trained model"""
    
    # Paths
    model_path = "/Users/dariosoatto/clash/clash_royale_troops_best.pt"
    yaml_path = "/Users/dariosoatto/clash/dataset/data.yaml"
    test_dir = "/Users/dariosoatto/clash/dataset/test/images"
    
    print("🚀 Quick Model Test")
    print("-" * 30)
    
    # Initialize detector
    detector = TroopDetector(model_path=model_path, yaml_path=yaml_path)
    
    # Load model
    if not detector.load_trained_model():
        print("❌ Failed to load model")
        return
    
    # Get a random test image
    test_images = [f for f in os.listdir(test_dir) if f.endswith('.jpg')]
    random_image = random.choice(test_images)
    
    print(f"📸 Testing on: {random_image}")
    
    # Load and test image
    image_path = os.path.join(test_dir, random_image)
    image = cv2.imread(image_path)
    
    # Run detection
    detections = detector.detect_troops(image=image, confidence=0.3)
    
    print(f"🎯 Found {len(detections)} troops!")
    
    # Print detections
    for i, det in enumerate(detections):
        print(f"  {i+1}. {det['class']}: {det['confidence']:.3f}")
    
    # Save visualization
    vis_image = detector.visualize_detections(image, detections, "quick_test_result.png")
    
    print(f"💾 Visualization saved as: quick_test_result.png")
    print("✅ Quick test complete!")

if __name__ == "__main__":
    quick_test()

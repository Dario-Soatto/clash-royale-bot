"""
Live troop detection script for Clash Royale RL bot
Takes a screenshot and returns structured troop data
"""

import os
import cv2
import numpy as np
from troop_detector import TroopDetector
import json
from datetime import datetime

class LiveTroopDetector:
    def __init__(self, model_path="clash_royale_troops_best.pt", yaml_path="dataset/data.yaml"):
        """
        Initialize live troop detector
        
        Args:
            model_path: Path to trained model
            yaml_path: Path to dataset YAML file
        """
        self.detector = TroopDetector(model_path=model_path, yaml_path=yaml_path)
        
        # Load model
        if not self.detector.load_trained_model():
            raise Exception("Failed to load trained model")
        
        print(f"✅ Live troop detector ready!")
        print(f"📊 Loaded {len(self.detector.class_names)} troop classes")
    
    def get_troops_array(self, confidence=0.4, normalize_positions=True):
        """
        Get current troops on battlefield as structured array
        
        Args:
            confidence: Detection confidence threshold
            normalize_positions: If True, normalize positions to 0-1 range
            
        Returns:
            Dictionary with structured troop data
        """
        print("📸 Taking screenshot...")
        
        # Take screenshot and detect troops
        detections = self.detector.detect_troops(confidence=confidence)
        
        # Get game area dimensions for normalization
        game_width = self.detector.game_area['x2'] - self.detector.game_area['x1']
        game_height = self.detector.game_area['y2'] - self.detector.game_area['y1']
        
        # Structure the data
        troops_data = {
            'timestamp': datetime.now().isoformat(),
            'total_troops': len(detections),
            'game_area': {
                'width': game_width,
                'height': game_height,
                'bounds': self.detector.game_area
            },
            'ally_troops': [],
            'enemy_troops': [],
            'all_troops': []
        }
        
        # Process each detection
        for i, det in enumerate(detections):
            # Extract position data
            center_x, center_y = det['center']
            bbox_x1, bbox_y1, bbox_x2, bbox_y2 = det['bbox']
            width, height = det['size']
            
            # Normalize positions if requested
            if normalize_positions:
                norm_x = center_x / game_width
                norm_y = center_y / game_height
                norm_bbox = [
                    bbox_x1 / game_width,
                    bbox_y1 / game_height,
                    bbox_x2 / game_width,
                    bbox_y2 / game_height
                ]
            else:
                norm_x, norm_y = center_x, center_y
                norm_bbox = [bbox_x1, bbox_y1, bbox_x2, bbox_y2]
            
            # Create troop data structure
            troop_data = {
                'id': i,
                'class': det['class'],
                'confidence': round(det['confidence'], 3),
                'position': {
                    'x': center_x,
                    'y': center_y,
                    'normalized_x': round(norm_x, 3),
                    'normalized_y': round(norm_y, 3)
                },
                'bounding_box': {
                    'x1': bbox_x1, 'y1': bbox_y1,
                    'x2': bbox_x2, 'y2': bbox_y2,
                    'width': width, 'height': height,
                    'normalized': [round(x, 3) for x in norm_bbox]
                },
                'team': 'ally' if 'ally' in det['class'].lower() else 'enemy'
            }
            
            # Add to appropriate team list
            if troop_data['team'] == 'ally':
                troops_data['ally_troops'].append(troop_data)
            else:
                troops_data['enemy_troops'].append(troop_data)
            
            # Add to all troops list
            troops_data['all_troops'].append(troop_data)
        
        return troops_data
    
    def get_simple_troops_array(self, confidence=0.4):
        """
        Get simplified troop array for RL bot (just positions and types)
        
        Returns:
            List of [x, y, troop_type_id, team_id] arrays
        """
        detections = self.detector.detect_troops(confidence=confidence)
        
        simple_array = []
        game_width = self.detector.game_area['x2'] - self.detector.game_area['x1']
        game_height = self.detector.game_area['y2'] - self.detector.game_area['y1']
        
        for det in detections:
            center_x, center_y = det['center']
            
            # Normalize positions to 0-1
            norm_x = center_x / game_width
            norm_y = center_y / game_height
            
            # Get troop type ID (index in class names)
            troop_type_id = self.detector.class_names.index(det['class']) if det['class'] in self.detector.class_names else -1
            
            # Team ID: 0 = ally, 1 = enemy
            team_id = 0 if 'ally' in det['class'].lower() else 1
            
            simple_array.append([
                round(norm_x, 3),
                round(norm_y, 3), 
                troop_type_id,
                team_id,
                round(det['confidence'], 3)
            ])
        
        return simple_array
    
    def get_rl_state_vector(self, confidence=0.4, max_troops=20):
        """
        Get state vector suitable for RL model input
        
        Args:
            confidence: Detection confidence threshold
            max_troops: Maximum number of troops to include (pad with zeros if fewer)
            
        Returns:
            Numpy array of shape (max_troops, 5) with [x, y, type_id, team_id, confidence]
        """
        simple_array = self.get_simple_troops_array(confidence=confidence)
        
        # Create padded array
        state_vector = np.zeros((max_troops, 5))
        
        # Fill with detected troops (up to max_troops)
        num_troops = min(len(simple_array), max_troops)
        for i in range(num_troops):
            state_vector[i] = simple_array[i]
        
        return state_vector
    
    def visualize_and_save(self, confidence=0.4, save_path="current_battlefield.png"):
        """
        Take screenshot, detect troops, and save visualization
        
        Returns:
            Troops data and saves visualization
        """
        # Get troops data
        troops_data = self.get_troops_array(confidence=confidence)
        
        # Take screenshot for visualization
        screenshot = self.detector.take_screenshot()
        
        # Convert detections back to detector format for visualization
        detections = []
        for troop in troops_data['all_troops']:
            det = {
                'class': troop['class'],
                'confidence': troop['confidence'],
                'bbox': [
                    troop['bounding_box']['x1'],
                    troop['bounding_box']['y1'],
                    troop['bounding_box']['x2'],
                    troop['bounding_box']['y2']
                ],
                'center': [troop['position']['x'], troop['position']['y']],
                'size': [troop['bounding_box']['width'], troop['bounding_box']['height']]
            }
            detections.append(det)
        
        # Create and save visualization
        vis_image = self.detector.visualize_detections(screenshot, detections, save_path)
        
        return troops_data
    
    def print_troops_summary(self, troops_data):
        """Print a nice summary of detected troops"""
        print(f"\n🎯 BATTLEFIELD ANALYSIS")
        print("=" * 50)
        print(f"📅 Timestamp: {troops_data['timestamp']}")
        print(f"🎮 Total troops: {troops_data['total_troops']}")
        print(f"💚 Ally troops: {len(troops_data['ally_troops'])}")
        print(f"❤️  Enemy troops: {len(troops_data['enemy_troops'])}")
        
        if troops_data['ally_troops']:
            print(f"\n💚 ALLY TROOPS:")
            for troop in troops_data['ally_troops']:
                pos = troop['position']
                print(f"   {troop['class']}: ({pos['x']}, {pos['y']}) - {troop['confidence']:.3f}")
        
        if troops_data['enemy_troops']:
            print(f"\n❤️  ENEMY TROOPS:")
            for troop in troops_data['enemy_troops']:
                pos = troop['position']
                print(f"   {troop['class']}: ({pos['x']}, {pos['y']}) - {troop['confidence']:.3f}")

def main():
    """Main function to demonstrate live troop detection"""
    try:
        # Initialize detector
        detector = LiveTroopDetector()
        
        print("\n🎮 CLASH ROYALE LIVE TROOP DETECTION")
        print("=" * 60)
        
        # Method 1: Full detailed data
        print("\n📊 Getting detailed troop data...")
        troops_data = detector.get_troops_array(confidence=0.3)
        detector.print_troops_summary(troops_data)
        
        # Method 2: Simple array for RL
        print(f"\n🤖 Simple array for RL bot:")
        simple_array = detector.get_simple_troops_array(confidence=0.3)
        print(f"Array shape: {len(simple_array)} troops")
        print("Format: [norm_x, norm_y, type_id, team_id, confidence]")
        for i, troop in enumerate(simple_array[:5]):  # Show first 5
            print(f"  Troop {i+1}: {troop}")
        if len(simple_array) > 5:
            print(f"  ... and {len(simple_array) - 5} more troops")
        
        # Method 3: Fixed-size state vector
        print(f"\n🎯 RL State vector (padded to 20 troops):")
        state_vector = detector.get_rl_state_vector(confidence=0.3, max_troops=20)
        print(f"State vector shape: {state_vector.shape}")
        print(f"Non-zero troops: {np.count_nonzero(state_vector[:, 0])}")
        
        # Method 4: Save visualization
        print(f"\n💾 Saving battlefield visualization...")
        detector.visualize_and_save(confidence=0.3, save_path="live_battlefield.png")
        
        # Save data as JSON for inspection
        with open('troops_data.json', 'w') as f:
            json.dump(troops_data, f, indent=2)
        print(f"💾 Detailed data saved as 'troops_data.json'")
        
        print(f"\n✅ Live detection complete!")
        
        return troops_data, simple_array, state_vector
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

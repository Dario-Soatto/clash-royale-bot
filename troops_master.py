import os
import cv2
import numpy as np
from PIL import ImageGrab
import yaml
import matplotlib.pyplot as plt

class TroopsMaster:
    def __init__(self, model_path="clash_royale_troops_best.pt", yaml_path="dataset/data.yaml"):
        """
        Initialize the troops master
        
        Args:
            model_path: Path to trained YOLOv8 model
            yaml_path: Path to dataset YAML file
        """
        self.model_path = model_path
        self.yaml_path = yaml_path
        self.model = None
        self.class_names = []
        
        # Game area coordinates (from troop_detector.py)
        self.game_area = {
            'x1': 1090,  # Left boundary
            'y1': 156,   # Top boundary  
            'x2': 2000,  # Right boundary
            'y2': 1796   # Bottom boundary
        }
        
        # Load class names and model
        self.load_class_names()
        self.load_trained_model()
    
    def load_class_names(self):
        """Load class names from dataset YAML file"""
        try:
            if self.yaml_path and os.path.exists(self.yaml_path):
                with open(self.yaml_path, 'r') as f:
                    data = yaml.safe_load(f)
                    self.class_names = data.get('names', [])
        except Exception as e:
            print(f"Warning: Could not load class names: {e}")
            # Fallback class names if YAML not available
            self.class_names = []
    
    def load_trained_model(self):
        """Load a trained YOLOv8 model for inference"""
        try:
            from ultralytics import YOLO
            
            if not self.model_path or not os.path.exists(self.model_path):
                print(f"Warning: Model not found at {self.model_path}")
                return False
            
            self.model = YOLO(self.model_path)
            return True
            
        except ImportError:
            print("Warning: YOLOv8 not installed. Please install ultralytics package.")
            return False
        except Exception as e:
            print(f"Warning: Failed to load model: {e}")
            return False
    
    def extract_game_area_from_screenshot(self, screenshot):
        """Extract game area from screenshot"""
        # Convert PIL Image to OpenCV format if needed
        if hasattr(screenshot, 'convert'):  # PIL Image
            screenshot_cv = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        else:  # Already numpy array
            screenshot_cv = screenshot
        
        # Extract game area
        game_area = screenshot_cv[
            self.game_area['y1']:self.game_area['y2'],
            self.game_area['x1']:self.game_area['x2']
        ]
        
        return game_area
    
    def detect_troops_in_image(self, image, confidence=0.4):
        """Detect troops in a given image with semantic remapping to allowed classes"""
        if not self.model:
            return []
        
        # Your 15 allowed troop types (both ally and enemy versions)
        allowed_troops = {
            'ally goblin', 'ally spear goblin', 'ally minion', 'ally giant', 
            'ally goblin cage', 'ally goblin brawler', 'ally mini pekka', 
            'ally archer', 'ally knight', 'ally goblin hut', 'ally musketeer',
            'ally skeleton', 'ally bomber', 'ally valkeyrie', 'ally tombstone',
            'enemy goblin', 'enemy spear goblin', 'enemy minion', 'enemy giant',
            'enemy goblin cage', 'enemy goblin brawler', 'enemy mini pekka',
            'enemy archer', 'enemy knight', 'enemy goblin hut', 'enemy musketeer',
            'enemy skeleton', 'enemy bomber', 'enemy valkeyrie', 'enemy tombstone'
        }
        
        # Comprehensive mapping from ALL 157 troops to your 15 allowed types
        troop_similarity_map = {
            # ALLY MAPPINGS
            # Already allowed - keep as is (these will be handled by the allowed_troops check)
            
            # Small melee units -> goblin
            'ally barbarian': 'ally goblin',
            'ally goblin barrel': 'ally goblin',
            'ally fisherman': 'ally goblin',
            'ally guard': 'ally goblin',
            'ally ice golem': 'ally goblin',
            'ally mighty miner': 'ally goblin',
            'ally miner': 'ally goblin',
            
            # Ranged units -> spear goblin or archer
            'ally firecracker': 'ally spear goblin',
            'ally evo firecracker': 'ally spear goblin',
            'ally magic archerer': 'ally archer',
            'ally princess': 'ally archer',
            'ally dart goblin': 'ally spear goblin',
            
            # Flying units -> minion
            'ally bat': 'ally minion',
            'ally balloon': 'ally minion',
            'ally baby dragon': 'ally minion',
            'ally lavahound': 'ally minion',
            'ally lavapups': 'ally minion',
            'ally flying machine': 'ally minion',
            'ally phoenix': 'ally minion',
            'ally phoenix egg': 'ally minion',
            
            # Tank/large units -> giant
            'ally pekka': 'ally giant',
            'ally golem': 'ally giant',
            'ally royal giant': 'ally giant',
            'ally mega knight': 'ally giant',
            'ally elixir golem': 'ally giant',
            'ally giant skeleton': 'ally giant',
            'ally goblin giant': 'ally giant',
            'ally lumberjack': 'ally giant',
            'ally electro dragon': 'ally giant',
            'ally inferno dragon': 'ally giant',
            
            # Buildings -> goblin cage, goblin hut, or tombstone
            'ally cannon': 'ally goblin cage',
            'ally tesla': 'ally goblin cage',
            'ally inferno tower': 'ally goblin cage',
            'ally bomb tower': 'ally goblin cage',
            'ally mortar': 'ally goblin cage',
            'ally xbow': 'ally goblin cage',
            'ally elixer pump': 'ally goblin cage',
            'ally barbarian hut': 'ally goblin hut',
            'ally furnace': 'ally goblin hut',
            'ally goblin drill': 'ally goblin hut',
            
            # Melee fighters -> goblin brawler or knight
            'ally prince': 'ally knight',
            'ally dark prince': 'ally knight',
            'ally bandit': 'ally goblin brawler',
            'ally executioner': 'ally goblin brawler',
            'ally bowler': 'ally goblin brawler',
            'ally battle healer': 'ally goblin brawler',
            'ally ram rider': 'ally knight',
            'ally battle ram': 'ally knight',
            'ally hog rider': 'ally knight',
            'ally royal recruit': 'ally knight',
            'ally rascal boy': 'ally goblin brawler',
            'ally rascal slinger': 'ally goblin brawler',
            'ally evo knight': 'ally knight',
            'ally evo barbarians': 'ally goblin brawler',
            'ally evo valkeryie': 'ally valkeyrie',
            
            # Ranged/support -> musketeer
            'ally wizard': 'ally musketeer',
            'ally ice wizard': 'ally musketeer',
            'ally ewiz': 'ally musketeer',
            'ally night witch': 'ally musketeer',
            'ally mother witch': 'ally musketeer',
            'ally hunter': 'ally musketeer',
            'ally zappy': 'ally musketeer',
            
            # Small units -> skeleton
            'ally fire spirit': 'ally skeleton',
            'ally heal spirit': 'ally skeleton',
            'ally espirit': 'ally skeleton',
            'ally ispirit': 'ally skeleton',
            'ally evo skeleton': 'ally skeleton',
            'ally skeleton barrel': 'ally skeleton',
            'ally skeleton dragons': 'ally skeleton',
            'ally wall-braker': 'ally skeleton',
            'ally evo wall-breakers': 'ally skeleton',
            
            # Explosive/area damage -> bomber
            'ally evo bomber': 'ally bomber',
            'ally sparky': 'ally bomber',
            'ally rocket': 'ally bomber',
            'ally fireball': 'ally bomber',
            'ally lightning': 'ally bomber',
            'ally earthquake': 'ally bomber',
            'ally poison': 'ally bomber',
            'ally freeze': 'ally bomber',
            'ally tornado': 'ally bomber',
            'ally graveyard': 'ally bomber',
            'ally rage': 'ally bomber',
            'ally snowball': 'ally bomber',
            'ally log': 'ally bomber',
            
            # ENEMY MAPPINGS - Mirror the ally mappings
            # Small melee units -> goblin
            'enemy barbarian': 'enemy goblin',
            'enemy goblin barrel': 'enemy goblin',
            'enemy fisherman': 'enemy goblin',
            'enemy guard': 'enemy goblin',
            'enemy ice golem': 'enemy goblin',
            'enemy mighty miner': 'enemy goblin',
            'enemy miner': 'enemy goblin',
            'enemy elixir golem mini man': 'enemy goblin',
            'enemy elixir blob': 'enemy goblin',
            'enemy royal pigs': 'enemy goblin',
            
            # Ranged units -> spear goblin or archer  
            'enemy firecracker': 'enemy spear goblin',
            'enemy evo firecracker': 'enemy spear goblin',
            'enemy magic archerer': 'enemy archer',
            'enemy archerer': 'enemy archer',
            'enemy archerer queen invis': 'enemy archer',
            'enemy archerer queen visible': 'enemy archer',
            'enemy princess': 'enemy archer',
            'enemy dart goblin': 'enemy spear goblin',
            'enemy evo archerers': 'enemy archer',
            
            # Flying units -> minion
            'enemy bat': 'enemy minion',
            'enemy evo bat': 'enemy minion',
            'enemy balloon': 'enemy minion',
            'enemy baby dragon': 'enemy minion',
            'enemy lavahound': 'enemy minion',
            'enemy lavapups': 'enemy minion',
            'enemy flying machine': 'enemy minion',
            'enemy phoenix': 'enemy minion',
            'enemy phoenix egg': 'enemy minion',
            'enemy mega minion': 'enemy minion',
            'enemy electro dragon': 'enemy minion',
            'enemy inferno dragon': 'enemy minion',
            'enemy skeleton dragons': 'enemy minion',
            
            # Tank/large units -> giant
            'enemy pekka': 'enemy giant',
            'enemy golem': 'enemy giant',
            'enemy golemet': 'enemy giant',
            'enemy royal giant': 'enemy giant',
            'enemy evo royal giant': 'enemy giant',
            'enemy mega knight': 'enemy giant',
            'enemy elixir golem': 'enemy giant',
            'enemy giant skeleton': 'enemy giant',
            'enemy goblin giant': 'enemy giant',
            'enemy lumberjack': 'enemy giant',
            'enemy egiant': 'enemy giant',
            'enemy skeleton king': 'enemy giant',
            'enemy golden night': 'enemy giant',
            'enemy little prince': 'enemy giant',
            'enemy little prince guardian': 'enemy giant',
            
            # Buildings -> goblin cage, goblin hut, or tombstone
            'enemy cannon': 'enemy goblin cage',
            'enemy closed tesla': 'enemy goblin cage',
            'enemy open tesla': 'enemy goblin cage',
            'enemy inferno tower': 'enemy goblin cage',
            'enemy bomb tower': 'enemy goblin cage',
            'enemy mortar': 'enemy goblin cage',
            'enemy evo mortar': 'enemy goblin cage',
            'enemy xbow': 'enemy goblin cage',
            'enemy elixer pump': 'enemy goblin cage',
            'enemy cannon cart': 'enemy goblin cage',
            'enemy cannon cart s2': 'enemy goblin cage',
            'enemy -c- cannon cart': 'enemy goblin cage',
            'enemy -c- cannon cart s2': 'enemy goblin cage',
            'enemy barbarian hut': 'enemy goblin hut',
            'enemy furnace': 'enemy goblin hut',
            'enemy goblin drill': 'enemy goblin hut',
            
            # Melee fighters -> goblin brawler or knight
            'enemy prince': 'enemy knight',
            'enemy dark prince': 'enemy knight',
            'enemy bandit': 'enemy goblin brawler',
            'enemy executioner': 'enemy goblin brawler',
            'enemy bowler': 'enemy goblin brawler',
            'enemy battle healer': 'enemy goblin brawler',
            'enemy ram rider': 'enemy knight',
            'enemy battle ram': 'enemy knight',
            'enemy hog rider': 'enemy knight',
            'enemy royal recruit': 'enemy knight',
            'enemy evo recruit': 'enemy knight',
            'enemy rascal boy': 'enemy goblin brawler',
            'enemy rascal slinger': 'enemy goblin brawler',
            'enemy evo knight': 'enemy knight',
            'enemy evo barbarians': 'enemy goblin brawler',
            'enemy evo valkeryie': 'enemy valkeyrie',
            'enemy ebarbs': 'enemy goblin brawler',
            'enemy monk': 'enemy goblin brawler',
            'enemy -c-monk': 'enemy goblin brawler',
            'enemy monk meditate': 'enemy goblin brawler',
            'enemy royale ghost': 'enemy goblin brawler',
            'enemy royale ghost visible': 'enemy goblin brawler',
            
            # Ranged/support -> musketeer
            'enemy wizard': 'enemy musketeer',
            'enemy ice wizard': 'enemy musketeer',
            'enemy ewiz': 'enemy musketeer',
            'enemy night witch': 'enemy musketeer',
            'enemy mother witch': 'enemy musketeer',
            'enemy mother witch piggies': 'enemy musketeer',
            'enemy hunter': 'enemy musketeer',
            'enemy zappy': 'enemy musketeer',
            
            # Small units -> skeleton
            'enemy fire spirit': 'enemy skeleton',
            'enemy heal spirit': 'enemy skeleton',
            'enemy espirit': 'enemy skeleton',
            'enemy ispirit': 'enemy skeleton',
            'enemy evo skeleton': 'enemy skeleton',
            'enemy skeleton barrel': 'enemy skeleton',
            'enemy wall-braker': 'enemy skeleton',
            'enemy evo wall-breakers': 'enemy skeleton',
            'enemy elixer icon 0': 'enemy skeleton',
            'enemy elixer icon 0.5': 'enemy skeleton',
            'enemy elixer icon 1': 'enemy skeleton',
            
            # Explosive/area damage -> bomber
            'enemy evo bomber': 'enemy bomber',
            'enemy sparky': 'enemy bomber',
            'enemy rocket': 'enemy bomber',
            'enemy fireball': 'enemy bomber',
            'enemy lightning': 'enemy bomber',
            'enemy earthquake': 'enemy bomber',
            'enemy poison': 'enemy bomber',
            'enemy freeze': 'enemy bomber',
            'enemy tornado': 'enemy bomber',
            'enemy graveyard': 'enemy bomber',
            'enemy rage': 'enemy bomber',
            'enemy snowball': 'enemy bomber',
            'enemy log': 'enemy bomber',
            'enemy arrow': 'enemy bomber',
            'enemy death bomb': 'enemy bomber',
            
            # Special cases
            'zap': 'enemy bomber',
            'ebar': 'enemy goblin brawler',
        }
        
        try:
            # Run inference
            results = self.model(image, conf=confidence, verbose=False)
            
            detections = []
            for r in results:
                boxes = r.boxes
                if boxes is not None:
                    for box in boxes:
                        # Extract box info
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].cpu().numpy()
                        cls = int(box.cls[0].cpu().numpy())
                        
                        # Get original class name
                        original_class = self.class_names[cls] if cls < len(self.class_names) else f"class_{cls}"
                        
                        # REMAP: Convert to allowed troop
                        if original_class.lower() in allowed_troops:
                            # Already allowed, keep as is
                            mapped_class = original_class
                        elif original_class.lower() in troop_similarity_map:
                            # Map to similar allowed troop
                            mapped_class = troop_similarity_map[original_class.lower()]
                            print(f"🔄 Mapped: {original_class} -> {mapped_class}")
                        else:
                            # Unknown troop, map to default based on team
                            if 'ally' in original_class.lower():
                                mapped_class = 'ally goblin'  # Default ally
                            else:
                                mapped_class = 'enemy goblin'  # Default enemy
                            print(f"❓ Unknown: {original_class} -> {mapped_class}")
                        
                        # Calculate center
                        center_x = int((x1 + x2) / 2)
                        center_y = int((y1 + y2) / 2)
                        
                        detection = {
                            'class': mapped_class,  # Use mapped class
                            'original_class': original_class,  # Keep original for debugging
                            'confidence': float(conf),
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'center': [center_x, center_y],
                            'size': [int(x2-x1), int(y2-y1)],
                            'team': 'ally' if 'ally' in mapped_class.lower() else 'enemy'
                        }
                        detections.append(detection)
            
            return detections
            
        except Exception as e:
            print(f"Error during detection: {e}")
            return []
    
    def visualize_detections(self, image, detections, save_path="troops_detection.png", show_plot=True):
        """
        Visualize detections on the image
        
        Args:
            image: Input image (game area)
            detections: List of detections from detect_troops_in_image()
            save_path: Path to save the visualization
            show_plot: Whether to display the plot
        """
        vis_image = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class']
            confidence = det['confidence']
            team = det['team']
            
            # Choose color based on ally/enemy
            if team == 'ally':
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
        
        # Save the visualization
        if save_path:
            cv2.imwrite(save_path, vis_image)
            print(f"💾 Visualization saved: {save_path}")
        
        # Show the plot using matplotlib
        if show_plot:
            # Convert BGR to RGB for matplotlib
            vis_image_rgb = cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB)
            
            plt.figure(figsize=(12, 8))
            plt.imshow(vis_image_rgb)
            plt.title(f"Troop Detection Results - {len(detections)} troops detected")
            plt.axis('off')
            
            # Add legend
            ally_count = sum(1 for det in detections if det['team'] == 'ally')
            enemy_count = sum(1 for det in detections if det['team'] == 'enemy')
            
            legend_text = f"🟢 Ally troops: {ally_count}\n🔴 Enemy troops: {enemy_count}"
            plt.text(10, 30, legend_text, fontsize=12, color='white', 
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='black', alpha=0.7))
            
            plt.tight_layout()
            plt.show()
        
        return vis_image
    
    def get_troops_from_screenshot(self, screenshot, confidence=0.4, normalize_positions=False):
        """
        Main function: takes a screenshot and returns array of troops with positions
        
        Args:
            screenshot: PIL Image or numpy array of the screenshot
            confidence: Detection confidence threshold (default 0.4)
            normalize_positions: If True, normalize positions to 0-1 range
        
        Returns:
            list: Array of troop dictionaries with format:
                  [{'type': 'ally_knight', 'x': 0.5, 'y': 0.3, 'confidence': 0.85, 'team': 'ally'}, ...]
        """
        # Extract game area from screenshot
        game_area_image = self.extract_game_area_from_screenshot(screenshot)
        
        # Detect troops in the game area
        detections = self.detect_troops_in_image(game_area_image, confidence)
        
        # Get game area dimensions for normalization
        game_width = self.game_area['x2'] - self.game_area['x1']
        game_height = self.game_area['y2'] - self.game_area['y1']
        
        # Structure the troops data
        troops = []
        for detection in detections:
            center_x, center_y = detection['center']
            
            # Normalize positions if requested
            if normalize_positions:
                x = center_x / game_width
                y = center_y / game_height
            else:
                x = center_x
                y = center_y
            
            troop = {
                'type': detection['class'],
                'x': round(x, 3),
                'y': round(y, 3),
                'confidence': round(detection['confidence'], 3),
                'team': detection['team']
            }
            troops.append(troop)
        
        return troops, detections, game_area_image
    
    def get_troops_with_visualization(self, screenshot=None, confidence=0.4, normalize_positions=True, 
                                    save_path="troops_detection.png", show_plot=True):
        """
        Get troops and show visualization
        
        Args:
            screenshot: PIL Image or numpy array. If None, takes a new screenshot
            confidence: Detection confidence threshold
            normalize_positions: If True, normalize positions to 0-1 range
            save_path: Path to save visualization
            show_plot: Whether to display the plot
        
        Returns:
            list: Array of troop dictionaries with positions
        """
        if screenshot is None:
            screenshot = ImageGrab.grab()
        
        troops, detections, game_area_image = self.get_troops_from_screenshot(
            screenshot, confidence, normalize_positions)
        
        # Create and show visualization
        self.visualize_detections(game_area_image, detections, save_path, show_plot)
        
        return troops

def get_troops_and_positions(screenshot=None, confidence=0.4, normalize_positions=False):
    """
    Simple function to get troops and their positions from a screenshot
    
    Args:
        screenshot: PIL Image or numpy array. If None, takes a new screenshot
        confidence: Detection confidence threshold
        normalize_positions: If True, normalize positions to 0-1 range
    
    Returns:
        list: Array of troop dictionaries with positions
    """
    master = TroopsMaster()
    
    if screenshot is None:
        screenshot = ImageGrab.grab()
    
    troops, _, _ = master.get_troops_from_screenshot(screenshot, confidence, normalize_positions)
    return troops

def get_troops_with_visualization(screenshot=None, confidence=0.4, save_path="troops_detection.png", show_plot=True):
    """
    Get troops and show visualization
    
    Args:
        screenshot: PIL Image or numpy array. If None, takes a new screenshot
        confidence: Detection confidence threshold
        save_path: Path to save visualization
        show_plot: Whether to display the plot
    
    Returns:
        list: Array of troop dictionaries with positions
    """
    master = TroopsMaster()
    return master.get_troops_with_visualization(screenshot, confidence, True, save_path, show_plot)

def get_simple_troops_array(screenshot=None, confidence=0.4):
    """
    Get a simplified array format: [x, y, troop_type, team] for each troop
    
    Args:
        screenshot: PIL Image or numpy array. If None, takes a new screenshot
        confidence: Detection confidence threshold
    
    Returns:
        list: Array of [x, y, troop_type, team] for each troop
              where x,y are normalized 0-1, troop_type is string, team is 'ally'/'enemy'
    """
    troops = get_troops_and_positions(screenshot, confidence, normalize_positions=False)
    
    simple_array = []
    for troop in troops:
        simple_array.append([
            troop['x'],
            troop['y'], 
            troop['type'],
            troop['team']
        ])
    
    return simple_array

# Example usage
if __name__ == "__main__":
    print("🎮 Clash Royale Troops Detection with Visualization")
    print("=" * 60)
    
    # Get troops with visualization (this will show and save the detection results)
    print("📸 Taking screenshot and detecting troops...")
    troops = get_troops_with_visualization(confidence=0.3, show_plot=True)
    
    print(f"\n🎯 Detected {len(troops)} troops:")
    ally_troops = [t for t in troops if t['team'] == 'ally']
    enemy_troops = [t for t in troops if t['team'] == 'enemy']
    
    if ally_troops:
        print(f"\n💚 Ally troops ({len(ally_troops)}):")
        for troop in ally_troops:
            print(f"  {troop['type']} at ({troop['x']:.3f}, {troop['y']:.3f}) - confidence: {troop['confidence']}")
    
    if enemy_troops:
        print(f"\n❤️  Enemy troops ({len(enemy_troops)}):")
        for troop in enemy_troops:
            print(f"  {troop['type']} at ({troop['x']:.3f}, {troop['y']:.3f}) - confidence: {troop['confidence']}")
    
    if not troops:
        print("No troops detected. Make sure:")
        print("1. The model file exists at 'clash_royale_troops_best.pt'")
        print("2. The game is visible on screen")
        print("3. There are troops on the battlefield")
    
    print(f"\n✅ Visualization saved as 'troops_detection.png'")
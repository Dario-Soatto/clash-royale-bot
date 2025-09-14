import cv2
import numpy as np
from PIL import ImageGrab
import matplotlib.pyplot as plt
import os

class HealthDetector:
    def __init__(self):
        # Elixir area (player's elixir count)
        self.elixir_area = {
            'x1': 1330,
            'y1': 1720, 
            'x2': 1380,
            'y2': 1760
        }

        # Player towers (bottom of screen)
        self.left_princess_area = {
            'x1': 1267,
            'y1': 1175, 
            'x2': 1347,
            'y2': 1205
        }

        self.right_princess_area = {
            'x1': 1750,
            'y1': 1175, 
            'x2': 1830,
            'y2': 1205
        }

        self.king_area = {
            'x1': 1510,
            'y1': 1400, 
            'x2': 1610,
            'y2': 1430
        }

        # Opponent towers (top of screen)
        self.left_princess_area2 = {
            'x1': 1267,
            'y1': 372, 
            'x2': 1347,
            'y2': 402
        }

        self.right_princess_area2 = {
            'x1': 1750,
            'y1': 372, 
            'x2': 1830,
            'y2': 402
        }

        self.king_area2 = {
            'x1': 1510,
            'y1': 180, 
            'x2': 1610,
            'y2': 210
        }

        # Names for all tracked elements
        self.element_names = [
            "Player Elixir",
            "Player Left Princess",
            "Player Right Princess", 
            "Player King",
            "Opponent Left Princess",
            "Opponent Right Princess",
            "Opponent King"
        ]

        # All areas in order
        self.all_areas = [
            self.elixir_area,
            self.left_princess_area,
            self.right_princess_area,
            self.king_area,
            self.left_princess_area2,
            self.right_princess_area2,
            self.king_area2
        ]
        
    def take_screenshot(self):
        """Take screenshot and return the full image"""
        screenshot = ImageGrab.grab()
        screenshot_cv = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        return screenshot_cv
    
    def extract_health_areas(self, screenshot_cv):
        """Extract all tower health areas and elixir area from the screenshot"""
        health_areas = []
        
        for area in self.all_areas:
            health_area = screenshot_cv[
                area['y1']:area['y2'],
                area['x1']:area['x2']
            ]
            health_areas.append(health_area)
        
        return health_areas
    
    def detect_health_areas(self):
        """Main method: take screenshot and return all health/elixir area images"""
        screenshot_cv = self.take_screenshot()
        health_areas = self.extract_health_areas(screenshot_cv)
        return health_areas
    
    def save_health_areas(self, health_areas, prefix="health"):
        """Save individual health areas to files for inspection"""
        os.makedirs("screenshots", exist_ok=True)
        
        for i, health_area in enumerate(health_areas):
            filename = f"screenshots/{prefix}_{self.element_names[i].lower().replace(' ', '_')}.png"
            cv2.imwrite(filename, health_area)
            print(f"Saved {filename} - size: {health_area.shape[1]}x{health_area.shape[0]}")
    
    def visualize_health_areas(self, health_areas):
        """Display all health/elixir areas in a grid"""
        # Create a 3x3 grid to accommodate 7 elements
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        fig.suptitle("Detected Health and Elixir Areas")
        
        # Flatten axes for easier indexing
        axes_flat = axes.flatten()
        
        for i, health_area in enumerate(health_areas):
            # Convert BGR to RGB for matplotlib
            health_rgb = cv2.cvtColor(health_area, cv2.COLOR_BGR2RGB)
            
            axes_flat[i].imshow(health_rgb)
            axes_flat[i].set_title(self.element_names[i])
            axes_flat[i].axis('off')
        
        # Hide unused subplots
        for i in range(len(health_areas), len(axes_flat)):
            axes_flat[i].axis('off')
        
        plt.tight_layout()
        plt.show()

    def get_areas_with_names(self):
        """Get health/elixir areas with their corresponding names"""
        health_areas = self.detect_health_areas()
        return list(zip(self.element_names, health_areas))

def test_health_detection():
    """Test the health detection system"""
    detector = HealthDetector()
    
    print("Taking screenshot and detecting health/elixir areas...")
    health_areas = detector.detect_health_areas()
    
    print(f"Detected {len(health_areas)} areas")
    
    # Save areas for inspection
    detector.save_health_areas(health_areas, "test_health")
    
    # Visualize the results
    detector.visualize_health_areas(health_areas)
    
    return health_areas

if __name__ == "__main__":
    print("Testing health detection with coordinates...")
    health_areas = test_health_detection()
import cv2
import numpy as np
import pytesseract
import re
from pathlib import Path
import matplotlib.pyplot as plt

class HealthClassifier:
    def __init__(self):
        # Configure Tesseract for better number recognition
        self.tesseract_config = '--oem 3 --psm 8 -c tessedit_char_whitelist=0123456789'
        
    def preprocess_health_image(self, health_image):
        """Preprocess health image for better OCR accuracy"""
        # Convert to grayscale
        gray = cv2.cvtColor(health_image, cv2.COLOR_BGR2GRAY)
        
        # Upscale the image for better OCR (health numbers are small)
        scale_factor = 3
        height, width = gray.shape
        upscaled = cv2.resize(gray, (width * scale_factor, height * scale_factor), 
                             interpolation=cv2.INTER_CUBIC)
        
        # Apply threshold to get clean black text on white background
        _, thresh = cv2.threshold(upscaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Optional: Apply morphological operations to clean up
        kernel = np.ones((2,2), np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        return cleaned
    
    def extract_number(self, image, element_type="health"):
        """Extract number from a single image area"""
        try:
            # Preprocess the image
            processed = self.preprocess_health_image(image)
            
            # Use Tesseract to extract text
            text = pytesseract.image_to_string(processed, config=self.tesseract_config)
            
            # Extract numbers using regex
            numbers = re.findall(r'\d+', text.strip())
            
            if numbers:
                # Return the first (and hopefully only) number found
                value = int(numbers[0])
                
                # Validate elixir range (0-10)
                if element_type == "elixir" and (value < 0 or value > 10):
                    return 0, False
                
                return value, True
            else:
                return 0, False
                
        except Exception as e:
            print(f"Error extracting {element_type}: {e}")
            return 0, False
    
    def classify_all_elements(self, areas, element_names):
        """Extract numbers from all areas (health and elixir)"""
        results = []
        
        for i, (area, element_name) in enumerate(zip(areas, element_names)):
            # Determine if this is elixir or health
            element_type = "elixir" if "elixir" in element_name.lower() else "health"
            
            value, success = self.extract_number(area, element_type)
            results.append({
                'element': element_name,
                'value': value,
                'type': element_type,
                'success': success
            })
            
            status = "✅" if success else "❌"
            unit = "elixir" if element_type == "elixir" else "HP"
            print(f"{element_name}: {value} {unit} {status}")
        
        return results
    
    def visualize_results(self, areas, results, element_names):
        """Visualize areas with extracted numbers"""
        # Create a 3x3 grid to accommodate 7 elements
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        fig.suptitle("Health and Elixir Detection Results")
        axes_flat = axes.flatten()
        
        for i, (area, result, element_name) in enumerate(zip(areas, results, element_names)):
            # Convert BGR to RGB for matplotlib
            area_rgb = cv2.cvtColor(area, cv2.COLOR_BGR2RGB)
            
            axes_flat[i].imshow(area_rgb)
            
            # Color code based on success
            color = 'green' if result['success'] else 'red'
            unit = "elixir" if result['type'] == "elixir" else "HP"
            title = f"{element_name}\n{result['value']} {unit}"
            axes_flat[i].set_title(title, color=color)
            axes_flat[i].axis('off')
            
            # Add colored border
            for spine in axes_flat[i].spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(2)
        
        # Hide unused subplots
        for i in range(len(areas), len(axes_flat)):
            axes_flat[i].axis('off')
        
        plt.tight_layout()
        plt.show()

    def get_game_state(self, areas, element_names):
        """Get a clean summary of the current game state"""
        results = self.classify_all_elements(areas, element_names)
        
        game_state = {
            'elixir': 0,
            'player_towers': {},
            'opponent_towers': {}
        }
        
        for result in results:
            if result['type'] == 'elixir':
                game_state['elixir'] = result['value']
            elif 'player' in result['element'].lower():
                tower_type = result['element'].replace('Player ', '')
                game_state['player_towers'][tower_type] = result['value']
            elif 'opponent' in result['element'].lower():
                tower_type = result['element'].replace('Opponent ', '')
                game_state['opponent_towers'][tower_type] = result['value']
        
        return game_state

def test_health_classification():
    """Test the complete pipeline: detection + health/elixir extraction"""
    from health_detector import HealthDetector
    
    # Initialize detector and classifier
    detector = HealthDetector()
    classifier = HealthClassifier()
    
    print("Taking screenshot and detecting areas...")
    areas = detector.detect_health_areas()
    
    print(f"\nExtracting numbers from {len(areas)} areas...")
    results = classifier.classify_all_elements(areas, detector.element_names)
    
    # Visualize results
    classifier.visualize_results(areas, results, detector.element_names)
    
    # Get clean game state summary
    print("\n" + "="*50)
    print("GAME STATE SUMMARY:")
    print("="*50)
    game_state = classifier.get_game_state(areas, detector.element_names)
    print(f"Elixir: {game_state['elixir']}")
    print("Player Towers:", game_state['player_towers'])
    print("Opponent Towers:", game_state['opponent_towers'])
    
    return areas, results

if __name__ == "__main__":
    print("Testing health and elixir classification...")
    test_health_classification()
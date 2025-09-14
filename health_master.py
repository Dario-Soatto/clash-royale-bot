import cv2
import numpy as np
import pytesseract
import re
from PIL import ImageGrab

class HealthMaster:
    def __init__(self):
        # Configure Tesseract for better number recognition
        self.tesseract_config = '--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789'
        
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
            'y1': 1173, 
            'x2': 1347,
            'y2': 1205
        }

        self.right_princess_area = {
            'x1': 1750,
            'y1': 1173, 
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
            'y1': 370, 
            'x2': 1347,
            'y2': 402
        }

        self.right_princess_area2 = {
            'x1': 1750,
            'y1': 370, 
            'x2': 1830,
            'y2': 402
        }

        self.king_area2 = {
            'x1': 1510,
            'y1': 180, 
            'x2': 1610,
            'y2': 210
        }

        # All areas in order: [elixir, player_left, player_right, player_king, opponent_left, opponent_right, opponent_king]
        self.all_areas = [
            self.elixir_area,
            self.left_princess_area,
            self.right_princess_area,
            self.king_area,
            self.left_princess_area2,
            self.right_princess_area2,
            self.king_area2
        ]
    
    def extract_areas_from_screenshot(self, screenshot):
        """Extract all health and elixir areas from a screenshot"""
        # Convert PIL Image to OpenCV format if needed
        if hasattr(screenshot, 'convert'):  # PIL Image
            screenshot_cv = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        else:  # Already numpy array
            screenshot_cv = screenshot
        
        # Extract all areas
        areas = []
        for area in self.all_areas:
            extracted_area = screenshot_cv[
                area['y1']:area['y2'],
                area['x1']:area['x2']
            ]
            areas.append(extracted_area)
        
        return areas
    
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
    
    def preprocess_health_image_advanced(self, health_image, is_elixir=False):
        """Advanced preprocessing for better OCR accuracy"""
        # Convert to grayscale
        gray = cv2.cvtColor(health_image, cv2.COLOR_BGR2GRAY)
        
        # Different scaling factors for different types
        scale_factor = 5 if is_elixir else 4  # Elixir might need more scaling
        height, width = gray.shape
        upscaled = cv2.resize(gray, (width * scale_factor, height * scale_factor), 
                             interpolation=cv2.INTER_CUBIC)
        
        # Try multiple thresholding approaches
        methods = []
        
        # Method 1: OTSU thresholding
        _, thresh1 = cv2.threshold(upscaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        methods.append(thresh1)
        
        # Method 2: Adaptive thresholding
        thresh2 = cv2.adaptiveThreshold(upscaled, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY, 11, 2)
        methods.append(thresh2)
        
        # Method 3: Manual threshold (for white text on dark background)
        _, thresh3 = cv2.threshold(upscaled, 127, 255, cv2.THRESH_BINARY)
        methods.append(thresh3)
        
        # Method 4: Inverted threshold (for dark text on light background)
        _, thresh4 = cv2.threshold(upscaled, 127, 255, cv2.THRESH_BINARY_INV)
        methods.append(thresh4)
        
        # Apply morphological operations to each method
        kernel = np.ones((2,2), np.uint8)
        cleaned_methods = []
        for method in methods:
            # Close small gaps
            closed = cv2.morphologyEx(method, cv2.MORPH_CLOSE, kernel)
            # Remove noise
            cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)
            cleaned_methods.append(cleaned)
        
        return cleaned_methods

    def extract_number(self, image, is_elixir=False):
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
                if is_elixir and (value < 0 or value > 10):
                    return 0
                
                return value
            else:
                return 0
                
        except Exception as e:
            return 0
    
    def extract_number_advanced(self, image, is_elixir=False):
        """Advanced number extraction with multiple attempts"""
        try:
            # Get multiple preprocessed versions
            processed_images = self.preprocess_health_image_advanced(image, is_elixir)
            
            # Different Tesseract configurations to try
            configs = [
                '--oem 3 --psm 8 -c tessedit_char_whitelist=0123456789',  # Current
                '--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789',  # Single text line
                '--oem 3 --psm 10 -c tessedit_char_whitelist=0123456789', # Single character
                '--oem 3 --psm 13 -c tessedit_char_whitelist=0123456789', # Raw line
            ]
            
            all_results = []
            
            # Try each preprocessing method with each config
            for processed in processed_images:
                for config in configs:
                    try:
                        text = pytesseract.image_to_string(processed, config=config)
                        numbers = re.findall(r'\d+', text.strip())
                        if numbers:
                            value = int(numbers[0])
                            # Validate ranges
                            if is_elixir and 0 <= value <= 10:
                                all_results.append(value)
                            elif not is_elixir and 0 <= value <= 9999:  # Reasonable health range
                                all_results.append(value)
                    except:
                        continue
            
            if all_results:
                # Return the most common result, or first if tie
                from collections import Counter
                return Counter(all_results).most_common(1)[0][0]
            
            return 0
            
        except Exception as e:
            print(f"OCR Error: {e}")
            return 0
    
    def get_health_and_elixir_from_screenshot(self, screenshot):
        """
        Main function: takes a screenshot and returns elixir and health values
        
        Args:
            screenshot: PIL Image or numpy array of the screenshot
        
        Returns:
            list: Array with [elixir, player_left_princess, player_right_princess, 
                  player_king, opponent_left_princess, opponent_right_princess, opponent_king]
        """
        # Extract individual areas from screenshot
        areas = self.extract_areas_from_screenshot(screenshot)
        
        # Extract numbers from each area
        values = []
        for i, area in enumerate(areas):
            is_elixir = (i == 0)  # First area is elixir
            value = self.extract_number(area, is_elixir)
            values.append(value)
        
        return values

def get_health_and_elixir(screenshot=None):
    """
    Simple function to get elixir and health values from a screenshot
    
    Args:
        screenshot: PIL Image or numpy array. If None, takes a new screenshot
    
    Returns:
        list: [elixir, player_left_princess, player_right_princess, player_king, 
               opponent_left_princess, opponent_right_princess, opponent_king]
    """
    master = HealthMaster()
    
    if screenshot is None:
        screenshot = ImageGrab.grab()
    
    return master.get_health_and_elixir_from_screenshot(screenshot)

def visualize_health_detection(screenshot=None, save_image=False, show_image=True):
    """
    Visualize the health and elixir detection areas and results
    
    Args:
        screenshot: PIL Image or numpy array. If None, takes a new screenshot
        save_image: Whether to save the visualization image
        show_image: Whether to display the image in a window
    
    Returns:
        tuple: (values, visualization_image) where values is the detection results
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    
    master = HealthMaster()
    
    if screenshot is None:
        screenshot = ImageGrab.grab()
    
    # Get the detection results
    values = master.get_health_and_elixir_from_screenshot(screenshot)
    
    # Convert screenshot to numpy array for visualization
    if hasattr(screenshot, 'convert'):  # PIL Image
        screenshot_np = np.array(screenshot)
    else:
        screenshot_np = screenshot
    
    # Create figure and axis
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    ax.imshow(screenshot_np)
    
    # Define labels and colors for each area
    area_labels = [
        "Elixir", 
        "Player Left Princess", "Player Right Princess", "Player King",
        "Opponent Left Princess", "Opponent Right Princess", "Opponent King"
    ]
    colors = ['yellow', 'lime', 'lime', 'lime', 'red', 'red', 'red']
    
    # Draw rectangles around detection areas and add value labels
    for i, (area, label, color, value) in enumerate(zip(master.all_areas, area_labels, colors, values)):
        # Create rectangle
        rect = patches.Rectangle(
            (area['x1'], area['y1']), 
            area['x2'] - area['x1'], 
            area['y2'] - area['y1'],
            linewidth=3, 
            edgecolor=color, 
            facecolor='none',
            alpha=0.8
        )
        ax.add_patch(rect)
        
        # Add label with detected value
        ax.text(
            area['x1'], 
            area['y1'] - 10, 
            f"{label}: {value}",
            fontsize=12, 
            color=color, 
            weight='bold',
            bbox=dict(boxstyle="round,pad=0.3", facecolor='black', alpha=0.7)
        )
    
    # Add title with summary
    elixir = values[0]
    player_health = values[1:4]
    opponent_health = values[4:7]
    
    title = f"Health & Elixir Detection\n"
    title += f"Elixir: {elixir} | Player Towers: {player_health} | Opponent Towers: {opponent_health}"
    ax.set_title(title, fontsize=14, weight='bold', pad=20)
    
    # Remove axis ticks and labels
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Adjust layout
    plt.tight_layout()
    
    # Save image if requested
    if save_image:
        plt.savefig('health_detection_visualization.png', dpi=150, bbox_inches='tight')
        print("Visualization saved as 'health_detection_visualization.png'")
    
    # Show image if requested
    if show_image:
        plt.show()
    
    return values, fig

# Example usage
if __name__ == "__main__":
    print("Running Health Master with Visualizer...")
    print("=" * 50)
    
    # Get values and show visualization
    values, viz_fig = visualize_health_detection(save_image=True, show_image=True)
    
    elixir = values[0]
    health_bars = values[1:]  # The 6 health values
    
    print(f"\nDetection Results:")
    print(f"Elixir: {elixir}")
    print(f"Health bars: {health_bars}")
    print(f"Player towers: {health_bars[:3]} (left princess, right princess, king)")
    print(f"Opponent towers: {health_bars[3:]} (left princess, right princess, king)")
    
    # Keep the original simple usage available too
    print(f"\n" + "=" * 50)
    print("You can also use the simple function:")
    simple_values = get_health_and_elixir()
    print(f"Simple result: {simple_values}")
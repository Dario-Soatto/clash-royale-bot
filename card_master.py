import cv2
import numpy as np
from PIL import ImageGrab
from pathlib import Path
import os

class CardMaster:
    def __init__(self, templates_dir="data/card_templates"):
        # Card area coordinates (from card_detector.py)
        self.card_area = {
            'x1': 1290,
            'y1': 1520, 
            'x2': 1980,
            'y2': 1724
        }
        
        # Calculate individual card dimensions
        self.total_width = self.card_area['x2'] - self.card_area['x1']  # 700 pixels
        self.total_height = self.card_area['y2'] - self.card_area['y1']  # 206 pixels
        self.card_width = self.total_width // 4  # 175 pixels per card
        
        # Template matching setup (from card_classifier.py)
        self.templates_dir = Path(templates_dir)
        self.templates = {}
        self.load_templates()
    
    def load_templates(self):
        """Load all template images from the templates directory"""
        if not self.templates_dir.exists():
            os.makedirs(self.templates_dir, exist_ok=True)
            print(f"Created templates directory: {self.templates_dir}")
            print("Please add your reference card images to this folder!")
            return
        
        # Supported image formats
        image_extensions = ['.png', '.jpg', '.jpeg', '.bmp']
        
        template_files = []
        for ext in image_extensions:
            template_files.extend(self.templates_dir.glob(f"*{ext}"))
        
        for template_file in template_files:
            # Use filename (without extension) as card name
            card_name = template_file.stem
            
            # Load template image
            template = cv2.imread(str(template_file))
            if template is not None:
                self.templates[card_name] = template
            else:
                print(f"Failed to load: {template_file}")
    
    def extract_cards_from_screenshot(self, screenshot):
        """Extract 4 individual card images from a screenshot"""
        # Convert PIL Image to OpenCV format if needed
        if hasattr(screenshot, 'convert'):  # PIL Image
            screenshot_cv = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        else:  # Already numpy array
            screenshot_cv = screenshot
        
        # Extract just the card area
        card_area = screenshot_cv[
            self.card_area['y1']:self.card_area['y2'],
            self.card_area['x1']:self.card_area['x2']
        ]
        
        # Split into 4 individual cards
        cards = []
        for i in range(4):
            x_start = i * self.card_width
            x_end = (i + 1) * self.card_width
            card = card_area[:, x_start:x_end]
            cards.append(card)
        
        return cards
    
    def match_card(self, card_image):
        """Match a single card image against all templates"""
        if not self.templates:
            return "unknown", 0.0
        
        best_score = 0
        best_card = "unknown"
        
        # Convert card to grayscale for better matching
        card_gray = cv2.cvtColor(card_image, cv2.COLOR_BGR2GRAY)
        
        for card_name, template in self.templates.items():
            # Convert template to grayscale
            template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
            
            # Resize template to match card dimensions
            template_resized = cv2.resize(template_gray, 
                                        (card_gray.shape[1], card_gray.shape[0]))
            
            # Perform template matching
            result = cv2.matchTemplate(card_gray, template_resized, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(result)
            
            # Keep track of best match
            if max_val > best_score:
                best_score = max_val
                best_card = card_name
        
        return best_card, best_score
    
    def get_cards_from_screenshot(self, screenshot, confidence_threshold=0.6):
        """
        Main function: takes a screenshot and returns an array of card names
        
        Args:
            screenshot: PIL Image or numpy array of the screenshot
            confidence_threshold: minimum confidence to classify a card (default 0.6)
        
        Returns:
            list: Array of card names (strings), e.g. ["knight", "fireball", "arrows", "giant"]
        """
        # Extract individual card images from screenshot
        card_images = self.extract_cards_from_screenshot(screenshot)
        
        # Classify each card
        card_names = []
        for card_image in card_images:
            card_name, confidence = self.match_card(card_image)
            
            # Only include cards above confidence threshold
            card_names.append(card_name)
        
        return card_names

def get_cards_in_hand(screenshot=None, confidence_threshold=0.6):
    """
    Simple function to get cards from a screenshot
    
    Args:
        screenshot: PIL Image or numpy array. If None, takes a new screenshot
        confidence_threshold: minimum confidence to classify a card
    
    Returns:
        list: Array of card names
    """
    master = CardMaster()
    
    if screenshot is None:
        screenshot = ImageGrab.grab()
    
    return master.get_cards_from_screenshot(screenshot, confidence_threshold)

# Example usage
if __name__ == "__main__":
    # Simple usage - just get the cards
    cards = get_cards_in_hand()
    print(f"Cards in hand: {cards}")
    

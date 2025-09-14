import cv2
import numpy as np
from PIL import ImageGrab
import matplotlib.pyplot as plt
import os

class CardDetector:
    def __init__(self):
        # Card area coordinates (based on your measurements)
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
        
        print(f"Card area: {self.total_width}x{self.total_height}")
        print(f"Individual card size: {self.card_width}x{self.total_height}")
    
    def take_screenshot(self):
        """Take screenshot and extract card area"""
        screenshot = ImageGrab.grab()
        screenshot_cv = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        
        # Extract just the card area
        card_area = screenshot_cv[
            self.card_area['y1']:self.card_area['y2'],
            self.card_area['x1']:self.card_area['x2']
        ]
        
        return card_area
    
    def segment_cards(self, card_area_image):
        """Split the card area into 4 individual cards"""
        cards = []
        
        for i in range(4):
            # Calculate x boundaries for each card
            x_start = i * self.card_width
            x_end = (i + 1) * self.card_width
            
            # Extract individual card
            card = card_area_image[:, x_start:x_end]
            cards.append(card)
        
        return cards
    
    def detect_cards(self):
        """Main method: take screenshot and return 4 card images"""
        card_area = self.take_screenshot()
        cards = self.segment_cards(card_area)
        return cards
    
    def save_cards(self, cards, prefix="card"):
        """Save individual cards to files for inspection"""
        os.makedirs("screenshots", exist_ok=True)
        
        for i, card in enumerate(cards):
            filename = f"screenshots/{prefix}_{i+1}.png"
            cv2.imwrite(filename, card)
            print(f"Saved {filename} - size: {card.shape[1]}x{card.shape[0]}")
    
    def visualize_cards(self, cards):
        """Display all 4 cards in a grid"""
        fig, axes = plt.subplots(1, 4, figsize=(15, 4))
        fig.suptitle("Detected Cards in Hand")
        
        for i, card in enumerate(cards):
            # Convert BGR to RGB for matplotlib
            card_rgb = cv2.cvtColor(card, cv2.COLOR_BGR2RGB)
            
            axes[i].imshow(card_rgb)
            axes[i].set_title(f"Card {i+1}")
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()

def test_card_detection():
    """Test the card detection system"""
    detector = CardDetector()
    
    print("Taking screenshot and detecting cards...")
    cards = detector.detect_cards()
    
    print(f"Detected {len(cards)} cards")
    
    # Save cards for inspection
    detector.save_cards(cards, "test_card")
    
    # Visualize the results
    detector.visualize_cards(cards)
    
    return cards

if __name__ == "__main__":
    print("Testing card detection with your coordinates...")
    cards = test_card_detection()
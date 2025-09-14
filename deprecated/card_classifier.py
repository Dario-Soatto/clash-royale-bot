import cv2
import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt

class CardClassifier:
    def __init__(self, templates_dir="data/card_templates"):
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
        
        print(f"Loading templates from {self.templates_dir}...")
        
        for template_file in template_files:
            # Use filename (without extension) as card name
            card_name = template_file.stem
            
            # Load template image
            template = cv2.imread(str(template_file))
            if template is not None:
                self.templates[card_name] = template
                print(f"Loaded template: {card_name} - {template.shape[1]}x{template.shape[0]}")
            else:
                print(f"Failed to load: {template_file}")
        
        print(f"Total templates loaded: {len(self.templates)}")
    
    def match_card(self, card_image, method=cv2.TM_CCOEFF_NORMED):
        """
        Match a card image against all templates
        Returns: (best_match_name, confidence_score)
        """
        if not self.templates:
            return "unknown", 0.0
        
        best_match = None
        best_score = 0
        best_card = "unknown"
        
        # Convert card to grayscale for better matching
        card_gray = cv2.cvtColor(card_image, cv2.COLOR_BGR2GRAY)
        
        for card_name, template in self.templates.items():
            # Convert template to grayscale
            template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
            
            # Resize template to match card dimensions (important!)
            template_resized = cv2.resize(template_gray, 
                                        (card_gray.shape[1], card_gray.shape[0]))
            
            # Perform template matching
            result = cv2.matchTemplate(card_gray, template_resized, method)
            _, max_val, _, _ = cv2.minMaxLoc(result)
            
            # Keep track of best match
            if max_val > best_score:
                best_score = max_val
                best_card = card_name
                best_match = template_resized
        
        return best_card, best_score
    
    def classify_cards(self, cards, confidence_threshold=0.6):
        """
        Classify a list of card images
        Returns: list of (card_name, confidence) tuples
        """
        results = []
        
        for i, card in enumerate(cards):
            card_name, confidence = self.match_card(card)
            results.append((card_name, confidence))
            
            status = "✅" if confidence > confidence_threshold else "❌"
            print(f"Card {i+1}: {card_name} (confidence: {confidence:.3f}) {status}")
        
        return results
    
    def visualize_classification(self, cards, results):
        """Show cards with their classifications"""
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        fig.suptitle("Card Classification Results")
        
        for i, (card, (card_name, confidence)) in enumerate(zip(cards, results)):
            # Convert BGR to RGB for matplotlib
            card_rgb = cv2.cvtColor(card, cv2.COLOR_BGR2RGB)
            
            axes[i].imshow(card_rgb)
            axes[i].set_title(f"{card_name}\n({confidence:.3f})")
            axes[i].axis('off')
            
            # Color code the border based on confidence
            color = 'green' if confidence > 0.6 else 'red'
            for spine in axes[i].spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(3)
        
        plt.tight_layout()
        plt.show()

def test_classification():
    """Test the complete pipeline: detection + classification"""
    from card_detector import CardDetector
    
    # Initialize both detector and classifier
    detector = CardDetector()
    classifier = CardClassifier()
    
    print("Taking screenshot and detecting cards...")
    cards = detector.detect_cards()
    
    print("\nClassifying cards...")
    results = classifier.classify_cards(cards)
    
    # Show results
    classifier.visualize_classification(cards, results)
    
    return cards, results

if __name__ == "__main__":
    print("Testing card classification...")
    test_classification()
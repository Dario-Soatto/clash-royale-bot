import pyautogui
import cv2
import numpy as np
from PIL import ImageGrab
import matplotlib.pyplot as plt

def verify_coordinates():
    """Verify that screenshot coordinates match click coordinates"""
    
    print("🔍 COORDINATE SYSTEM VERIFICATION")
    print("=" * 50)
    
    # Card area from card_master.py
    card_area = {
        'x1': 1290,
        'y1': 1520, 
        'x2': 1980,
        'y2': 1724
    }
    
    # Calculate card positions (like action_master.py does)
    total_width = card_area['x2'] - card_area['x1']  # 690 pixels
    card_width = total_width // 4  # 172.5 pixels per card
    
    # Card click positions (corrected)
    card_positions = {}
    for i in range(4):
        # Center of each card
        card_center_x = card_area['x1'] + (i * card_width) + (card_width // 2)
        card_center_y = card_area['y1'] + ((card_area['y2'] - card_area['y1']) // 2)
        card_positions[i] = (int(card_center_x), int(card_center_y))
    
    print(f"📱 Card area bounds: {card_area}")
    print(f"📏 Total width: {total_width}, Card width: {card_width}")
    print(f"🎯 Calculated card positions:")
    for i, (x, y) in card_positions.items():
        print(f"   Card {i+1}: ({x}, {y})")
    
    # Take screenshot and show the actual card area
    print(f"\n📸 Taking screenshot to verify...")
    screenshot = ImageGrab.grab()
    screenshot_np = np.array(screenshot)
    
    # Extract card area from screenshot
    card_area_img = screenshot_np[
        card_area['y1']:card_area['y2'],
        card_area['x1']:card_area['x2']
    ]
    
    print(f"📊 Card area image shape: {card_area_img.shape}")
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Show full screenshot with card area highlighted
    ax1.imshow(screenshot_np)
    ax1.set_title("Full Screenshot")
    
    # Draw card area rectangle
    rect = plt.Rectangle((card_area['x1'], card_area['y1']), 
                        total_width, card_area['y2'] - card_area['y1'],
                        linewidth=2, edgecolor='red', facecolor='none')
    ax1.add_patch(rect)
    
    # Mark card positions
    for i, (x, y) in card_positions.items():
        ax1.plot(x, y, 'ro', markersize=10)
        ax1.text(x, y-30, f'Card {i+1}', ha='center', color='red', fontweight='bold')
    
    ax1.set_xlim(card_area['x1']-100, card_area['x2']+100)
    ax1.set_ylim(card_area['y2']+100, card_area['y1']-100)  # Flip Y axis
    
    # Show just the card area
    ax2.imshow(card_area_img)
    ax2.set_title("Card Area Only")
    
    # Mark card boundaries in card area
    for i in range(4):
        x_start = i * card_width
        x_center = x_start + card_width // 2
        ax2.axvline(x=x_start, color='blue', linestyle='--', alpha=0.7)
        ax2.plot(x_center, card_area_img.shape[0]//2, 'bo', markersize=8)
        ax2.text(x_center, 20, f'C{i+1}', ha='center', color='blue', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('coordinate_verification.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Test actual clicks
    print(f"\n🖱️  CLICK TEST")
    print("Will click on each calculated card position...")
    
    pyautogui.FAILSAFE = False
    
    for i, (x, y) in card_positions.items():
        print(f"   Clicking Card {i+1} at ({x}, {y})")
        
        # Move mouse to show position
        pyautogui.moveTo(x, y)
        input(f"     Mouse is at Card {i+1} position. Press Enter to click...")
        pyautogui.click()
        
        # Check where mouse ended up
        actual_x, actual_y = pyautogui.position()
        print(f"     Mouse ended up at: ({actual_x}, {actual_y})")

if __name__ == "__main__":
    verify_coordinates()



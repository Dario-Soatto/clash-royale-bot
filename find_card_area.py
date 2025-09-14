import cv2
import numpy as np
from PIL import ImageGrab
import matplotlib.pyplot as plt

def take_screenshot():
    """Take a screenshot and convert to OpenCV format"""
    screenshot = ImageGrab.grab()
    # Convert PIL image to OpenCV format (BGR)
    screenshot_cv = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
    return screenshot_cv

def interactive_area_selector():
    """Interactive tool to help select the card area"""
    print("Taking screenshot...")
    screenshot = take_screenshot()
    
    # Convert back to RGB for matplotlib display
    screenshot_rgb = cv2.cvtColor(screenshot, cv2.COLOR_BGR2RGB)
    
    # Create figure
    plt.figure(figsize=(12, 8))
    plt.imshow(screenshot_rgb)
    plt.title("Click and drag to select the card area\nClose window when done")
    plt.axis('on')
    
    # Show coordinates when clicking
    def onclick(event):
        if event.xdata is not None and event.ydata is not None:
            x, y = int(event.xdata), int(event.ydata)
            print(f"Clicked at: x={x}, y={y}")
    
    plt.connect('button_press_event', onclick)
    plt.show()
    
    return screenshot

def test_card_area(x1, y1, x2, y2):
    """Test a specific area and show the cropped region"""
    screenshot = take_screenshot()
    
    # Crop the specified area
    card_area = screenshot[y1:y2, x1:x2]
    
    # Convert to RGB for display
    card_area_rgb = cv2.cvtColor(card_area, cv2.COLOR_BGR2RGB)
    
    # Display the cropped area
    plt.figure(figsize=(10, 4))
    plt.imshow(card_area_rgb)
    plt.title(f"Card area: x1={x1}, y1={y1}, x2={x2}, y2={y2}")
    plt.axis('on')
    plt.show()
    
    # Save the cropped area for reference
    cv2.imwrite('screenshots/card_area_test.png', card_area)
    print(f"Saved test image to: screenshots/card_area_test.png")
    print(f"Card area dimensions: {card_area.shape[1]} x {card_area.shape[0]}")

if __name__ == "__main__":
    print("Step 1: Taking full screenshot to identify card area...")
    screenshot = interactive_area_selector()
    
    print("\nStep 2: Once you identify coordinates, test them:")
    print("Example usage:")
    print("test_card_area(x1=100, y1=500, x2=800, y2=650)")
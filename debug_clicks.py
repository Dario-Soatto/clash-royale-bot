import pyautogui
import time
import numpy as np
from game_state_master import get_state

class ActionMaster:
    def __init__(self, debug=True):
        self.debug = debug
        
        # Get screen info for validation
        self.screen_width, self.screen_height = pyautogui.size()
        
        if self.debug:
            print(f"🖥️  Screen size: {self.screen_width} x {self.screen_height}")
        
        # Card positions - you may need to adjust these based on your actual screen
        self.card_positions = {
            0: (1377, 1622),   # Card 1 center (1290 + 87)
            1: (1552, 1622),   # Card 2 center (1465 + 87)
            2: (1727, 1622),   # Card 3 center (1640 + 87)
            3: (1902, 1622),   # Card 4 center (1815 + 87)
        }
        
        # Game arena area
        self.arena_bounds = {
            'x1': 1090,  # Left boundary
            'y1': 156,   # Top boundary  
            'x2': 2000,  # Right boundary
            'y2': 1796   # Bottom boundary
        }
        
        # Calculate arena dimensions
        self.arena_width = self.arena_bounds['x2'] - self.arena_bounds['x1']
        self.arena_height = self.arena_bounds['y2'] - self.arena_bounds['y1']
        
        # Validate coordinates
        self.validate_coordinates()
        
        #

import pyautogui
import time

def debug_screen_info():
    """Debug screen and coordinate information"""
    print("🔍 SCREEN DEBUG INFORMATION")
    print("=" * 50)
    
    # Get screen size
    screen_width, screen_height = pyautogui.size()
    print(f"Screen size: {screen_width} x {screen_height}")
    
    # Get current mouse position
    current_x, current_y = pyautogui.position()
    print(f"Current mouse position: ({current_x}, {current_y})")
    
    # Test coordinates from action_master
    card_positions = {
        0: (1290 + 87, 1622),   # Card 1 center
        1: (1465 + 87, 1622),   # Card 2 center
        2: (1640 + 87, 1622),   # Card 3 center  
        3: (1815 + 87, 1622),   # Card 4 center
    }
    
    arena_bounds = {
        'x1': 1090,  'y1': 156,   
        'x2': 2000,  'y2': 1796   
    }
    
    print(f"\n📱 Expected Coordinates:")
    print(f"Card positions: {card_positions}")
    print(f"Arena bounds: {arena_bounds}")
    
    # Check if coordinates are within screen bounds
    print(f"\n✅ Coordinate Validation:")
    for i, (x, y) in card_positions.items():
        valid = (0 <= x <= screen_width) and (0 <= y <= screen_height)
        print(f"Card {i+1} at ({x}, {y}): {'✅ Valid' if valid else '❌ INVALID'}")
    
    arena_valid = (0 <= arena_bounds['x2'] <= screen_width) and (0 <= arena_bounds['y2'] <= screen_height)
    print(f"Arena bounds: {'✅ Valid' if arena_valid else '❌ INVALID'}")
    
    return screen_width, screen_height

def test_safe_click(x, y, description=""):
    """Test clicking at coordinates with safety checks"""
    screen_width, screen_height = pyautogui.size()
    
    print(f"\n🎯 Testing click: {description}")
    print(f"Target coordinates: ({x}, {y})")
    
    # Validate coordinates
    if not (0 <= x <= screen_width and 0 <= y <= screen_height):
        print(f"❌ INVALID coordinates - outside screen bounds!")
        return False
    
    # Move mouse first (without clicking)
    print(f"Moving mouse to ({x}, {y})...")
    try:
        pyautogui.moveTo(x, y, duration=1.0)  # Slow movement to see what happens
        time.sleep(1)
        
        # Get actual position after move
        actual_x, actual_y = pyautogui.position()
        print(f"Actual mouse position: ({actual_x}, {actual_y})")
        
        if abs(actual_x - x) > 5 or abs(actual_y - y) > 5:
            print(f"⚠️  Mouse didn't move to expected position!")
            print(f"Expected: ({x}, {y}), Got: ({actual_x}, {actual_y})")
        
        return True
    except Exception as e:
        print(f"❌ Error moving mouse: {e}")
        return False

if __name__ == "__main__":
    print("🐛 Clash Royale Click Debug Tool")
    
    # Disable failsafe temporarily for testing
    pyautogui.FAILSAFE = False
    
    # Get screen info
    screen_width, screen_height = debug_screen_info()
    
    print(f"\n🧪 TESTING MOUSE MOVEMENT (No Clicking)")
    print("=" * 50)
    
    # Test card positions
    card_positions = {
        0: (1290 + 87, 1622),   # Card 1 center
        1: (1465 + 87, 1622),   # Card 2 center
    }
    
    for i, (x, y) in card_positions.items():
        test_safe_click(x, y, f"Card {i+1}")
        
        # Wait and ask user to confirm
        input(f"Press Enter to continue to next test...")
    
    # Test arena center
    arena_center_x = 1090 + (2000 - 1090) // 2  # 1545
    arena_center_y = 156 + (1796 - 156) // 2    # 976
    
    test_safe_click(arena_center_x, arena_center_y, "Arena center")
    
    print(f"\n✅ Debug complete!")
    print(f"If coordinates look wrong, you may need to:")
    print(f"1. Check if you're using multiple monitors")
    print(f"2. Verify screen resolution/scaling")
    print(f"3. Measure actual card/arena positions in your game")

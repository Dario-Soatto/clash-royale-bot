import pyautogui
import time

def test_single_click():
    """Test a single click at the specified coordinates"""
    
    # The coordinates you want to test
    x = 1290 + 87  # 1377
    y = 1622
    
    print(f"🎯 Testing single click at coordinates: ({x}, {y})")
    
    # Get current screen size for reference
    screen_width, screen_height = pyautogui.size()
    print(f"📺 Screen size: {screen_width} x {screen_height}")
    
    # Check if coordinates are within screen bounds
    if x > screen_width or y > screen_height:
        print(f"⚠️  WARNING: Coordinates ({x}, {y}) are outside screen bounds!")
        print(f"   Screen size is only {screen_width} x {screen_height}")
        return False
    
    # Show current mouse position
    current_x, current_y = pyautogui.position()
    print(f"🖱️  Current mouse position: ({current_x}, {current_y})")
    
    # Disable failsafe
    pyautogui.FAILSAFE = False
    
    print(f"⏰ Clicking in 3 seconds... Move your mouse to see current position")
    for i in range(3, 0, -1):
        time.sleep(1)
        curr_x, curr_y = pyautogui.position()
        print(f"   {i}... Mouse at ({curr_x}, {curr_y})")
    
    # Perform the click
    print(f"🖱️  CLICKING at ({x}, {y})")
    pyautogui.click(x, y)
    
    # Show final mouse position
    final_x, final_y = pyautogui.position()
    print(f"✅ Click completed. Mouse now at: ({final_x}, {final_y})")
    
    return True

if __name__ == "__main__":
    print("🔧 Single Click Test Script")
    print("=" * 40)
    
    test_single_click()
    
    print("\n" + "=" * 40)
    print("Test completed!")

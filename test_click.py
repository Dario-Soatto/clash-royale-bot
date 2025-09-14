import pyautogui
import time

def test_center_click():
    """Test clicking the center of the screen"""
    
    # Get screen size
    screen_width, screen_height = pyautogui.size()
    center_x = screen_width // 2
    center_y = screen_height // 2
    
    print(f"🖥️  Screen size: {screen_width}×{screen_height}")
    print(f"📍 Center coordinates: ({center_x}, {center_y})")
    
    # Disable failsafe
    pyautogui.FAILSAFE = False
    
    # Give user time to see where cursor is
    print("\n⏰ Clicking center of screen in 3 seconds...")
    for i in range(3, 0, -1):
        print(f"   {i}...")
        time.sleep(1)
    
    # Click center
    print("🖱️  Clicking center now!")
    pyautogui.click(950, 700)
    
    print("✅ Click completed!")
    
    # Show current mouse position
    current_x, current_y = pyautogui.position()
    print(f"🖱️  Current mouse position: ({current_x}, {current_y})")

def test_specific_coordinates():
    """Test clicking specific coordinates to debug the issue"""
    
    print("\n🔧 Testing specific coordinates...")
    
    # Test coordinates from your action_master
    test_coords = [
        (1377, 1622, "Card 1 position"),
        (1552, 1622, "Card 2 position"), 
        (1545, 976, "Arena center"),
        (1090, 156, "Arena top-left"),
        (2000, 1796, "Arena bottom-right")
    ]
    
    for x, y, description in test_coords:
        print(f"\n📍 Testing {description}: ({x}, {y})")
        print("   Clicking in 2 seconds...")
        time.sleep(2)
        
        try:
            pyautogui.click(x, y)
            current_x, current_y = pyautogui.position()
            print(f"   ✅ Clicked! Mouse now at: ({current_x}, {current_y})")
        except Exception as e:
            print(f"   ❌ Error: {e}")
        
        time.sleep(1)

def show_mouse_info():
    """Show current mouse position and screen info"""
    
    print("🖱️  Mouse Information:")
    print("=" * 40)
    
    # Get screen size
    screen_width, screen_height = pyautogui.size()
    print(f"Screen size: {screen_width}×{screen_height}")
    
    # Get current mouse position
    x, y = pyautogui.position()
    print(f"Current mouse position: ({x}, {y})")
    
    # Check if coordinates are reasonable
    if x < 0 or y < 0 or x > screen_width or y > screen_height:
        print("⚠️  WARNING: Mouse position seems outside screen bounds!")
    
    # Show relative position
    rel_x = x / screen_width
    rel_y = y / screen_height
    print(f"Relative position: ({rel_x:.3f}, {rel_y:.3f})")

if __name__ == "__main__":
    print("🎯 Screen Click Test")
    print("=" * 50)
    
    # Show current mouse info
    show_mouse_info()
    
    # Test center click
    test_center_click()
    
    # Wait a bit
    time.sleep(2)
    
    # Test specific coordinates
    response = input("\nTest specific coordinates? (y/n): ")
    if response.lower() == 'y':
        test_specific_coordinates()
    
    print("\n✅ Test completed!")

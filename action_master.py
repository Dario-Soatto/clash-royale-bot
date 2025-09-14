import pyautogui
import time
import numpy as np
from game_state_master import get_state

class ActionMaster:
    def __init__(self):
        # Card positions (corrected coordinates from user testing)
        self.card_positions = {
            0: (700, 800),   # Card 1
            1: (780, 800),   # Card 2
            2: (860, 800),   # Card 3  
            3: (940, 800),   # Card 4
        }
        
        # Game arena area (corrected boundaries from user testing)
        self.arena_bounds = {
            'x1': 580,   # Left boundary (top-left corner)
            'y1': 430,   # Top boundary
            'x2': 960,   # Right boundary (bottom-right corner)
            'y2': 700    # Bottom boundary
        }
        
        # Calculate arena dimensions
        self.arena_width = self.arena_bounds['x2'] - self.arena_bounds['x1']  # 380 pixels
        self.arena_height = self.arena_bounds['y2'] - self.arena_bounds['y1']  # 270 pixels
        
        # Disable pyautogui failsafe for automated play
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0.1  # Small delay between actions
        
        print(f"🎯 ActionMaster initialized:")
        print(f"   Card positions: {self.card_positions}")
        print(f"   Arena bounds: {self.arena_bounds}")
        print(f"   Arena size: {self.arena_width}×{self.arena_height} pixels")
    
    def do_nothing(self):
        """
        Action 0: Do nothing (wait/pass turn)
        """
        time.sleep(0.1)  # Small wait
        return True
    
    def select_card(self, card_index):
        """
        Select a card by clicking on it
        
        Args:
            card_index: 0-3 for cards 1-4
        
        Returns:
            bool: Success of card selection
        """
        if card_index not in self.card_positions:
            print(f"Invalid card index: {card_index}")
            return False
        
        x, y = self.card_positions[card_index]
        print(f"🃏 Selecting card {card_index + 1} at ({x}, {y})")
        
        try:
            pyautogui.click(x, y)
            time.sleep(0.1)  # Wait for card selection
            return True
        except Exception as e:
            print(f"Error selecting card: {e}")
            return False
    
    def place_card_pixel(self, x, y):
        """
        Place selected card at specific pixel coordinates
        
        Args:
            x, y: Pixel coordinates within arena bounds
        
        Returns:
            bool: Success of card placement
        """
        # Validate coordinates are within arena
        if not (self.arena_bounds['x1'] <= x <= self.arena_bounds['x2'] and 
                self.arena_bounds['y1'] <= y <= self.arena_bounds['y2']):
            print(f"Invalid coordinates ({x}, {y}) - outside arena bounds")
            print(f"Arena bounds: x={self.arena_bounds['x1']}-{self.arena_bounds['x2']}, y={self.arena_bounds['y1']}-{self.arena_bounds['y2']}")
            return False
        
        print(f"📍 Placing card at pixel ({x}, {y})")
        
        try:
            pyautogui.click(x, y)
            time.sleep(0.1)  # Wait for card placement
            return True
        except Exception as e:
            print(f"Error placing card: {e}")
            return False
    
    def place_card_normalized(self, norm_x, norm_y):
        """
        Place selected card at normalized coordinates (0-1 range)
        
        Args:
            norm_x, norm_y: Normalized coordinates (0.0 to 1.0)
        
        Returns:
            bool: Success of card placement
        """
        # Convert normalized coordinates to pixels
        pixel_x = int(self.arena_bounds['x1'] + (norm_x * self.arena_width))
        pixel_y = int(self.arena_bounds['y1'] + (norm_y * self.arena_height))
        
        return self.place_card_pixel(pixel_x, pixel_y)
    
    def play_card(self, card_index, x, y, normalized=False):
        """
        Complete action: select card and place it
        
        Args:
            card_index: 0-3 for cards 1-4
            x, y: Placement coordinates
            normalized: If True, x,y are 0-1 normalized; if False, x,y are pixels
        
        Returns:
            bool: Success of complete action
        """
        # First select the card
        if not self.select_card(card_index):
            return False
        
        # Then place the card
        if normalized:
            return self.place_card_normalized(x, y)
        else:
            return self.place_card_pixel(int(x), int(y))
    
    def execute_action(self, action_array):
        """
        Execute action from RL agent output
        
        Args:
            action_array: Action encoding - see get_action_space() for format
        
        Returns:
            bool: Success of action execution
        """
        action_type = action_array[0]
        
        if action_type == 0:
            # Do nothing
            return self.do_nothing()
        elif action_type == 1:
            # Play card
            card_index = int(action_array[1])
            norm_x = action_array[2]
            norm_y = action_array[3]
            return self.play_card(card_index, norm_x, norm_y, normalized=True)
        else:
            print(f"Unknown action type: {action_type}")
            return False

def get_action_space():
    """
    Define the action space for the RL agent
    
    Returns:
        dict: Action space specification
    """
    return {
        'type': 'continuous',
        'shape': (4,),  # [action_type, card_index, x, y]
        'description': {
            'action_type': 'int 0-1 (0=do_nothing, 1=play_card)',
            'card_index': 'int 0-3 (which card to play)',
            'x': 'float 0-1 (normalized x position)',
            'y': 'float 0-1 (normalized y position)'
        },
        'bounds': {
            'action_type': [0, 1],
            'card_index': [0, 3], 
            'x': [0, 1],
            'y': [0, 1]
        }
    }

def get_discrete_action_space(grid_size=8):
    """
    Alternative: discrete action space with grid-based placement
    
    Args:
        grid_size: Divide arena into grid_size x grid_size positions
    
    Returns:
        dict: Discrete action space specification
    """
    # Total actions = 1 (do nothing) + 4 (cards) * grid_size^2 (positions)
    total_actions = 1 + (4 * grid_size * grid_size)
    
    return {
        'type': 'discrete',
        'n': total_actions,
        'description': {
            'action_0': 'do_nothing',
            'actions_1_to_n': f'play_card_i_at_grid_position_j (4 cards × {grid_size}×{grid_size} positions)'
        },
        'grid_size': grid_size
    }

def execute_discrete_action(action_id, grid_size=8):
    """
    Execute discrete action
    
    Args:
        action_id: Integer action ID
        grid_size: Grid size for position discretization
    
    Returns:
        bool: Success of action execution
    """
    master = ActionMaster()
    
    if action_id == 0:
        # Do nothing
        return master.do_nothing()
    else:
        # Calculate card and position from action_id
        action_id -= 1  # Remove do_nothing action
        
        card_index = action_id // (grid_size * grid_size)
        position_id = action_id % (grid_size * grid_size)
        
        grid_x = position_id % grid_size
        grid_y = position_id // grid_size
        
        # Convert grid position to normalized coordinates
        norm_x = (grid_x + 0.5) / grid_size  # +0.5 for center of grid cell
        norm_y = (grid_y + 0.5) / grid_size
        
        return master.play_card(card_index, norm_x, norm_y, normalized=True)

# Convenience functions for RL integration
def take_action(action_array):
    """Simple function to execute an action"""
    master = ActionMaster()
    return master.execute_action(action_array)

def take_discrete_action(action_id, grid_size=8):
    """Simple function to execute a discrete action"""
    return execute_discrete_action(action_id, grid_size)

# Example usage and testing
if __name__ == "__main__":
    print("🎮 Clash Royale Action Master")
    print("=" * 50)
    
    master = ActionMaster()
    
    print("🔧 Action Space Information:")
    action_space = get_action_space()
    print(f"  Continuous Action Space: {action_space['shape']}")
    print(f"  Description: {action_space['description']}")
    
    discrete_space = get_discrete_action_space(grid_size=8)
    print(f"  Discrete Action Space: {discrete_space['n']} total actions")
    
    print("\n🎯 Example Actions:")
    
    # Example 1: Do nothing
    print("1. Doing nothing...")
    master.do_nothing()
    
    # Example 2: Play card 0 at center of arena
    print("2. Playing card 1 at arena center...")
    success = master.play_card(0, 0.5, 0.5, normalized=True)
    print(f"   Success: {success}")
    
    # Example 3: Using action array format
    print("3. Using action array format...")
    action = [1, 1, 0.3, 0.7]  # Play card 2 at position (0.3, 0.7)
    success = master.execute_action(action)
    print(f"   Action {action} - Success: {success}")
    
    # Example 4: Test all card positions
    print("4. Testing all card positions...")
    input("Press Enter to test clicking each card position...")
    for i in range(4):
        print(f"   Clicking card {i+1}...")
        master.select_card(i)
        time.sleep(0.5)
    
    # Example 5: Test arena boundaries
    print("5. Testing arena boundaries...")
    input("Press Enter to test arena corner clicks...")
    corners = [
        (0.0, 0.0, "Top-left"),
        (1.0, 0.0, "Top-right"), 
        (0.0, 1.0, "Bottom-left"),
        (1.0, 1.0, "Bottom-right"),
        (0.5, 0.5, "Center")
    ]
    
    for norm_x, norm_y, name in corners:
        print(f"   Testing {name} at normalized ({norm_x}, {norm_y})")
        pixel_x = int(master.arena_bounds['x1'] + (norm_x * master.arena_width))
        pixel_y = int(master.arena_bounds['y1'] + (norm_y * master.arena_height))
        print(f"   Pixel coordinates: ({pixel_x}, {pixel_y})")
        master.place_card_normalized(norm_x, norm_y)
        time.sleep(0.5)
    
    print("\n✅ Action system ready for RL training!")

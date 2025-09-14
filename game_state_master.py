from PIL import ImageGrab
from card_master import get_cards_in_hand
from health_master import get_health_and_elixir
from troops_master import get_simple_troops_array
import numpy as np

def get_state(screenshot=None):
    """
    Get complete game state from a single screenshot
    
    Args:
        screenshot: PIL Image or numpy array. If None, takes a new screenshot
    
    Returns:
        dict: Complete game state with format:
        {
            'cards': ['knight', 'fireball', 'arrows', 'giant'],
            'health_and_elixir': [8, 2847, 2847, 4824, 2847, 2847, 4824],  # [elixir, player_towers..., opponent_towers...]
            'troops': [[x, y, 'ally_knight', 'ally'], [x, y, 'enemy_archer', 'enemy'], ...],
            'summary': {
                'total_cards': 4,
                'elixir': 8,
                'total_troops': 5,
                'ally_troops': 2,
                'enemy_troops': 3
            }
        }
    """
    # Take screenshot once if not provided
    if screenshot is None:
        screenshot = ImageGrab.grab()
    
    print("🎮 Getting complete game state...")
    
    # Get all game state components using the same screenshot
    print("🃏 Detecting cards...")
    cards = get_cards_in_hand(screenshot)
    
    print("💚 Getting health and elixir...")
    health_and_elixir = get_health_and_elixir(screenshot)
    
    print("⚔️  Detecting troops...")
    troops = get_simple_troops_array(screenshot)
    
    # Create summary statistics
    elixir = health_and_elixir[0] if health_and_elixir else 0
    ally_troops = len([t for t in troops if len(t) >= 4 and t[3] == 'ally'])
    enemy_troops = len([t for t in troops if len(t) >= 4 and t[3] == 'enemy'])
    
    summary = {
        'total_cards': len(cards),
        'elixir': elixir,
        'total_troops': len(troops),
        'ally_troops': ally_troops,
        'enemy_troops': enemy_troops
    }
    
    # Return complete state
    state = {
        'cards': cards,
        'health_and_elixir': health_and_elixir,
        'troops': troops,
        'summary': summary
    }
    
    return state

def print_game_state(state):
    """
    Print a nice formatted summary of the game state
    
    Args:
        state: Dictionary returned by get_state()
    """
    print("\n" + "="*60)
    print("🎮 CLASH ROYALE GAME STATE")
    print("="*60)
    
    # Cards section
    print(f"🃏 CARDS IN HAND ({state['summary']['total_cards']}):")
    for i, card in enumerate(state['cards'], 1):
        print(f"   {i}. {card}")
    
    # Health and Elixir section
    health_data = state['health_and_elixir']
    if len(health_data) >= 7:
        elixir = health_data[0]
        player_towers = health_data[1:4]  # left princess, right princess, king
        opponent_towers = health_data[4:7]  # left princess, right princess, king
        
        print(f"\n⚡ ELIXIR: {elixir}")
        print(f"💚 PLAYER TOWERS: Left Princess: {player_towers[0]} | Right Princess: {player_towers[1]} | King: {player_towers[2]}")
        print(f"❤️  OPPONENT TOWERS: Left Princess: {opponent_towers[0]} | Right Princess: {opponent_towers[1]} | King: {opponent_towers[2]}")
    
    # Troops section
    print(f"\n⚔️  BATTLEFIELD ({state['summary']['total_troops']} troops):")
    print(f"   💚 Ally troops: {state['summary']['ally_troops']}")
    print(f"   ❤️  Enemy troops: {state['summary']['enemy_troops']}")
    
    if state['troops']:
        print("\n   Troop Details:")
        for i, troop in enumerate(state['troops'], 1):
            if len(troop) >= 4:
                x, y, troop_type, team = troop[:4]
                team_emoji = "💚" if team == 'ally' else "❤️ "
                print(f"      {i}. {team_emoji} {troop_type} at ({x:.3f}, {y:.3f})")
    
    print("="*60)

def get_score(state):
    """
    Calculate game score based on tower health
    
    Args:
        state: Dictionary returned by get_state()
    
    Returns:
        int: Score difference (my_score - opponent_score)
             Positive = winning, Negative = losing
    """
    if len(state['health_and_elixir']) < 7:
        return 0  # Can't calculate score without health data
    
    # Extract tower health values
    # [elixir, player_left_princess, player_right_princess, player_king, 
    #  opponent_left_princess, opponent_right_princess, opponent_king]
    health_data = state['health_and_elixir']
    
    # My towers
    my_left_princess = health_data[1]
    my_right_princess = health_data[2] 
    my_king = health_data[3]
    
    # Opponent towers
    opponent_left_princess = health_data[4]
    opponent_right_princess = health_data[5]
    opponent_king = health_data[6]
    
    # Calculate my score
    my_tower_sum = my_left_princess + my_right_princess + my_king
    if my_left_princess == 0 or my_right_princess == 0:
        my_score = my_tower_sum  # Princess tower destroyed
    else:
        my_score = my_tower_sum + 2400  # Both princess towers alive
    
    # Calculate opponent score
    opponent_tower_sum = opponent_left_princess + opponent_right_princess + opponent_king
    if opponent_left_princess == 0 or opponent_right_princess == 0:
        opponent_score = opponent_tower_sum  # Princess tower destroyed
    else:
        opponent_score = opponent_tower_sum + 2400  # Both princess towers alive
    
    # Return score difference (positive = winning, negative = losing)
    return my_score - opponent_score

def get_score_simple(screenshot=None):
    """
    Simple function to get just the score from a screenshot
    
    Args:
        screenshot: PIL Image or numpy array. If None, takes a new screenshot
    
    Returns:
        int: Score difference (positive = winning, negative = losing)
    """
    state = get_state(screenshot)
    return get_score(state)

def get_state_with_score(screenshot=None):
    """
    Get game state including score
    
    Args:
        screenshot: PIL Image or numpy array. If None, takes a new screenshot
    
    Returns:
        tuple: (state_dict, score)
    """
    state = get_state(screenshot)
    score = get_score(state)
    return state, score

def get_state_with_summary(screenshot=None, print_summary=True):
    """
    Get game state and optionally print a formatted summary
    
    Args:
        screenshot: PIL Image or numpy array. If None, takes a new screenshot
        print_summary: Whether to print the formatted summary
    
    Returns:
        dict: Complete game state
    """
    state = get_state(screenshot)
    
    if print_summary:
        print_game_state(state)
    
    return state

# Quick access functions for specific components
def get_cards_only(screenshot=None):
    """Get just the cards from a screenshot"""
    return get_state(screenshot)['cards']

def get_health_only(screenshot=None):
    """Get just the health and elixir from a screenshot"""
    return get_state(screenshot)['health_and_elixir']

def get_troops_only(screenshot=None):
    """Get just the troops from a screenshot"""
    return get_state(screenshot)['troops']

def get_summary_only(screenshot=None):
    """Get just the summary statistics from a screenshot"""
    return get_state(screenshot)['summary']

def get_rl_state(screenshot=None, max_troops=20):
    """
    Get game state formatted for RL agent
    
    Returns:
        numpy array of shape (state_size,) where:
        - Positions 0-3: Cards (card IDs)
        - Position 4: Elixir (normalized 0-1)
        - Positions 5-10: Health values (normalized 0-1)
        - Positions 11-90: Troop data (max_troops * 4 features each)
        - Total size: 91 elements
    """
    import numpy as np
    
    state = get_state(screenshot)
    
    # Initialize fixed-size array
    rl_state = np.zeros(91)
    
    # 1. CARDS (positions 0-3) - Based on your card_templates
    card_mapping = {
        'archers': 1,
        'arrows': 2,
        'fireball': 3,
        'giant': 4,
        'goblin_cage': 5,
        'goblins': 6,
        'knight': 7,
        'mini_pekka': 8,
        'minions': 9,
        'musketeer': 10,
        'spear_goblins': 11,
        'unknown': 0  # Default for unrecognized cards
    }
    
    for i, card in enumerate(state['cards'][:4]):  # Max 4 cards
        rl_state[i] = card_mapping.get(card.lower(), 0)
    
    # 2. ELIXIR (position 4) - Normalized 0-1
    if state['health_and_elixir']:
        rl_state[4] = min(state['health_and_elixir'][0] / 10.0, 1.0)  # Elixir max is 10
    
    # 3. HEALTH VALUES (positions 5-10) - Normalized 0-1
    if len(state['health_and_elixir']) >= 7:
        health_values = state['health_and_elixir'][1:7]  # 6 tower health values
        max_health = 5000  # Approximate max tower health
        for i, health in enumerate(health_values):
            rl_state[5 + i] = min(health / max_health, 1.0)
    
    # 4. TROOPS - Your 15 allowed troop types only
    troop_mapping = {
        # Ally troops (positive IDs)
        'ally goblin': 1,
        'ally spear goblin': 2,
        'ally minion': 3,
        'ally giant': 4,
        'ally goblin cage': 5,
        'ally goblin brawler': 6,
        'ally mini pekka': 7,
        'ally archer': 8,
        'ally knight': 9,
        'ally goblin hut': 10,
        'ally musketeer': 11,
        'ally skeleton': 12,
        'ally bomber': 13,
        'ally valkeyrie': 14,
        'ally tombstone': 15,
        
        # Enemy troops (negative IDs)
        'enemy goblin': -1,
        'enemy spear goblin': -2,
        'enemy minion': -3,
        'enemy giant': -4,
        'enemy goblin cage': -5,
        'enemy goblin brawler': -6,
        'enemy mini pekka': -7,
        'enemy archer': -8,
        'enemy knight': -9,
        'enemy goblin hut': -10,
        'enemy musketeer': -11,
        'enemy skeleton': -12,
        'enemy bomber': -13,
        'enemy valkeyrie': -14,
        'enemy tombstone': -15,
    }
    
    for i, troop in enumerate(state['troops'][:max_troops]):
        base_idx = 11 + (i * 4)
        if len(troop) >= 4:
            x, y, troop_type, team = troop[:4]
            
            # Features: [x, y, troop_type_id, team_multiplier]
            rl_state[base_idx] = x      # X position (already normalized)
            rl_state[base_idx + 1] = y  # Y position (already normalized)
            rl_state[base_idx + 2] = troop_mapping.get(troop_type.lower(), 0)
            rl_state[base_idx + 3] = 1.0 if team == 'ally' else -1.0
    
    return rl_state

# Example usage and testing
if __name__ == "__main__":
    print("🚀 Clash Royale Game State Master")
    print("Taking screenshot and analyzing complete game state...")
    
    try:
        # Get complete game state with summary
        state = get_state_with_summary(print_summary=True)
        
        # Calculate and display score
        score = get_score(state)
        print(f"\n🏆 GAME SCORE:")
        print("="*50)
        print(f"Score Difference: {score}")
        if score > 0:
            print("🟢 You are WINNING!")
        elif score < 0:
            print("🔴 You are LOSING!")
        else:
            print("🟡 Game is TIED!")
        
        # Show tower breakdown for clarity
        if len(state['health_and_elixir']) >= 7:
            health_data = state['health_and_elixir']
            my_towers = health_data[1:4]
            opponent_towers = health_data[4:7]
            
            print(f"\n📊 Tower Health Breakdown:")
            print(f"  Your towers: {my_towers} (sum: {sum(my_towers)})")
            print(f"  Enemy towers: {opponent_towers} (sum: {sum(opponent_towers)})")
            
            # Show bonus status
            my_bonus = "No" if (my_towers[0] == 0 or my_towers[1] == 0) else "Yes"
            enemy_bonus = "No" if (opponent_towers[0] == 0 or opponent_towers[1] == 0) else "Yes"
            print(f"  Your 2400 bonus: {my_bonus}")
            print(f"  Enemy 2400 bonus: {enemy_bonus}")
        
        # Get RL-formatted state
        print(f"\n🤖 RL STATE ANALYSIS:")
        print("="*50)
        rl_state = get_rl_state()
        
        print(f"RL State Array Shape: {rl_state.shape}")
        print(f"RL State Array Size: {len(rl_state)} elements")
        
        # Analyze RL state components
        print(f"\n📊 RL State Breakdown:")
        
        # Cards (positions 0-3)
        card_ids = rl_state[0:4]
        non_zero_cards = card_ids[card_ids != 0]
        print(f"  🃏 Cards (0-3): {card_ids} -> {len(non_zero_cards)} cards detected")
        
        # Elixir (position 4)
        elixir_normalized = rl_state[4]
        elixir_actual = int(elixir_normalized * 10)
        print(f"  ⚡ Elixir (4): {elixir_normalized:.3f} -> ~{elixir_actual} elixir")
        
        # Health (positions 5-10)
        health_values = rl_state[5:11]
        print(f"  💚 Health (5-10): {[f'{h:.3f}' for h in health_values]}")
        
        # Troops (positions 11-90, groups of 4)
        troop_data = rl_state[11:91].reshape(-1, 4)  # Reshape to (20, 4)
        active_troops = troop_data[troop_data[:, 2] != 0]  # Non-zero troop type
        
        print(f"  ⚔️  Troops (11-90): {len(active_troops)} active troops detected")
        
        if len(active_troops) > 0:
            print(f"    Troop details (x, y, type_id, team):")
            for i, troop in enumerate(active_troops[:5]):  # Show first 5
                x, y, type_id, team = troop
                team_str = "Ally" if team > 0 else "Enemy"
                print(f"      {i+1}. {team_str} troop ID {int(type_id)} at ({x:.3f}, {y:.3f})")
            if len(active_troops) > 5:
                print(f"      ... and {len(active_troops) - 5} more troops")
        
        # Summary statistics
        print(f"\n📈 RL State Statistics:")
        print(f"  Non-zero elements: {np.count_nonzero(rl_state)}/{len(rl_state)}")
        print(f"  Min value: {rl_state.min():.3f}")
        print(f"  Max value: {rl_state.max():.3f}")
        print(f"  Mean value: {rl_state.mean():.3f}")
        print(f"  🏆 Current Score: {score}")
        
        # Save RL state for inspection
        np.save('current_rl_state.npy', rl_state)
        print(f"\n💾 RL state saved as 'current_rl_state.npy'")
        
        print(f"\n✅ Game state analysis complete!")
        print(f"🎯 Ready for RL training with {len(rl_state)}-element state vector and score!")
        
    except Exception as e:
        print(f"❌ Error getting game state: {e}")
        print("Make sure all master files are in the same directory:")
        print("- card_master.py")
        print("- health_master.py") 
        print("- troops_master.py")
        import traceback
        traceback.print_exc()

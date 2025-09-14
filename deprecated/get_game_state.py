"""
Complete game state detection for Clash Royale RL bot
Combines troop detection, health detection, and card classification
"""

import numpy as np
import json
from datetime import datetime

# Import all your detection systems
from get_troops_live import LiveTroopDetector
from health_detector import HealthDetector
from health_classifier import HealthClassifier
from card_detector import CardDetector
from card_classifier import CardClassifier

class GameStateDetector:
    def __init__(self):
        """Initialize all detection systems"""
        print("🎮 Initializing Clash Royale Game State Detector...")
        
        # Initialize all detectors
        self.troop_detector = LiveTroopDetector()
        self.health_detector = HealthDetector()
        self.health_classifier = HealthClassifier()
        self.card_detector = CardDetector()
        self.card_classifier = CardClassifier()
        
        print("✅ All detection systems initialized!")
    
    def get_complete_game_state(self, confidence=0.4):
        """
        Get complete game state as a structured array for RL bot
        
        Returns:
            Dictionary with all game state information
        """
        print("\n🔍 Capturing complete game state...")
        
        # 1. Get troop positions
        print("🏃 Detecting troops...")
        troops_array = self.troop_detector.get_simple_troops_array(confidence=confidence)
        
        # 2. Get tower healths
        print("🏰 Detecting tower healths...")
        health_areas = self.health_detector.detect_health_areas()
        tower_names = self.health_detector.tower_names
        tower_healths = self.health_classifier.classify_all_elements(health_areas, tower_names)
        
        # 3. Get cards in hand
        print("🃏 Detecting cards...")
        cards = self.card_detector.detect_cards()
        card_results = self.card_classifier.classify_cards(cards)
        
        # Structure the complete game state
        game_state = {
            'timestamp': datetime.now().isoformat(),
            'troops': {
                'count': len(troops_array),
                'positions': troops_array,  # [norm_x, norm_y, type_id, team_id, confidence]
                'ally_count': sum(1 for t in troops_array if t[3] == 0),
                'enemy_count': sum(1 for t in troops_array if t[3] == 1)
            },
            'towers': {
                'player_left_princess': tower_healths[0] if len(tower_healths) > 0 else 0,
                'player_right_princess': tower_healths[1] if len(tower_healths) > 1 else 0,
                'player_king': tower_healths[2] if len(tower_healths) > 2 else 0,
                'enemy_left_princess': tower_healths[3] if len(tower_healths) > 3 else 0,
                'enemy_right_princess': tower_healths[4] if len(tower_healths) > 4 else 0,
                'enemy_king': tower_healths[5] if len(tower_healths) > 5 else 0
            },
            'hand': {
                'card_1': card_results[0]['predicted_card'] if len(card_results) > 0 else 'unknown',
                'card_2': card_results[1]['predicted_card'] if len(card_results) > 1 else 'unknown',
                'card_3': card_results[2]['predicted_card'] if len(card_results) > 2 else 'unknown',
                'card_4': card_results[3]['predicted_card'] if len(card_results) > 3 else 'unknown'
            }
        }
        
        return game_state
    
    def get_rl_state_vector(self, max_troops=20):
        """
        Get state as numpy arrays suitable for RL model
        
        Returns:
            Dictionary with numpy arrays for RL input
        """
        game_state = self.get_complete_game_state()
        
        # 1. Troop state vector (max_troops x 5)
        troops_vector = np.zeros((max_troops, 5))
        troops_data = game_state['troops']['positions']
        
        num_troops = min(len(troops_data), max_troops)
        for i in range(num_troops):
            troops_vector[i] = troops_data[i]
        
        # 2. Tower health vector (6 towers)
        towers = game_state['towers']
        tower_vector = np.array([
            towers['player_left_princess'],
            towers['player_right_princess'], 
            towers['player_king'],
            towers['enemy_left_princess'],
            towers['enemy_right_princess'],
            towers['enemy_king']
        ])
        
        # 3. Hand state (4 cards) - convert to indices if needed
        hand = game_state['hand']
        hand_vector = [
            hand['card_1'],
            hand['card_2'], 
            hand['card_3'],
            hand['card_4']
        ]
        
        rl_state = {
            'troops': troops_vector,           # Shape: (20, 5)
            'towers': tower_vector,           # Shape: (6,)
            'hand': hand_vector,              # Shape: (4,) - card names
            'metadata': {
                'total_troops': game_state['troops']['count'],
                'ally_troops': game_state['troops']['ally_count'],
                'enemy_troops': game_state['troops']['enemy_count'],
                'timestamp': game_state['timestamp']
            }
        }
        
        return rl_state
    
    def save_game_state(self, filename="current_game_state.json"):
        """Save complete game state to JSON file"""
        game_state = self.get_complete_game_state()
        
        with open(filename, 'w') as f:
            json.dump(game_state, f, indent=2)
        
        print(f"💾 Game state saved to: {filename}")
        return game_state
    
    def print_game_summary(self, game_state):
        """Print a nice summary of the game state"""
        print(f"\n🎯 COMPLETE GAME STATE SUMMARY")
        print("=" * 60)
        
        # Troops
        troops = game_state['troops']
        print(f"🏃 Troops: {troops['count']} total ({troops['ally_count']} ally, {troops['enemy_count']} enemy)")
        
        # Towers
        towers = game_state['towers']
        print(f"🏰 Player Towers: L:{towers['player_left_princess']} | K:{towers['player_king']} | R:{towers['player_right_princess']}")
        print(f"🏰 Enemy Towers:  L:{towers['enemy_left_princess']} | K:{towers['enemy_king']} | R:{towers['enemy_right_princess']}")
        
        # Hand
        hand = game_state['hand']
        print(f"🃏 Hand: {hand['card_1']} | {hand['card_2']} | {hand['card_3']} | {hand['card_4']}")
        
        print("=" * 60)

def main():
    """
    Main function - gets complete game state and returns arrays for RL bot
    """
    try:
        # Initialize game state detector
        detector = GameStateDetector()
        
        print("\n🎮 CLASH ROYALE COMPLETE GAME STATE")
        print("=" * 60)
        
        # Get complete game state
        game_state = detector.get_complete_game_state()
        
        # Print summary
        detector.print_game_summary(game_state)
        
        # Get RL-ready state vectors
        rl_state = detector.get_rl_state_vector()
        
        print(f"\n🤖 RL STATE VECTORS:")
        print(f"   Troops array shape: {rl_state['troops'].shape}")
        print(f"   Tower healths shape: {rl_state['towers'].shape}")
        print(f"   Hand cards: {rl_state['hand']}")
        
        # Save everything
        detector.save_game_state("complete_game_state.json")
        
        # Create visualization
        detector.troop_detector.visualize_and_save(confidence=0.4, save_path="complete_battlefield.png")
        
        print(f"\n✅ Complete game state captured!")
        print(f"📁 Files saved: complete_game_state.json, complete_battlefield.png")
        
        # Return the main array for RL bot
        return rl_state
        
    except Exception as e:
        print(f"❌ Error getting game state: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    # Get complete game state
    state = main()
    
    if state:
        print(f"\n🎯 FINAL ARRAYS FOR RL BOT:")
        print(f"   state['troops']: {state['troops'].shape} - Troop positions and types")
        print(f"   state['towers']: {state['towers'].shape} - Tower health values") 
        print(f"   state['hand']: {len(state['hand'])} cards - Cards in hand")
        print(f"\n🚀 Ready for reinforcement learning!")

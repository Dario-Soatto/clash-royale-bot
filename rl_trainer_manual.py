
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import time
import json
import os
from datetime import datetime

from game_state_master import get_rl_state, get_score_simple
from action_master import ActionMaster, get_discrete_action_space

class DQN(nn.Module):
    """Simple Deep Q-Network"""
    
    def __init__(self, state_size=91, action_size=257, hidden_size=256):
        super(DQN, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size)
        )
    
    def forward(self, x):
        return self.network(x)

class DQNAgent:
    """DQN Agent for Clash Royale with save/load functionality"""
    
    def __init__(self, state_size=91, action_size=257, lr=0.001, gamma=0.95, 
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995):
        
        self.state_size = state_size
        self.action_size = action_size
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        
        # Neural networks
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_network = DQN(state_size, action_size).to(self.device)
        self.target_network = DQN(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        
        # Experience replay
        self.memory = deque(maxlen=10000)
        self.batch_size = 32
        
        # Training statistics
        self.total_episodes = 0
        self.total_steps = 0
        
        # Update target network
        self.update_target_network()
        
        print(f"🤖 DQN Agent initialized:")
        print(f"   State size: {state_size}")
        print(f"   Action size: {action_size}")
        print(f"   Device: {self.device}")
    
    def save_agent(self, filepath="clash_royale_agent.pth"):
        """Save the complete agent state"""
        checkpoint = {
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'total_episodes': self.total_episodes,
            'total_steps': self.total_steps,
            'memory': list(self.memory),  # Convert deque to list for saving
            'hyperparameters': {
                'state_size': self.state_size,
                'action_size': self.action_size,
                'lr': self.lr,
                'gamma': self.gamma,
                'epsilon_min': self.epsilon_min,
                'epsilon_decay': self.epsilon_decay
            }
        }
        torch.save(checkpoint, filepath)
        print(f"💾 Agent saved to {filepath}")
    
    def load_agent(self, filepath="clash_royale_agent.pth"):
        """Load the complete agent state"""
        if not os.path.exists(filepath):
            print(f"❌ No saved agent found at {filepath}")
            return False
        
        try:
            checkpoint = torch.load(filepath, map_location=self.device)
            
            # Load networks
            self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
            self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            # Load training state
            self.epsilon = checkpoint['epsilon']
            self.total_episodes = checkpoint['total_episodes']
            self.total_steps = checkpoint['total_steps']
            
            # Load memory
            self.memory = deque(checkpoint['memory'], maxlen=10000)
            
            print(f"✅ Agent loaded from {filepath}")
            print(f"   Episodes completed: {self.total_episodes}")
            print(f"   Total steps: {self.total_steps}")
            print(f"   Current epsilon: {self.epsilon:.3f}")
            print(f"   Memory size: {len(self.memory)}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading agent: {e}")
            return False
    
    def update_target_network(self):
        """Copy weights from main network to target network"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in replay memory"""
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state):
        """Choose action using epsilon-greedy policy"""
        if np.random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        q_values = self.q_network(state_tensor)
        return q_values.argmax().item()
    
    def replay(self):
        """Train the model on a batch of experiences"""
        if len(self.memory) < self.batch_size:
            return None
        
        batch = random.sample(self.memory, self.batch_size)
        states = torch.FloatTensor([e[0] for e in batch]).to(self.device)
        actions = torch.LongTensor([e[1] for e in batch]).to(self.device)
        rewards = torch.FloatTensor([e[2] for e in batch]).to(self.device)
        next_states = torch.FloatTensor([e[3] for e in batch]).to(self.device)
        dones = torch.BoolTensor([e[4] for e in batch]).to(self.device)
        
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        next_q_values = self.target_network(next_states).max(1)[0].detach()
        target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return loss.item()

class ClashRoyaleTrainer:
    """Manual training controller for Clash Royale"""
    
    def __init__(self, grid_size=4, step_delay=2.0):
        self.action_master = ActionMaster()
        self.grid_size = grid_size
        self.step_delay = step_delay  # Seconds between actions
        
        # Get action space info
        action_space_info = get_discrete_action_space(grid_size)
        self.action_size = action_space_info['n']
        
        # Initialize agent
        self.agent = DQNAgent(state_size=91, action_size=self.action_size)
        
        # Try to load existing agent
        self.agent.load_agent()
        
        # Game tracking
        self.current_episode_rewards = []
        self.episode_history = []
        
        print(f"🎮 Trainer initialized:")
        print(f"   Action space size: {self.action_size}")
        print(f"   Step delay: {step_delay}s")
    
    def play_single_game(self, max_steps=50):
        """Play a single game automatically"""
        print(f"\n🎯 Starting Game {self.agent.total_episodes + 1}")
        print("=" * 40)
        
        # Get initial state
        state = get_rl_state()
        initial_score = get_score_simple()
        print(f"📊 Initial Score: {initial_score}")
        
        previous_score = initial_score
        episode_rewards = []
        step_count = 0
        
        print(f"🤖 Agent will play automatically. Press Ctrl+C to stop early.")
        
        try:
            while step_count < max_steps:
                step_count += 1
                self.agent.total_steps += 1
                
                # Agent chooses action
                action = self.agent.act(state)
                print(f"\n🎯 Step {step_count}: Agent chose action {action} (ε={self.agent.epsilon:.3f})")
                
                # Execute action
                success = self.execute_discrete_action(action)
                print(f"   Action success: {success}")
                
                # Wait for game to update
                print(f"   Waiting {self.step_delay}s for game update...")
                time.sleep(self.step_delay)
                
                # Get new state and score
                next_state = get_rl_state()
                current_score = get_score_simple()
                
                # Calculate reward
                reward = current_score - previous_score
                episode_rewards.append(reward)
                print(f"   Score: {previous_score} → {current_score} (Reward: {reward})")
                
                # Store experience
                done = False  # We'll manually end episodes
                self.agent.remember(state, action, reward, next_state, done)
                
                # Train agent
                if len(self.agent.memory) > self.agent.batch_size:
                    loss = self.agent.replay()
                    loss_str = f"{loss:.4f}" if loss is not None else "N/A"
                    print(f"   Training: Memory={len(self.agent.memory)}, Loss={loss_str}")
                
                # Update for next iteration
                state = next_state
                previous_score = current_score
                
        except KeyboardInterrupt:
            print(f"\n⏹️  Game stopped manually at step {step_count}")
        
        # Episode summary
        total_reward = sum(episode_rewards)
        final_score = previous_score
        
        print(f"\n📊 Game {self.agent.total_episodes + 1} Summary:")
        print(f"   Steps taken: {step_count}")
        print(f"   Total reward: {total_reward}")
        print(f"   Final score: {final_score}")
        print(f"   Score change: {final_score - initial_score}")
        
        # Update episode tracking
        self.agent.total_episodes += 1
        self.episode_history.append({
            'episode': self.agent.total_episodes,
            'steps': step_count,
            'total_reward': total_reward,
            'initial_score': initial_score,
            'final_score': final_score,
            'timestamp': datetime.now().isoformat()
        })
        
        # Update target network every 10 episodes
        if self.agent.total_episodes % 10 == 0:
            self.agent.update_target_network()
            print(f"🎯 Updated target network")
        
        # Auto-save every 5 episodes
        if self.agent.total_episodes % 5 == 0:
            self.save_progress()
        
        return total_reward, final_score
    
    def execute_discrete_action(self, action_id):
        """Execute discrete action"""
        if action_id == 0:
            print(f"      → Do nothing")
            return self.action_master.do_nothing()
        else:
            action_id -= 1
            card_index = action_id // (self.grid_size * self.grid_size)
            position_id = action_id % (self.grid_size * self.grid_size)
            grid_x = position_id % self.grid_size
            grid_y = position_id // self.grid_size
            norm_x = (grid_x + 0.5) / self.grid_size
            norm_y = (grid_y + 0.5) / self.grid_size
            
            print(f"      → Play card {card_index + 1} at ({grid_x},{grid_y}) = ({norm_x:.2f},{norm_y:.2f})")
            return self.action_master.play_card(card_index, norm_x, norm_y, normalized=True)
    
    def save_progress(self):
        """Save agent and training history"""
        # Save agent
        self.agent.save_agent()
        
        # Save episode history
        with open('training_history.json', 'w') as f:
            json.dump(self.episode_history, f, indent=2)
        
        print(f"💾 Progress saved (Episode {self.agent.total_episodes})")
    
    def show_statistics(self):
        """Show training statistics"""
        if not self.episode_history:
            print("📊 No episodes completed yet")
            return
        
        recent_episodes = self.episode_history[-10:] if len(self.episode_history) >= 10 else self.episode_history
        
        avg_reward = np.mean([ep['total_reward'] for ep in recent_episodes])
        avg_score = np.mean([ep['final_score'] for ep in recent_episodes])
        
        print(f"\n📈 Training Statistics:")
        print(f"   Total episodes: {self.agent.total_episodes}")
        print(f"   Total steps: {self.agent.total_steps}")
        print(f"   Current epsilon: {self.agent.epsilon:.3f}")
        print(f"   Memory size: {len(self.agent.memory)}")
        print(f"   Avg reward (last 10): {avg_reward:.2f}")
        print(f"   Avg final score (last 10): {avg_score:.2f}")

def main():
    """Interactive training interface"""
    print("🎮 Clash Royale Manual Training System")
    print("=" * 50)
    
    trainer = ClashRoyaleTrainer(grid_size=4, step_delay=1.5)
    
    while True:
        print(f"\n🎮 Training Menu:")
        print(f"1. Play one game (auto)")
        print(f"2. Show statistics") 
        print(f"3. Save progress")
        print(f"4. Change step delay")
        print(f"5. Exit")
        
        choice = input(f"\nEnter choice (1-5): ").strip()
        
        if choice == '1':
            max_steps = input(f"Max steps per game (default 30): ").strip()
            max_steps = int(max_steps) if max_steps else 30
            
            print(f"\n🚀 Starting automatic game play...")
            print(f"Make sure Clash Royale is ready and visible!")
            input(f"Press Enter when ready...")
            
            reward, score = trainer.play_single_game(max_steps)
            
            print(f"\n🎯 Game completed!")
            input(f"Press Enter to continue...")
            
        elif choice == '2':
            trainer.show_statistics()
            input(f"Press Enter to continue...")
            
        elif choice == '3':
            trainer.save_progress()
            input(f"Press Enter to continue...")
            
        elif choice == '4':
            new_delay = input(f"Current delay: {trainer.step_delay}s. New delay: ").strip()
            try:
                trainer.step_delay = float(new_delay)
                print(f"✅ Step delay updated to {trainer.step_delay}s")
            except ValueError:
                print(f"❌ Invalid delay value")
            input(f"Press Enter to continue...")
            
        elif choice == '5':
            print(f"💾 Saving progress before exit...")
            trainer.save_progress()
            print(f"👋 Training session ended!")
            break
            
        else:
            print(f"❌ Invalid choice")

if __name__ == "__main__":
    main()


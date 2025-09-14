import os
import sys

# Set environment variables before any other imports
os.environ['MallocStackLogging'] = '0'
os.environ['PYTORCH_DISABLE_MALLOC_STACK_LOGGING'] = '1'

# For any child processes that might be spawned
import multiprocessing
if hasattr(multiprocessing, 'set_start_method'):
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # Already set

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import time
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
    """DQN Agent for Clash Royale"""
    
    def __init__(self, state_size=91, action_size=257, lr=0.001, gamma=0.95, 
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995):
        
        self.state_size = state_size
        self.action_size = action_size
        self.lr = lr
        self.gamma = gamma  # Discount factor
        self.epsilon = epsilon  # Exploration rate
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
        
        # Update target network
        self.update_target_network()
        
        print(f"🤖 DQN Agent initialized:")
        print(f"   State size: {state_size}")
        print(f"   Action size: {action_size}")
        print(f"   Device: {self.device}")
    
    def update_target_network(self):
        """Copy weights from main network to target network"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in replay memory"""
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state):
        """Choose action using epsilon-greedy policy"""
        if np.random.random() <= self.epsilon:
            # Random action (exploration)
            return random.randrange(self.action_size)
        
        # Convert state to tensor
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        # Get Q-values
        q_values = self.q_network(state_tensor)
        
        # Return action with highest Q-value
        return q_values.argmax().item()
    
    def replay(self):
        """Train the model on a batch of experiences"""
        if len(self.memory) < self.batch_size:
            return
        
        # Sample random batch
        batch = random.sample(self.memory, self.batch_size)
        states = torch.FloatTensor([e[0] for e in batch]).to(self.device)
        actions = torch.LongTensor([e[1] for e in batch]).to(self.device)
        rewards = torch.FloatTensor([e[2] for e in batch]).to(self.device)
        next_states = torch.FloatTensor([e[3] for e in batch]).to(self.device)
        dones = torch.BoolTensor([e[4] for e in batch]).to(self.device)
        
        # Current Q-values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Next Q-values from target network
        next_q_values = self.target_network(next_states).max(1)[0].detach()
        target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # Compute loss
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return loss.item()

class ClashRoyaleEnv:
    """Simple Clash Royale Environment"""
    
    def __init__(self, grid_size=4):
        self.action_master = ActionMaster()
        self.grid_size = grid_size
        self.action_space_info = get_discrete_action_space(grid_size)
        self.action_size = self.action_space_info['n']
        
        # Game state tracking
        self.previous_score = 0
        self.step_count = 0
        self.max_steps = 100  # Limit episode length
        
        print(f"🎮 Environment initialized:")
        print(f"   Action space size: {self.action_size}")
        print(f"   Grid size: {grid_size}×{grid_size}")
    
    def get_state_and_score(self):
        """Get game state and score, with printing"""
        state = get_rl_state()
        score = get_score_simple()
        print(f"📊 Current Score: {score}")
        return state, score
    
    def reset(self):
        """Reset environment (start new game/episode)"""
        print("🔄 Environment reset - starting new episode")
        
        # Get initial state and score
        state, score = self.get_state_and_score()
        self.previous_score = score
        self.step_count = 0
        
        return state
    
    def step(self, action):
        """Execute action and return (next_state, reward, done, info)"""
        self.step_count += 1
        
        # Execute action
        success = self.execute_discrete_action(action)
        print(f"🎯 Step {self.step_count}: Executed action {action} - Success: {success}")
        
        # Wait a bit for game to update
        time.sleep(1.0)  # Adjust based on game speed
        
        # Get new state and score
        next_state, current_score = self.get_state_and_score()
        
        # Calculate reward (change in score)
        reward = current_score - self.previous_score
        print(f"💰 Reward: {reward} (Score changed from {self.previous_score} to {current_score})")
        self.previous_score = current_score
        
        # Check if episode is done
        done = False
        if self.step_count >= self.max_steps:
            done = True
            print(f"📊 Episode ended - max steps reached")
        elif abs(current_score) > 10000:  # Game likely ended (big score difference)
            done = True
            win_status = "WON" if current_score > 0 else "LOST"
            print(f"🏆 Episode ended - Game {win_status}! Final score: {current_score}")
        
        # Info for debugging
        info = {
            'score': current_score,
            'reward': reward,
            'action_success': success,
            'step': self.step_count
        }
        
        return next_state, reward, done, info
    
    def execute_discrete_action(self, action_id):
        """Execute discrete action"""
        if action_id == 0:
            # Do nothing
            print(f"   Action: Do nothing")
            return self.action_master.do_nothing()
        else:
            # Calculate card and position from action_id
            action_id -= 1  # Remove do_nothing action
            
            card_index = action_id // (self.grid_size * self.grid_size)
            position_id = action_id % (self.grid_size * self.grid_size)
            
            grid_x = position_id % self.grid_size
            grid_y = position_id // self.grid_size
            
            # Convert grid position to normalized coordinates
            norm_x = (grid_x + 0.5) / self.grid_size
            norm_y = (grid_y + 0.5) / self.grid_size
            
            print(f"   Action: Play card {card_index + 1} at grid ({grid_x}, {grid_y}) = normalized ({norm_x:.2f}, {norm_y:.2f})")
            
            return self.action_master.play_card(card_index, norm_x, norm_y, normalized=True)

def train_agent(episodes=100, save_interval=10):
    """Train the DQN agent"""
    
    print("🚀 Starting Clash Royale RL Training")
    print("=" * 50)
    
    # Initialize environment and agent
    env = ClashRoyaleEnv(grid_size=4)
    agent = DQNAgent(state_size=91, action_size=env.action_size)
    
    # Training loop
    scores = deque(maxlen=100)
    
    for episode in range(episodes):
        print(f"\n📈 Episode {episode + 1}/{episodes}")
        print("=" * 30)
        
        # Reset environment
        state = env.reset()
        total_reward = 0
        
        while True:
            # Agent chooses action
            action = agent.act(state)
            print(f"🤖 Agent chose action: {action} (epsilon: {agent.epsilon:.3f})")
            
            # Execute action
            next_state, reward, done, info = env.step(action)
            
            # Store experience
            agent.remember(state, action, reward, next_state, done)
            
            # Train agent
            loss = None
            if len(agent.memory) > agent.batch_size:
                loss = agent.replay()
            
            # Print step summary - FIXED VERSION
            loss_str = f"{loss:.4f}" if loss is not None else "N/A"
            print(f"   💡 Training: Memory size: {len(agent.memory)}, Loss: {loss_str}")
            
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        scores.append(total_reward)
        
        # Update target network periodically
        if episode % 10 == 0:
            agent.update_target_network()
            print(f"🎯 Updated target network")
        
        # Save model periodically
        if episode % save_interval == 0:
            torch.save(agent.q_network.state_dict(), f'clash_royale_dqn_episode_{episode}.pth')
            print(f"💾 Saved model: episode_{episode}.pth")
        
        # Print episode summary
        avg_score = np.mean(scores) if scores else 0
        print(f"\n📊 Episode {episode + 1} Summary:")
        print(f"   Total Reward: {total_reward:.2f}")
        print(f"   Final Score: {info['score']}")
        print(f"   Steps Taken: {info['step']}")
        print(f"   Average Reward (last 100): {avg_score:.2f}")
        print(f"   Exploration Rate: {agent.epsilon:.3f}")
        print("=" * 30)
    
    # Save final model
    torch.save(agent.q_network.state_dict(), 'clash_royale_dqn_final.pth')
    print(f"\n✅ Training completed! Final model saved.")

if __name__ == "__main__":
    print("🎮 Clash Royale DQN Trainer")
    print("=" * 40)
    
    # Start training
    train_agent(episodes=50, save_interval=5)

"""
Value Decomposition Networks (VDN) for Multi-Agent Reinforcement Learning
Applied to Mobile Edge Computing Resource Allocation

VDN enables centralized training with decentralized execution by decomposing
the joint action-value function into individual agent value functions.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import deque
import random

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)


class AgentNetwork(nn.Module):
    """Individual agent's Q-network"""
    
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(AgentNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, state):
        return self.network(state)


class VDNMixer(nn.Module):
    """VDN Mixer: Simply sums individual Q-values"""
    
    def forward(self, agent_qs):
        """
        Args:
            agent_qs: Tensor of shape (batch_size, num_agents)
        Returns:
            Q_tot: Tensor of shape (batch_size,)
        """
        return torch.sum(agent_qs, dim=1)


class ReplayBuffer:
    """Experience replay buffer for training"""
    
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards), 
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        return len(self.buffer)


class SimpleMECEnvironment:
    """
    Simplified MEC Environment for VDN
    - Multiple edge nodes need to cooperate to serve users
    - Each node decides how much resource to allocate to each user
    """
    
    def __init__(self, num_agents=3, num_users=4):
        self.num_agents = num_agents  # Number of edge nodes
        self.num_users = num_users    # Number of users
        self.max_capacity = 10.0      # Maximum capacity per node
        
        # State: [own_load, user_demands, neighbor_loads]
        self.state_dim = 1 + num_users + (num_agents - 1)
        self.action_dim = 3  # Low, Medium, High allocation
        
        self.reset()
    
    def reset(self):
        """Reset environment to initial state"""
        self.node_loads = np.zeros(self.num_agents)
        self.user_demands = np.random.uniform(1, 3, self.num_users)
        self.time_step = 0
        return self._get_obs()
    
    def _get_obs(self):
        """Get observations for all agents"""
        obs = []
        for i in range(self.num_agents):
            # Each agent observes: own load, user demands, other agents' loads
            neighbor_loads = np.concatenate([
                self.node_loads[:i], 
                self.node_loads[i+1:]
            ])
            agent_obs = np.concatenate([
                [self.node_loads[i]],
                self.user_demands,
                neighbor_loads
            ])
            obs.append(agent_obs)
        return np.array(obs)
    
    def step(self, actions):
        """
        Execute actions for all agents
        Args:
            actions: List of actions for each agent (0=Low, 1=Medium, 2=High)
        """
        self.time_step += 1
        
        # Convert actions to resource allocations
        allocations = []
        for action in actions:
            if action == 0:
                allocations.append(1.0)  # Low
            elif action == 1:
                allocations.append(2.0)  # Medium
            else:
                allocations.append(3.0)  # High
        
        # Update node loads
        total_allocation = sum(allocations)
        total_demand = sum(self.user_demands)
        
        # Calculate reward based on coverage and efficiency
        coverage = min(1.0, total_allocation / total_demand)
        
        # Penalty for overloading any single node
        new_loads = self.node_loads + np.array(allocations)
        overload_penalty = sum(max(0, load - self.max_capacity) for load in new_loads)
        
        # Penalty for load imbalance
        load_variance = np.var(new_loads)
        
        # Shared reward for cooperation
        reward = (coverage * 10.0 - overload_penalty * 2.0 - load_variance * 0.5)
        
        # Update loads (with decay)
        self.node_loads = np.maximum(0, new_loads - 0.5)
        
        # Generate new user demands
        self.user_demands = np.random.uniform(1, 3, self.num_users)
        
        done = self.time_step >= 50  # Episode length
        
        return self._get_obs(), reward, done
    
    def get_state_dim(self):
        return self.state_dim
    
    def get_action_dim(self):
        return self.action_dim


class VDNAgent:
    """VDN Agent with centralized training and decentralized execution"""
    
    def __init__(self, num_agents, state_dim, action_dim, lr=0.001, gamma=0.99, epsilon=1.0):
        self.num_agents = num_agents
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        
        # Create agent networks
        self.agent_networks = [AgentNetwork(state_dim, action_dim) for _ in range(num_agents)]
        self.target_networks = [AgentNetwork(state_dim, action_dim) for _ in range(num_agents)]
        
        # Copy weights to target networks
        for i in range(num_agents):
            self.target_networks[i].load_state_dict(self.agent_networks[i].state_dict())
        
        # VDN mixer
        self.mixer = VDNMixer()
        self.target_mixer = VDNMixer()
        
        # Optimizers
        params = []
        for net in self.agent_networks:
            params += list(net.parameters())
        self.optimizer = optim.Adam(params, lr=lr)
        
        # Replay buffer
        self.memory = ReplayBuffer(capacity=10000)
        self.batch_size = 32
    
    def select_actions(self, states, training=True):
        """Select actions for all agents using epsilon-greedy"""
        actions = []
        
        for i in range(self.num_agents):
            if training and random.random() < self.epsilon:
                actions.append(random.randint(0, self.action_dim - 1))
            else:
                state_tensor = torch.FloatTensor(states[i]).unsqueeze(0)
                with torch.no_grad():
                    q_values = self.agent_networks[i](state_tensor)
                actions.append(q_values.argmax().item())
        
        return actions
    
    def store_transition(self, state, action, reward, next_state, done):
        """Store transition in replay buffer"""
        self.memory.push(state, action, reward, next_state, done)
    
    def train(self):
        """Train the VDN network"""
        if len(self.memory) < self.batch_size:
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states)  # (batch, num_agents, state_dim)
        actions = torch.LongTensor(actions)  # (batch, num_agents)
        rewards = torch.FloatTensor(rewards)  # (batch,)
        next_states = torch.FloatTensor(next_states)  # (batch, num_agents, state_dim)
        dones = torch.FloatTensor(dones)  # (batch,)
        
        # Get current Q-values for chosen actions
        agent_q_values = []
        for i in range(self.num_agents):
            q_vals = self.agent_networks[i](states[:, i, :])
            chosen_q = q_vals.gather(1, actions[:, i].unsqueeze(1)).squeeze(1)
            agent_q_values.append(chosen_q)
        
        agent_q_values = torch.stack(agent_q_values, dim=1)  # (batch, num_agents)
        q_tot = self.mixer(agent_q_values)  # (batch,)
        
        # Get target Q-values
        with torch.no_grad():
            target_agent_q_values = []
            for i in range(self.num_agents):
                target_q_vals = self.target_networks[i](next_states[:, i, :])
                max_target_q = target_q_vals.max(1)[0]
                target_agent_q_values.append(max_target_q)
            
            target_agent_q_values = torch.stack(target_agent_q_values, dim=1)
            target_q_tot = self.target_mixer(target_agent_q_values)
            target_q = rewards + self.gamma * target_q_tot * (1 - dones)
        
        # Compute loss
        loss = nn.MSELoss()(q_tot, target_q)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for net in self.agent_networks for p in net.parameters()], 
            max_norm=10.0
        )
        self.optimizer.step()
        
        return loss.item()
    
    def update_target_networks(self):
        """Update target networks"""
        for i in range(self.num_agents):
            self.target_networks[i].load_state_dict(self.agent_networks[i].state_dict())
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_vdn(num_episodes=500, print_interval=50):
    """Train VDN agent on MEC environment"""
    
    # Create environment
    env = SimpleMECEnvironment(num_agents=3, num_users=4)
    
    # Create VDN agent
    agent = VDNAgent(
        num_agents=env.num_agents,
        state_dim=env.get_state_dim(),
        action_dim=env.get_action_dim()
    )
    
    # Training statistics
    episode_rewards = []
    episode_losses = []
    
    print("Starting VDN Training for Mobile Edge Computing...")
    print(f"Number of agents: {env.num_agents}")
    print(f"Number of users: {env.num_users}")
    print(f"State dimension: {env.get_state_dim()}")
    print(f"Action dimension: {env.get_action_dim()}\n")
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        episode_loss = []
        done = False
        
        while not done:
            # Select actions
            actions = agent.select_actions(state, training=True)
            
            # Take step
            next_state, reward, done = env.step(actions)
            
            # Store transition
            agent.store_transition(state, actions, reward, next_state, done)
            
            # Train
            loss = agent.train()
            if loss is not None:
                episode_loss.append(loss)
            
            state = next_state
            episode_reward += reward
        
        # Update target networks
        if episode % 10 == 0:
            agent.update_target_networks()
        
        # Decay epsilon
        agent.decay_epsilon()
        
        # Record statistics
        episode_rewards.append(episode_reward)
        avg_loss = np.mean(episode_loss) if episode_loss else 0
        episode_losses.append(avg_loss)
        
        # Print progress
        if (episode + 1) % print_interval == 0:
            avg_reward = np.mean(episode_rewards[-print_interval:])
            avg_loss = np.mean(episode_losses[-print_interval:])
            print(f"Episode {episode + 1}/{num_episodes} - "
                  f"Avg Reward: {avg_reward:.2f}, "
                  f"Avg Loss: {avg_loss:.4f}, "
                  f"Epsilon: {agent.epsilon:.3f}")
    
    print("\nTraining completed!")
    
    return agent, episode_rewards, episode_losses


def evaluate_agent(agent, num_episodes=10):
    """Evaluate trained agent"""
    env = SimpleMECEnvironment(num_agents=3, num_users=4)
    total_rewards = []
    
    print("\nEvaluating trained agent...")
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            actions = agent.select_actions(state, training=False)
            next_state, reward, done = env.step(actions)
            state = next_state
            episode_reward += reward
        
        total_rewards.append(episode_reward)
        print(f"Evaluation Episode {episode + 1}: Reward = {episode_reward:.2f}")
    
    avg_reward = np.mean(total_rewards)
    print(f"\nAverage Evaluation Reward: {avg_reward:.2f}")
    return avg_reward


def plot_training_results(rewards, losses):
    """Plot training curves"""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Smooth curves
    window = 20
    
    def moving_average(data, window):
        return np.convolve(data, np.ones(window)/window, mode='valid')
    
    # Plot rewards
    axes[0].plot(rewards, alpha=0.3, color='#2E86AB')
    axes[0].plot(moving_average(rewards, window), linewidth=2, 
                 color='#2E86AB', label='Moving Average')
    axes[0].set_xlabel('Episode', fontsize=12)
    axes[0].set_ylabel('Episode Reward', fontsize=12)
    axes[0].set_title('VDN Training: Episode Rewards', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot losses
    axes[1].plot(losses, alpha=0.3, color='#A23B72')
    axes[1].plot(moving_average(losses, window), linewidth=2, 
                 color='#A23B72', label='Moving Average')
    axes[1].set_xlabel('Episode', fontsize=12)
    axes[1].set_ylabel('Training Loss', fontsize=12)
    axes[1].set_title('VDN Training: Loss Over Time', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('vdn_training_results.png', dpi=300, bbox_inches='tight')
    print("\nVisualization saved as 'vdn_training_results.png'")
    plt.show()


if __name__ == "__main__":
    # Train VDN agent
    trained_agent, rewards, losses = train_vdn(num_episodes=500, print_interval=50)
    
    # Evaluate agent
    evaluate_agent(trained_agent, num_episodes=10)
    
    # Plot results
    plot_training_results(rewards, losses)
    
    # Save model
    print("\nSaving trained model...")
    torch.save({
        'agent_networks': [net.state_dict() for net in trained_agent.agent_networks],
        'config': {
            'num_agents': trained_agent.num_agents,
            'state_dim': trained_agent.state_dim,
            'action_dim': trained_agent.action_dim
        }
    }, 'vdn_model.pth')
    print("Model saved as 'vdn_model.pth'")

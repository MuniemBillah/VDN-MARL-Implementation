# Value Decomposition Networks (VDN) for Multi-Agent RL

A PyTorch implementation of Value Decomposition Networks (VDN) applied to cooperative resource allocation in Mobile Edge Computing environments.

## Overview

This project implements VDN, a foundational multi-agent reinforcement learning algorithm that enables **centralized training with decentralized execution**. Multiple edge computing nodes learn to cooperatively allocate resources to users while maintaining load balance and system efficiency.

## What is VDN?

Value Decomposition Networks decompose the joint action-value function Q_tot into individual agent value functions:

```
Q_tot(s, a) = Σ Q_i(s_i, a_i)
```

This architecture allows:
- **Centralized Training**: Agents learn with full state information during training
- **Decentralized Execution**: Each agent acts based only on local observations at test time
- **Credit Assignment**: Individual agents receive appropriate credit for joint outcomes

## Features

- **Deep Q-Networks**: Individual agent networks with PyTorch
- **Experience Replay**: Efficient batch training with replay buffer
- **Target Networks**: Stable training with separate target networks
- **Cooperative Learning**: Shared reward structure encouraging coordination
- **Complete Training Pipeline**: Training, evaluation, and visualization

## System Model

### Environment
- **3 Edge Nodes** (agents) with limited capacity
- **4 Users** with dynamic resource demands
- **Cooperative Objective**: Maximize service coverage while maintaining load balance

### State Space (per agent)
- Own current load
- All user demands
- Neighbor nodes' loads

### Action Space (per agent)
- Low allocation (1 unit)
- Medium allocation (2 units)  
- High allocation (3 units)

### Reward Function
```python
reward = coverage_reward - overload_penalty - load_imbalance_penalty
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/vdn-marl-mec.git
cd vdn-marl-mec

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training

```bash
python vdn_mec_agent.py
```

This will:
1. Train VDN agent for 500 episodes
2. Display progress every 50 episodes
3. Evaluate the trained agent
4. Generate training curves
5. Save the trained model as `vdn_model.pth`

### Loading Trained Model

```python
import torch
from vdn_mec_agent import VDNAgent

# Load model
checkpoint = torch.load('vdn_model.pth')
config = checkpoint['config']

agent = VDNAgent(
    num_agents=config['num_agents'],
    state_dim=config['state_dim'],
    action_dim=config['action_dim']
)

for i, state_dict in enumerate(checkpoint['agent_networks']):
    agent.agent_networks[i].load_state_dict(state_dict)
```

## Algorithm Details

### Network Architecture

Each agent's Q-network:
```
Input (state_dim) → FC(64) → ReLU → FC(64) → ReLU → FC(action_dim)
```

### Training Process

1. **Experience Collection**: Agents interact with environment using ε-greedy policy
2. **Batch Sampling**: Sample transitions from replay buffer
3. **Q-value Computation**: Calculate individual Q-values for chosen actions
4. **Value Mixing**: Sum individual Q-values using VDN mixer
5. **Target Calculation**: Compute target Q-values using target networks
6. **Loss Optimization**: Minimize MSE between current and target Q-values
7. **Target Update**: Periodically update target networks

### Hyperparameters

```python
learning_rate = 0.001
gamma = 0.99           # Discount factor
epsilon = 1.0 → 0.01   # Exploration rate (decaying)
batch_size = 32
buffer_size = 10000
target_update_freq = 10 episodes
```

## Expected Results

After training, you should observe:

- **Increasing Rewards**: Agents learn cooperative strategies
- **Decreasing Loss**: Network predictions improve
- **Coordinated Behavior**: Agents balance load distribution
- **Evaluation Performance**: ~200-300 average reward (vs ~100-150 initially)

Sample output:
```
Episode 500/500 - Avg Reward: 285.34, Avg Loss: 0.0145, Epsilon: 0.010

Evaluation Episode 10: Reward = 298.67
Average Evaluation Reward: 291.45
```

## Project Structure

```
.
├── vdn_mec_agent.py           # Main implementation
├── README.md                   # This file
├── requirements.txt            # Dependencies
├── vdn_training_results.png   # Generated plots
└── vdn_model.pth              # Saved model (after training)
```

## Key Concepts

### 1. Centralized Training, Decentralized Execution (CTDE)
Agents access global information during training but execute with local observations only.

### 2. Credit Assignment
VDN's additive value decomposition ensures individual agents receive appropriate credit.

### 3. Non-stationarity
Using replay buffer and target networks mitigates non-stationarity from multiple learning agents.

### 4. Exploration-Exploitation
ε-greedy with decay balances exploring new strategies vs exploiting learned behaviors.

## Comparison: VDN vs Independent Q-Learning

| Aspect | Independent Q-Learning | VDN |
|--------|----------------------|-----|
| Training | Fully decentralized | Centralized |
| Execution | Decentralized | Decentralized |
| Coordination | Implicit | Explicit |
| Credit Assignment | Difficult | Clear |
| Convergence | May not converge | Better convergence |
| Scalability | High | Moderate |

## Extensions & Future Work

### Algorithm Extensions
- Implement QMIX (non-linear value mixing)
- Add attention mechanisms for agent communication
- Implement prioritized experience replay

### Environment Extensions
- Add task deadlines and priorities
- Include network latency and bandwidth
- Model user mobility patterns
- Add heterogeneous node capabilities

### Training Improvements
- Implement curriculum learning
- Add multi-task learning objectives
- Use parameter sharing between agents

## References

1. Sunehag, P., et al. (2017). "Value-Decomposition Networks For Cooperative Multi-Agent Learning." arXiv:1706.05296

2. Rashid, T., et al. (2018). "QMIX: Monotonic Value Function Factorisation for Decentralised Multi-Agent Reinforcement Learning." ICML 2018.

3. Foerster, J., et al. (2018). "Counterfactual Multi-Agent Policy Gradients." AAAI 2018.

## Author

Created as part of research exploration in Distributed Multi-Agent Reinforcement Learning for Mobile Edge Computing.

## License

MIT License

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{vdn_mec_2024,
  title={VDN for Mobile Edge Computing Resource Allocation},
  author={Your Name},
  year={2024},
  publisher={GitHub},
  url={https://github.com/yourusername/vdn-marl-mec}
}
```

# Snake RL - Deep Q-Network Agent

A reinforcement learning implementation of the classic Snake game using Deep Q-Network (DQN) algorithm. The agent learns to play Snake through trial and error, improving its performance over episodes of training.

## Features

- **DQN Agent**: Implements Deep Q-Network with experience replay and target network
- **Custom Snake Environment**: Full Snake game implementation with Pygame rendering
- **Training System**: Complete training pipeline to teach the agent
- **Trained Model**: Pre-trained weights available for immediate play
- **Human Playable**: Manual control to compare human vs. AI performance

## Project Structure

```
snake_rl/
├── agent.py           # DQN Agent implementation
├── env.py             # Snake game environment
├── model.py           # Q-Network neural network architecture
├── train.py           # Training script
├── play.py            # Run trained agent
├── human_play.py      # Manual game play
└── snake_ddqn.pth     # Pre-trained model weights (Not included in repo . Get this by running train.py)
```

## Installation

### Requirements
- Python 3.7+

### Setup

1. Clone and navigate to the project directory:

```bash
git clone https://github.com/sawanrepo/snake_rl.git
cd snake_rl
```

2. Create a virtual environment:
```bash
python -m venv venv
```

3. Activate the virtual environment:

**On Windows:**
```bash
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
source venv/bin/activate
```

4. Install dependencies from requirements.txt:
```bash
pip install -r requirements.txt
```

## Usage

### Train the Agent
Train the DQN agent from scratch:
```bash
python train.py
```
This will train the agent for 1000 episodes and save the model weights every 50 episodes.

### Watch the Trained Agent Play
Run the pre-trained agent:
```bash
python play.py
```
The agent will play the game using the trained model and display the final score.

### Play Manually
Play the game yourself:
```bash
python human_play.py
```
- **Arrow Keys**: Move the snake (UP, DOWN, LEFT, RIGHT)
- **ESC**: Quit the game

## How It Works

### Game Environment (`env.py`)
- 20x20 grid-based game world
- Snake starts with length 3
- Food spawns randomly on the board
- Episode ends when snake hits wall or itself

### Agent Architecture (`agent.py`, `model.py`)
- **State**: 12-dimensional vector containing:
  - Distance to food (x, y)
  - Snake head position relative to body
  - Direction of movement
  
- **Actions**: 4 possible moves
  - 0: UP
  - 1: DOWN
  - 2: LEFT
  - 3: RIGHT

- **Neural Network**: 3-layer fully connected network
  - Input: 12 (state size)
  - Hidden: 128 neurons (ReLU activation)
  - Hidden: 128 neurons (ReLU activation)
  - Output: 4 (action Q-values)

### Learning Strategy
- **Algorithm**: Deep Q-Network (DQN)
- **Discount Factor (γ)**: 0.99
- **Exploration (ε)**: Starts at 1.0, decays to 0.01
- **Memory**: Experience replay with 100,000 capacity
- **Batch Size**: 64
- **Optimizer**: Adam (learning rate: 0.001)

## Performance

The agent learns to:
- Navigate toward food efficiently
- Avoid walls and self-collision
- Maximize score over episodes
- Improve through exploration and exploitation balance

Training typically shows improvement after several hundred episodes.

## Customization

### Modify Training Parameters
Edit `agent.py` to adjust:
- `gamma`: Discount factor
- `epsilon_decay`: Exploration decay rate
- `batch_size`: Experience replay batch size
- `update_target_steps`: Target network update frequency

### Adjust Game Environment
Edit `env.py` to change:
- Grid size (default: 20x20)
- Reward structure
- Game difficulty
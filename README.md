# Dynamic Pricing with Deep Reinforcement Learning

Implementation of DQN-based dynamic pricing for e-commerce platforms.

## Team: BrainStormers

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```bash
# Train agent
python train.py

# Test environment
python environment.py
```

## Project Structure
- `environment.py` - E-commerce pricing environment
The `DynamicPricingEnv` class defines a custom reinforcement learning environment for dynamic pricing in e-commerce. The environment simulates an agent adjusting product prices to maximize profit, considering factors like demand, inventory, competitor pricing, and time of day. The state space includes the current price, inventory, demand level, competitor's price, and the hour of the day, while the action space offers 5 discrete actions: decreasing, maintaining, or increasing the price by 10%, 5%, or 0%. The demand is calculated based on price elasticity, competitor pricing, and time of day, with added randomness. Revenue and profit are computed after each action, factoring in penalties for extreme pricing or stockouts. The episode ends when the maximum steps are reached or inventory is depleted. The agent receives a reward based on profit, with penalties for poor pricing strategies. The environment aims to help the agent learn optimal pricing strategies through trial and error.

- `agent.py` - DQN agent with experience replay
This implements a Deep Q-Network (DQN) system for dynamic pricing. The `DQN` class defines a neural network that maps states to Q-values using two hidden layers. The `ReplayBuffer` stores past experiences and samples random batches to stabilize learning. The `DQNAgent` manages the learning process: it maintains both a main Q-network and a target network, uses an Adam optimizer and MSE loss, and stores transitions in the replay buffer. The agent selects actions using an epsilon-greedy strategy, gradually reducing exploration over time. During training, it samples batches from memory, computes current and target Q-values, minimizes the difference through backpropagation, and periodically updates the target network. It also includes methods to save and load model checkpoints.

- `train.py` - Training script
This trains a Deep Q-Network (DQN) agent for dynamic pricing using a custom environment (`DynamicPricingEnv`) and agent (`DQNAgent`). The `train_agent` function initializes the environment and agent, then runs the training process for a specified number of episodes. For each episode, the agent selects actions, interacts with the environment, stores experiences, and trains on those experiences to minimize the loss. Training progress is printed every 50 episodes, showing average rewards, revenues, and losses. After training, the model is saved, and training metrics (episode rewards, revenues, and losses) are plotted and saved as a PNG file. The `moving_average` function is used to smooth out the curves in the plots. The `plot_training_results` function visualizes these metrics across episodes. The entire training procedure is executed by calling `train_agent(episodes=500, max_steps=100)` in the main section.


- `evaluate.py` - Evalutaing the algorithm 
This evaluates the performance of a trained Deep Q-Network (DQN) agent on the dynamic pricing environment. The `evaluate_agent` function tests the agent over multiple episodes, collecting rewards, revenues, and price histories during each episode. It prints the total revenue and units sold for each episode, then computes the average revenue and reward across all episodes. The function also compares the RL agent's performance with several baseline strategies (fixed price, random, high price, and low price) by running each strategy in the environment for a set number of episodes and comparing the average revenue generated. It visualizes the results using bar charts, comparing the average revenue and standard deviation of each strategy, and plots how the agent’s price evolves over time in the `plot_price_evolution` function. The trained agent is loaded from a file and evaluated using `evaluate_agent`. Results are saved as PNG images and printed in the console.

- `requirement.txt` - Dependencies 

## Results
- RL agent learns to optimize pricing dynamically
- Balances revenue maximization with customer satisfaction
- Adapts to competitor prices and demand fluctuations
# ASSIGNMENT_BRAINSTROMERS_MLA202

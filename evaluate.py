import numpy as np
import matplotlib.pyplot as plt
from environment import DynamicPricingEnv
from agent import DQNAgent

def evaluate_agent(agent, episodes=10, max_steps=100):
    """Evaluate trained agent"""

    env = DynamicPricingEnv(max_steps=max_steps)

    total_rewards = []
    total_revenues = []
    price_histories = []

    for episode in range(episodes):
        state = env.reset()
        episode_reward = 0
        prices = []

        for step in range(max_steps):
            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)

            episode_reward += reward
            prices.append(env.current_price)

            if done:
                break

        total_rewards.append(episode_reward)
        total_revenues.append(info['total_revenue'])
        price_histories.append(prices)

        print(f"Episode {episode + 1}: Revenue = ${info['total_revenue']:.2f}, "
              f"Units Sold = {info['total_units_sold']}")

    print(f"\nAverage Revenue: ${np.mean(total_revenues):.2f}")
    print(f"Average Reward: {np.mean(total_rewards):.2f}")

    # Compare with baseline strategies
    compare_strategies(env, agent)

    # Plot price evolution
    plot_price_evolution(price_histories)

    return total_rewards, total_revenues

def compare_strategies(env, rl_agent, episodes=20):
    """Compare RL agent with baseline strategies"""

    strategies = {
        'RL Agent': lambda state: rl_agent.select_action(state, training=False),
        'Fixed Price': lambda state: 2,  # Always maintain price
        'Random': lambda state: np.random.randint(0, 5),
        'High Price': lambda state: 4,  # Always increase
        'Low Price': lambda state: 0,   # Always decrease
    }

    results = {name: [] for name in strategies}

    for name, strategy in strategies.items():
        for _ in range(episodes):
            state = env.reset()
            total_revenue = 0

            for _ in range(100):
                action = strategy(state)
                state, reward, done, info = env.step(action)
                if done:
                    total_revenue = info['total_revenue']
                    break

            results[name].append(total_revenue)

    # Plot comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    positions = range(len(strategies))
    means = [np.mean(results[name]) for name in strategies]
    stds = [np.std(results[name]) for name in strategies]

    ax.bar(positions, means, yerr=stds, capsize=5, alpha=0.7)
    ax.set_xticks(positions)
    ax.set_xticklabels(strategies.keys(), rotation=45, ha='right')
    ax.set_ylabel('Average Revenue ($)')
    ax.set_title('Pricing Strategy Comparison')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('strategy_comparison.png', dpi=300, bbox_inches='tight')
    print("\nStrategy comparison saved as 'strategy_comparison.png'")
    plt.close()

    # Print results
    print("\nStrategy Comparison Results:")
    for name in strategies:
        print(f"{name:15s}: ${np.mean(results[name]):8.2f} ± ${np.std(results[name]):6.2f}")

def plot_price_evolution(price_histories):
    """Plot how prices evolve over episodes"""
    fig, ax = plt.subplots(figsize=(12, 6))

    for i, prices in enumerate(price_histories[:5]):  # Plot first 5 episodes
        ax.plot(prices, label=f'Episode {i+1}', alpha=0.7)

    ax.set_xlabel('Time Step')
    ax.set_ylabel('Price ($)')
    ax.set_title('Price Evolution Over Episodes')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('price_evolution.png', dpi=300, bbox_inches='tight')
    print("Price evolution saved as 'price_evolution.png'")
    plt.close()

if __name__ == "__main__":
    # Load trained agent
    env = DynamicPricingEnv()
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DQNAgent(state_dim, action_dim)
    agent.load('trained_pricing_agent.pth')

    # Evaluate
    evaluate_agent(agent, episodes=10)
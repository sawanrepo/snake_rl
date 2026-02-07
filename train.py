from env import SnakeEnv
from agent import DQNAgent

episodes = 1000

env = SnakeEnv(render=False)
agent = DQNAgent(state_size=12, action_size=4)

for episode in range(episodes):
    state = env.reset()
    total_reward = 0

    while True:
        action = agent.act(state)
        reward, done, score = env.step(action)
        next_state = env.get_state()

        agent.remember(state, action, reward, next_state, done)
        agent.train()

        state = next_state
        total_reward += reward

        if done:
            break

    print(
        f"Episode {episode} | Score: {score} | "
        f"Epsilon: {agent.epsilon:.3f}"
    )

    if episode % 50 == 0:
        import torch
        torch.save(agent.policy_net.state_dict(), "snake_ddqn.pth")

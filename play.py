import torch
from env import SnakeEnv
from model import QNetwork
env = SnakeEnv(render=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = QNetwork(12, 4).to(device)
model.load_state_dict(
    torch.load("snake_ddqn.pth", map_location=device)
)
model.eval()

state = env.reset()

while True:
    state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        action = torch.argmax(model(state_t)).item()

    _, done, score = env.step(action)
    state = env.get_state()

    if done:
        print("Final Score:", score)
        break

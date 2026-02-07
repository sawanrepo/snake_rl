import pygame
from env import SnakeEnv

def main():
    pygame.init()

    env = SnakeEnv(render=True)
    state = env.reset()

    # Default action (RIGHT)
    action = 3

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_UP:
                    action = 0
                elif event.key == pygame.K_DOWN:
                    action = 1
                elif event.key == pygame.K_LEFT:
                    action = 2
                elif event.key == pygame.K_RIGHT:
                    action = 3
                elif event.key == pygame.K_ESCAPE:
                    running = False

        _, done, score = env.step(action)

        if done:
            print("Game Over | Score:", score)
            state = env.reset()
            action = 3   # reset direction

    pygame.quit()


if __name__ == "__main__":
    main()

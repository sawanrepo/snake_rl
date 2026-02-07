import random
import numpy as np
import pygame
from enum import Enum


class Direction(Enum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


class SnakeEnv:
    def __init__(self, w=20, h=20, render=False):
        self.w = w
        self.h = h
        self.render = render
        self.block_size = 20
        self.reset()

        if self.render:
            pygame.init()
            self.display = pygame.display.set_mode(
                (self.w * self.block_size, self.h * self.block_size)
            )
            pygame.display.set_caption("Snake RL")
            self.clock = pygame.time.Clock()

    def reset(self):
        self.direction = Direction.RIGHT
        self.head = [self.w // 2, self.h // 2]
        self.snake = [
            self.head,
            [self.head[0] - 1, self.head[1]],
            [self.head[0] - 2, self.head[1]],
        ]
        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0
        return self.get_state()

    def _place_food(self):
        while True:
            x = random.randint(0, self.w - 1)
            y = random.randint(0, self.h - 1)
            if [x, y] not in self.snake:
                self.food = [x, y]
                break

    def step(self, action):
        self.frame_iteration += 1
        self._move(action)
        self.snake.insert(0, self.head)

        reward = 0
        done = False

        # 1️⃣ Collision (wall or self)
        if self._collision():
            reward = -15
            done = True
            return reward, done, self.score

        # 2️⃣ Distance-based reward (food)
        prev_dist = self._distance(self.snake[1], self.food)
        new_dist = self._distance(self.head, self.food)

        if new_dist < prev_dist:
            reward += 0.5

        # 3️⃣ Danger penalty (near wall or self)
        danger_count = 0
        if self._is_danger([self.head[0], self.head[1] - 1]):
            danger_count += 1
        if self._is_danger([self.head[0], self.head[1] + 1]):
            danger_count += 1
        if self._is_danger([self.head[0] - 1, self.head[1]]):
            danger_count += 1
        if self._is_danger([self.head[0] + 1, self.head[1]]):
            danger_count += 1

        if danger_count >= 2:
            reward -= 1

        # 4️⃣ Food eaten
        if self.head == self.food:
            self.score += 1
            reward = 10
            self._place_food()
        else:
            self.snake.pop()

        # 5️⃣ Timeout (anti-loop)
        if self.frame_iteration > 100 * len(self.snake):
            reward = -10
            done = True

        if self.render:
            self._update_ui()
            self.clock.tick(10)

        return reward, done, self.score

    def _collision(self):
        if (
            self.head[0] < 0
            or self.head[0] >= self.w
            or self.head[1] < 0
            or self.head[1] >= self.h
        ):
            return True
        if self.head in self.snake[1:]:
            return True
        return False

    def _move(self, action):
        dir_map = {
            0: Direction.UP,
            1: Direction.DOWN,
            2: Direction.LEFT,
            3: Direction.RIGHT,
        }
        new_dir = dir_map[action]

        # Prevent reverse move
        if (
            (self.direction == Direction.UP and new_dir == Direction.DOWN)
            or (self.direction == Direction.DOWN and new_dir == Direction.UP)
            or (self.direction == Direction.LEFT and new_dir == Direction.RIGHT)
            or (self.direction == Direction.RIGHT and new_dir == Direction.LEFT)
        ):
            new_dir = self.direction

        self.direction = new_dir
        x, y = self.head

        if self.direction == Direction.UP:
            y -= 1
        elif self.direction == Direction.DOWN:
            y += 1
        elif self.direction == Direction.LEFT:
            x -= 1
        elif self.direction == Direction.RIGHT:
            x += 1

        self.head = [x, y]

    def get_state(self):
        head = self.head

        danger_up = self._is_danger([head[0], head[1] - 1])
        danger_down = self._is_danger([head[0], head[1] + 1])
        danger_left = self._is_danger([head[0] - 1, head[1]])
        danger_right = self._is_danger([head[0] + 1, head[1]])

        dir_up = self.direction == Direction.UP
        dir_down = self.direction == Direction.DOWN
        dir_left = self.direction == Direction.LEFT
        dir_right = self.direction == Direction.RIGHT

        food_up = self.food[1] < head[1]
        food_down = self.food[1] > head[1]
        food_left = self.food[0] < head[0]
        food_right = self.food[0] > head[0]

        return np.array(
            [
                danger_up,
                danger_down,
                danger_left,
                danger_right,
                dir_up,
                dir_down,
                dir_left,
                dir_right,
                food_up,
                food_down,
                food_left,
                food_right,
            ],
            dtype=int,
        )

    def _is_danger(self, pos):
        if (
            pos[0] < 0
            or pos[0] >= self.w
            or pos[1] < 0
            or pos[1] >= self.h
        ):
            return True
        if pos in self.snake:
            return True
        return False

    def _distance(self, p1, p2):
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

    def _update_ui(self):
        self.display.fill((0, 0, 0))
        for pt in self.snake:
            pygame.draw.rect(
                self.display,
                (0, 255, 0),
                pygame.Rect(
                    pt[0] * self.block_size,
                    pt[1] * self.block_size,
                    self.block_size,
                    self.block_size,
                ),
            )
        pygame.draw.rect(
            self.display,
            (255, 0, 0),
            pygame.Rect(
                self.food[0] * self.block_size,
                self.food[1] * self.block_size,
                self.block_size,
                self.block_size,
            ),
        )
        pygame.display.flip()

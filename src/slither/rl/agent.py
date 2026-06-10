import torch
import random
from collections import deque

from slither.rl.model import Linear_Qnet, QTrainer

MAX_MEMORY = 1_000_000
BATCH_SIZE = 128

LR = 0.001

# Harmonogram eksploracji ε-greedy: ε = EPS_START − liczba_gier, próg = randint(0, EPS_THRESHOLD).
EPS_START = 500
EPS_THRESHOLD = 700


class Agent:
    def __init__(self) -> None:
        self.number_of_games = 0
        self.epsilon = 0
        self.gamma = 0.99  # Discount rate
        self.memory = deque(maxlen=MAX_MEMORY)
        self.model = Linear_Qnet(9, 256, 4)
        self.trainer = QTrainer(self.model, LR, self.gamma)

    def remember(self, state, action, reward, next_state, game_over):
        self.memory.append((state, action, reward, next_state, game_over))

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_sample = self.memory
        states, actions, rewards, next_states, game_overs = zip(*mini_sample)
        return self.trainer.train_step(states, actions, rewards, next_states, game_overs)

    def train_short_memory(self, state, action, reward, next_state, game_over):
        return self.trainer.train_step(state, action, reward, next_state, game_over)

    def get_action(self, state):
        # Exploration exploitation tradeoff
        self.epsilon = EPS_START - self.number_of_games
        final_move = [0, 0, 0, 0]
        if random.randint(0, EPS_THRESHOLD) < self.epsilon:
            move = random.randint(0, 2)
            final_move[move] = 1
            final_move[3] = random.randint(0, 1)
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction[:3]).item()
            final_move[move] = 1
            if prediction[3] > 0.5:
                final_move[3] = 1

        return final_move

    def get_action_from_model_only(self, state, model):
        final_move = [0, 0, 0, 0]
        state0 = torch.tensor(state, dtype=torch.float)
        prediction = self.model(state0)
        move = torch.argmax(prediction[:3]).item()
        final_move[move] = 1
        if prediction[3] > 0.5:
            final_move[3] = 1
        return final_move

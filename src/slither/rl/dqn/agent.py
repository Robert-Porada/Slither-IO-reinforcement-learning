import os
import torch
import random
from collections import deque

from slither.rl.dqn.model import Linear_Qnet, QTrainer
from slither.rl.dqn.environment import STATE_SIZE, ACTION_SIZE

# Rozmiar replay buffera. Za duży (≈ cała historia runu) trzyma stare tranzycje z losowej
# wczesnej polityki i ściąga naukę wstecz (off-policy drift) — flaga SLITHER_MAX_MEMORY
# pozwala go skrócić, by stary materiał był eksmitowany.
MAX_MEMORY = int(os.environ.get("SLITHER_MAX_MEMORY", "1000000"))
BATCH_SIZE = 128

# LR podniesione z 0.001: skala nagród /20 skurczyła gradient, LR to kompensuje.
# Flaga SLITHER_LR — strojenie pod kadencję uczenia (replay co krok robi większe, pewniejsze
# kroki niż dawny schemat pojedynczych próbek, więc bywa, że trzeba LR obniżyć).
LR = float(os.environ.get("SLITHER_LR", "0.0025"))

# Harmonogram eksploracji ε-greedy: ε maleje liniowo od EPS_MAX do EPS_MIN przez
# pierwsze `exploration_episodes` gier (domyślnie EXPLORATION_FRACTION całości),
# potem zostaje na podłodze EPS_MIN (stała, niewielka eksploracja).
EPS_MAX = 1.0
# Podłoga ε (flaga SLITHER_EPS_MIN). Zbyt niska (0.05) -> kolaps eksploracji: polityka
# przestaje widzieć nagradzane stany, bufor pełen bladych greedy trajektorii, wartość zapada.
EPS_MIN = float(os.environ.get("SLITHER_EPS_MIN", "0.05"))
EXPLORATION_FRACTION = 0.8
DEFAULT_EXPLORATION_EPISODES = 400  # fallback, gdy liczba epizodów nieznana (run bez limitu)

# §4.5 sieć docelowa (target network). USE_TARGET_NETWORK=False przywraca wariant
# z jedną siecią (cel liczony z sieci online) — przełącznik między rozwiązaniami.
USE_TARGET_NETWORK = True
TARGET_SYNC_EVERY = 1000  # co ile kroków uczenia kopiować wagi online -> target (sync twardy)
# Soft target update (Polyak): target ← τ·online + (1−τ)·target KAŻDYM krokiem. Gładki,
# ruchomy cel zamiast skokowego twardego synca -> mniej oscylacji/przeszacowania. 0 = twardy sync.
TARGET_TAU = float(os.environ.get("SLITHER_TARGET_TAU", "0")) or None

# γ (dyskonto). Niższe γ przycina sufit wartości Q_max≈r/(1−γ) -> mniejsze przeszacowanie.
GAMMA = float(os.environ.get("SLITHER_GAMMA", "0.99"))

# §5 Double DQN (Krok 5): online wybiera argmax, target wycenia — tłumi przeszacowanie.
# Wymaga USE_TARGET_NETWORK=True. Flaga A/B (domyślnie off = waniliowy cel).
DOUBLE_DQN = os.environ.get("SLITHER_DOUBLE_DQN", "0") == "1"
# Przycinanie normy gradientu (stabilizacja przy eksplozji straty). 0 = wyłączone.
GRAD_CLIP_NORM = float(os.environ.get("SLITHER_GRAD_CLIP_NORM", "0")) or None


class Agent:
    def __init__(self, exploration_episodes=None) -> None:
        self.number_of_games = 0
        self.epsilon = EPS_MAX
        self.gamma = GAMMA  # Discount rate (flaga SLITHER_GAMMA)
        self.exploration_episodes = exploration_episodes or DEFAULT_EXPLORATION_EPISODES
        self.memory = deque(maxlen=MAX_MEMORY)
        self.model = Linear_Qnet(STATE_SIZE, 256, ACTION_SIZE)
        self.trainer = QTrainer(
            self.model,
            LR,
            self.gamma,
            use_target=USE_TARGET_NETWORK,
            target_sync_every=TARGET_SYNC_EVERY,
            double_dqn=DOUBLE_DQN,
            grad_clip_norm=GRAD_CLIP_NORM,
            target_tau=TARGET_TAU,
        )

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

    def _epsilon(self):
        # Liniowy zanik EPS_MAX -> EPS_MIN przez exploration_episodes gier, potem podłoga.
        frac = min(1.0, self.number_of_games / self.exploration_episodes)
        return EPS_MAX - (EPS_MAX - EPS_MIN) * frac

    def get_action(self, state):
        # Exploration exploitation tradeoff. Akcja = one-hot długości ACTION_SIZE (6).
        self.epsilon = self._epsilon()
        final_move = [0] * ACTION_SIZE
        if random.random() < self.epsilon:
            idx = random.randint(0, ACTION_SIZE - 1)
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            idx = torch.argmax(prediction).item()
        final_move[idx] = 1
        return final_move

    def get_action_from_model_only(self, state, model):
        # §4.2: używamy PRZEKAZANEGO modelu (np. wczytanego z pliku w evaluate.py),
        # a nie self.model. Wcześniej arg `model` był ignorowany, więc ocena szła
        # świeżo zainicjalizowaną siecią. Czysta inferencja -> bez gradientu.
        final_move = [0] * ACTION_SIZE
        state0 = torch.tensor(state, dtype=torch.float)
        with torch.no_grad():
            prediction = model(state0)
        idx = torch.argmax(prediction).item()
        final_move[idx] = 1
        return final_move

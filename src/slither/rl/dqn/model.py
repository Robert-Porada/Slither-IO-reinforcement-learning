import copy

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from slither.paths import MODELS_DIR


class Linear_Qnet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size) -> None:
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        self.linear3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = F.relu(self.linear1(x))
        x = F.relu(self.linear2(x))
        x = self.linear3(x)
        return x

    def layer_sizes(self):
        """Rozmiary warstw [wejście, ukryte..., wyjście] — np. do raportu konfiguracji."""
        linears = [m for m in self.children() if isinstance(m, nn.Linear)]
        return [linears[0].in_features] + [l.out_features for l in linears]


    def save(self, filename="model.pth"):
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        file_name = MODELS_DIR / filename
        torch.save(self.state_dict(), file_name)

    def load(self, filepath=None):
        if filepath is None:
            filepath = MODELS_DIR / "model.pth"
        self.load_state_dict(torch.load(filepath))
        self.eval()

class QTrainer:
    def __init__(self, model, lr, gamma, use_target=False, target_sync_every=1000,
                 double_dqn=False, grad_clip_norm=None, target_tau=None) -> None:
        self.model = model
        self.lr = lr
        self.gamma = gamma
        # Double DQN (Krok 5): akcję bootstrapu WYBIERA sieć online, a WYCENIA docelowa —
        # tłumi przeszacowanie z operatora max. Wymaga use_target=True.
        self.double_dqn = double_dqn and use_target
        # Przycinanie normy gradientu (stabilizacja): None = wyłączone.
        self.grad_clip_norm = grad_clip_norm
        self.optimizer = optim.Adam(model.parameters(), lr=self.lr)
        # MSE: przy nagrodach rzędu dziesiątek błędy TD też są rzędu 10-50, więc Huber
        # (SmoothL1, beta=1) dusił gradienty do ~1 -> niedouczenie i kolaps argmax (fix 4).
        # Wracamy do MSE; szpice straty zaadresujemy raczej skalowaniem nagród.
        self.loss = nn.MSELoss()

        # §4.5 sieć docelowa: gdy włączona, max Q(s', ·) w celu Bellmana liczy osobna,
        # okresowo synchronizowana kopia sieci (stabilny, „zamrożony" cel). Gdy wyłączona,
        # cel liczy sieć online — dokładnie zachowanie sprzed wprowadzenia sieci docelowej.
        self.use_target = use_target
        self.target_sync_every = target_sync_every
        # τ>0 -> soft (Polyak) update co krok; None/0 -> twardy sync co target_sync_every.
        self.target_tau = target_tau
        self._learn_steps = 0
        # Diagnostyka: średnie max_a Q(s', a) (wartość bootstrapu) z ostatniego wywołania
        # train_step po próbkach nieterminalnych. Sygnał przeszacowania / dryfu Q w czasie
        # (rośnie monotonicznie → podejrzenie przeszacowania, zob. Double DQN). None, gdy
        # w wywołaniu były same stany terminalne. Liczone z wartości i tak wyznaczanych
        # w celu Bellmana — bez dodatkowego forward passa.
        self.last_max_q = None
        if self.use_target:
            self.target_model = copy.deepcopy(model)
            self.target_model.eval()
        else:
            self.target_model = None

    def train_step(self, state, action, reward, next_state, game_over):
        state = torch.tensor(state, dtype=torch.float)
        next_state = torch.tensor(next_state, dtype=torch.float)
        action = torch.tensor(action, dtype=torch.float)
        reward = torch.tensor(reward, dtype=torch.float)
        # (n, x)

        if len(state.shape) == 1:
            # (1, x)
            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            game_over = (game_over, )

        # Simplified bellman equasion
        # 1. Predicted q values with current statte
        pred = self.model(state)

        # Cel Bellmana traktujemy jak STAŁĄ etykietę: budujemy go pod no_grad, więc
        # gradient nie przepływa przez cel (ani przez Q(next_state)). pred liczone
        # powyżej, poza blokiem, zachowuje graf — strata uczy tylko predykcji.
        # Cel liczymy z sieci docelowej (jeśli włączona) albo z sieci online (jeśli nie).
        q_net = self.target_model if self.use_target else self.model
        with torch.no_grad():
            target = pred.clone()
            # Wektoryzacja: JEDEN forward na cały batch zamiast pętli po próbkach (krytyczne,
            # gdy replay liczy się co krok). Matematyka identyczna z dawną pętlą:
            #   Q_new = r + γ·max_a q_net(s')   dla stanów nieterminalnych, r dla terminalnych;
            #   nadpisujemy tylko komórkę wykonanej akcji (argmax one-hota).
            if self.double_dqn:
                # Akcję wybiera sieć ONLINE (argmax), wycenia ją sieć DOCELOWA.
                next_actions = self.model(next_state).argmax(dim=1)         # (B,)
                next_q_target = self.target_model(next_state)               # (B, A)
                max_next = next_q_target[torch.arange(len(state)), next_actions]  # (B,)
            else:
                # Waniliowo: sieć docelowa wybiera I wycenia (max_a target(s')).
                max_next = q_net(next_state).max(dim=1).values          # (B,)
            not_done = torch.tensor(
                [not g for g in game_over], dtype=torch.float       # (B,)
            )
            q_new = reward + self.gamma * max_next * not_done       # terminal -> r
            action_idx = action.argmax(dim=1)                       # (B,)
            target[torch.arange(len(state)), action_idx] = q_new
            # Diagnostyka: średnie max Q(s', ·) po próbkach NIEterminalnych.
            nd = not_done.bool()
            self.last_max_q = float(max_next[nd].mean()) if bool(nd.any()) else None

        # 2. q_new = r + y * max(next_predicted q value) --> only if not game over
        # pred.clone()
        # preds[argmax(actoon)] = q_new
        self.optimizer.zero_grad()
        # print("target", target, "pred", pred)
        loss = self.loss(target, pred)
        loss.backward()
        if self.grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
        self.optimizer.step()

        # Synchronizacja sieci docelowej: soft (Polyak, co krok) gdy target_tau ustawione,
        # inaczej twardy sync co `target_sync_every` kroków uczenia.
        if self.use_target:
            self._learn_steps += 1
            if self.target_tau is not None:
                with torch.no_grad():
                    tau = self.target_tau
                    for tp, p in zip(self.target_model.parameters(), self.model.parameters()):
                        tp.mul_(1.0 - tau).add_(tau * p)
            elif self._learn_steps % self.target_sync_every == 0:
                self.target_model.load_state_dict(self.model.state_dict())

        return loss.item()
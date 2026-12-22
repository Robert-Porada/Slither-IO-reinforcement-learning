"""Rejestr agentów dostępnych w menu gry i w nagraniach: modele z `models/` + heurystyki.

Wyniki = protokół testowy z `docs/EXPERIMENTS.md` (100 epizodów, seedy 10000–10099,
limit 6000 klatek), liczony w Arenie: `python scripts/eval_policy.py --agent <klucz>`.
"""

from dataclasses import dataclass

from slither.paths import MODELS_DIR


@dataclass(frozen=True)
class AgentSpec:
    key: str
    name: str        # krótka nazwa (podpis nad wężem, HUD)
    kind: str        # "ppo" | "dqn2026" | "dqn2024" | "heuristic"
    source: str      # plik w models/ albo nazwa heurystyki
    summary: str     # jedno zdanie do menu
    orbs: float      # orby/epizod na protokole testowym
    kills: float
    survival: float

    @property
    def path(self):
        return MODELS_DIR / self.source


AGENTS = [
    AgentSpec("ppo_E5", "PPO E5", "ppo", "ppo_E5.pt",
              "Best agent: PPO, 24M frames, eats and hunts", 323.8, 10.03, 0.59),
    AgentSpec("ppo_E3b", "PPO E3b", "ppo", "ppo_E3b.pt",
              "PPO, long horizon + strong death penalty, 10M frames", 298.4, 4.54, 0.69),
    AgentSpec("ppo_E6", "PPO E6", "ppo", "ppo_E6.pt",
              "Dead end: death penalty x2, cautious and passive", 259.2, 2.78, 0.68),
    AgentSpec("ppo_E3a", "PPO E3a", "ppo", "ppo_E3a.pt",
              "PPO with a longer planning horizon", 257.5, 4.08, 0.43),
    AgentSpec("ppo_E4", "PPO E4", "ppo", "ppo_E4.pt",
              "Dead end: kill bonus x3, reckless hunter", 215.1, 6.07, 0.43),
    AgentSpec("ppo_E2", "PPO E2", "ppo", "ppo_E2.pt",
              "First PPO: great eater, kamikaze around enemies", 219.0, 3.70, 0.19),
    AgentSpec("potential", "Potential field", "heuristic", "potential",
              "Hand-written: orbs attract, enemies and walls repel", 200.3, 3.12, 0.79),
    AgentSpec("greedy", "Greedy", "heuristic", "greedy",
              "Hand-written: steer to the nearest orb", 63.5, 1.17, 0.03),
    AgentSpec("random", "Random", "heuristic", "random",
              "Random steering, the floor", 1.6, 0.00, 0.00),
    AgentSpec("dqn_2026", "DQN 2026", "dqn2026", "best_dqn_model.pth",
              "Best DQN after the 2026 fixes (decides every frame)", 2.3, 0.03, 0.00),
    AgentSpec("dqn_2024", "DQN 2024", "dqn2024", "model_9_256_256_4.pth",
              "The original 2024 DQN", 0.4, 0.00, 0.00),
]

BY_KEY = {a.key: a for a in AGENTS}
DEFAULT_AGENT = "ppo_E5"

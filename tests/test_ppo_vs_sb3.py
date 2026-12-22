"""Zgodność własnego PPO (slither.rl.ppo) ze Stable-Baselines3.

1. GAE/returns identyczne z SB3 RolloutBuffer.
2. Jeden krok uczenia (strata + gradient + clip normy + Adam) daje identyczne wagi jak
   SB3 PPO.train() przy tych samych wagach startowych i tych samych danych.
3. End-to-end: CartPole-v1 rozwiązany.
SB3 i gymnasium są zależnościami wyłącznie testowymi.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

sb3 = pytest.importorskip("stable_baselines3")
gym = pytest.importorskip("gymnasium")

from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.logger import configure

from slither.rl.ppo import ActorCritic, PPOConfig, compute_gae, make_optimizer, ppo_update, train

GAMMA, LAM = 0.99, 0.95


def test_gae_matches_sb3():
    rng = np.random.default_rng(0)
    T, E = 64, 4
    rewards = rng.normal(size=(T, E)).astype(np.float32)
    values = rng.normal(size=(T, E)).astype(np.float32)
    dones = (rng.random((T, E)) < 0.1).astype(np.float32)
    last_values = rng.normal(size=E).astype(np.float32)

    adv, ret = compute_gae(rewards, values, dones, last_values, GAMMA, LAM)

    buf = RolloutBuffer(T, spaces.Box(-1, 1, (3,)), spaces.Discrete(6), device="cpu",
                        gae_lambda=LAM, gamma=GAMMA, n_envs=E)
    buf.rewards[:] = rewards
    buf.values[:] = values
    buf.episode_starts[0] = 0.0
    buf.episode_starts[1:] = dones[:-1]   # SB3: episode_starts[t+1] == nasze dones[t]
    buf.compute_returns_and_advantage(last_values=torch.as_tensor(last_values), dones=dones[-1])

    np.testing.assert_allclose(adv, buf.advantages, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ret, buf.returns, rtol=1e-5, atol=1e-5)


class _DummyEnv(gym.Env):
    def __init__(self, obs_size, n_actions):
        self.observation_space = spaces.Box(-1, 1, (obs_size,), np.float32)
        self.action_space = spaces.Discrete(n_actions)

    def reset(self, seed=None, options=None):
        return np.zeros(self.observation_space.shape, np.float32), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape, np.float32), 0.0, False, False, {}


def _copy_weights_to_sb3(mine, policy):
    pairs = [
        (mine.actor[0], policy.mlp_extractor.policy_net[0]),
        (mine.actor[2], policy.mlp_extractor.policy_net[2]),
        (mine.actor[4], policy.action_net),
        (mine.critic[0], policy.mlp_extractor.value_net[0]),
        (mine.critic[2], policy.mlp_extractor.value_net[2]),
        (mine.critic[4], policy.value_net),
    ]
    with torch.no_grad():
        for src, dst in pairs:
            dst.weight.copy_(src.weight)
            dst.bias.copy_(src.bias)
    return pairs


def test_update_step_matches_sb3():
    obs_size, n_actions, hidden, T = 10, 6, (32, 32), 256
    cfg = PPOConfig(n_steps=T, batch_size=T, n_epochs=1, learning_rate=3e-4, gamma=GAMMA,
                    gae_lambda=LAM, clip_range=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
                    hidden=hidden)
    torch.manual_seed(0)
    mine = ActorCritic(obs_size, n_actions, hidden)
    model = PPO("MlpPolicy", _DummyEnv(obs_size, n_actions), n_steps=T, batch_size=T, n_epochs=1,
                learning_rate=cfg.learning_rate, gamma=GAMMA, gae_lambda=LAM, clip_range=0.2,
                ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, device="cpu", seed=0,
                policy_kwargs=dict(net_arch=dict(pi=list(hidden), vf=list(hidden)), activation_fn=nn.Tanh))
    assert model.policy.optimizer.defaults["eps"] == 1e-5
    pairs = _copy_weights_to_sb3(mine, model.policy)

    # Dane rollout: logp „starej" polityki zaszumione, żeby część ratio wpadła w clip.
    rng = np.random.default_rng(1)
    obs = rng.uniform(-1, 1, (T, 1, obs_size)).astype(np.float32)
    actions = rng.integers(0, n_actions, (T, 1))
    rewards = rng.normal(size=(T, 1)).astype(np.float32)
    dones = (rng.random((T, 1)) < 0.05).astype(np.float32)
    with torch.no_grad():
        o = torch.as_tensor(obs.reshape(T, obs_size))
        values = mine.value(o).numpy().reshape(T, 1)
        logp = mine.dist(o).log_prob(torch.as_tensor(actions.reshape(T))).numpy().reshape(T, 1)
    logp = (logp + rng.normal(scale=0.3, size=logp.shape)).astype(np.float32)
    last_values = np.zeros(1, np.float32)

    w_before = mine.actor[0].weight.detach().clone()

    # --- nasz krok ---
    adv, ret = compute_gae(rewards, values, dones, last_values, GAMMA, LAM)
    batch = {
        "obs": torch.as_tensor(obs.reshape(T, obs_size)),
        "actions": torch.as_tensor(actions.reshape(T)),
        "logp": torch.as_tensor(logp.reshape(T)),
        "adv": torch.as_tensor(adv.reshape(T)),
        "returns": torch.as_tensor(ret.reshape(T)),
    }
    stats = ppo_update(mine, make_optimizer(mine, cfg), batch, cfg)
    assert not torch.allclose(w_before, mine.actor[0].weight)  # krok faktycznie coś zmienił
    assert stats["clip_frac"] > 0.0  # clipping faktycznie testowany

    # --- krok SB3 ---
    buf = model.rollout_buffer
    buf.reset()
    buf.observations[:] = obs
    buf.actions[:] = actions.reshape(T, 1, 1)
    buf.rewards[:] = rewards
    buf.values[:] = values
    buf.log_probs[:] = logp
    buf.episode_starts[0] = 0.0
    buf.episode_starts[1:] = dones[:-1]
    buf.pos, buf.full = T, True
    buf.compute_returns_and_advantage(last_values=torch.as_tensor(last_values), dones=dones[-1])
    model.set_logger(configure(folder=None, format_strings=[]))  # train() bez learn() wymaga loggera
    model.train()

    for src, dst in pairs:
        np.testing.assert_allclose(src.weight.detach().numpy(), dst.weight.detach().numpy(), atol=1e-6)
        np.testing.assert_allclose(src.bias.detach().numpy(), dst.bias.detach().numpy(), atol=1e-6)


class _GymVec:
    """Adapter gymnasium -> interfejs vec env oczekiwany przez ppo.train."""

    def __init__(self, n):
        self.envs = [gym.make("CartPole-v1") for _ in range(n)]
        self.n_envs = n
        self.returns = np.zeros(n)

    def reset(self):
        return np.stack([e.reset(seed=i)[0] for i, e in enumerate(self.envs)]).astype(np.float32)

    def step(self, actions):
        out = []
        for i, (e, a) in enumerate(zip(self.envs, actions)):
            o, r, term, trunc, _ = e.step(int(a))
            self.returns[i] += r
            info = {}
            if term or trunc:
                info = {"final_obs": o.astype(np.float32), "episode": {"return": self.returns[i]}}
                self.returns[i] = 0
                o, _ = e.reset()
            out.append((o.astype(np.float32), r, term, trunc, info))
        o, r, te, tr, inf = zip(*out)
        return np.stack(o), np.array(r, np.float32), np.array(te), np.array(tr), list(inf)

    def close(self):
        pass


def test_solves_cartpole():
    # Hiperparametry z rl-baselines3-zoo dla PPO/CartPole-v1.
    cfg = PPOConfig(n_steps=32, batch_size=256, n_epochs=20, learning_rate=1e-3, gamma=0.98,
                    gae_lambda=0.8, ent_coef=0.0, normalize_reward=False, hidden=(64, 64))
    model = train(_GymVec(8), 4, 2, cfg, total_steps=100_000, seed=0)
    env = gym.make("CartPole-v1")
    returns = []
    for s in range(10):
        o, _ = env.reset(seed=100 + s)
        total, done = 0.0, False
        while not done:
            with torch.no_grad():
                a = int(model.actor(torch.as_tensor(o, dtype=torch.float32)).argmax())
            o, r, term, trunc, _ = env.step(a)
            total += r
            done = term or trunc
        returns.append(total)
    assert np.mean(returns) >= 475, returns

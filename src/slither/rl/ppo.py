"""Minimalistyczny PPO (clip) dla dyskretnych akcji — jeden plik, w stylu CleanRL.

Semantyka celowo zgodna ze Stable-Baselines3 (sprawdzane w tests/test_ppo_vs_sb3.py):
- GAE jak `RolloutBuffer.compute_returns_and_advantage`,
- przy `truncated` do nagrody dodawane jest γ·V(final_obs) (jak SB3 `collect_rollouts`),
- strata: −min(r·A, clip(r)·A) + ent_coef·(−H) + vf_coef·MSE(R, V); przewagi
  normalizowane per minibatch (std nieobciążone, jak SB3),
- Adam(eps=1e-5), przycinanie normy gradientu, LR liniowo do 0 (progress_remaining),
- opcjonalna normalizacja nagrody jak `VecNormalize(norm_reward=True)`.
"""

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Distribution

# Walidacja argumentów Categorical to tylko sprawdzanie (~125 µs/krok w rolloucie) — wyłączamy.
Distribution.set_default_validate_args(False)

# Wątki torch na czas ppo_update: workery środowisk wtedy czekają, więc rdzenie są wolne.
UPDATE_THREADS = 4


@dataclass
class PPOConfig:
    n_steps: int = 512          # kroków na środowisko na rollout
    batch_size: int = 1024      # rozmiar minibatcha
    n_epochs: int = 6
    learning_rate: float = 3e-4
    lr_anneal: bool = True      # liniowo do 0 w trakcie treningu
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    normalize_reward: bool = True
    hidden: tuple = (256, 256)

    def to_dict(self):
        return asdict(self)


def _layer(n_in, n_out, gain):
    layer = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def _mlp(n_in, hidden, n_out, out_gain):
    layers, last = [], n_in
    for h in hidden:
        layers += [_layer(last, h, np.sqrt(2)), nn.Tanh()]
        last = h
    layers.append(_layer(last, n_out, out_gain))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Osobne sieci aktora i krytyka (jak SB3 net_arch=dict(pi=..., vf=...))."""

    def __init__(self, obs_size, n_actions, hidden=(256, 256)):
        super().__init__()
        self.actor = _mlp(obs_size, hidden, n_actions, 0.01)
        self.critic = _mlp(obs_size, hidden, 1, 1.0)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    def dist(self, obs):
        return Categorical(logits=self.actor(obs))


def compute_gae(rewards, values, dones, last_values, gamma, lam):
    """GAE. Tablice (T, n_envs); dones[t] = epizod zakończył się na kroku t."""
    T = len(rewards)
    adv = np.zeros_like(rewards)
    last = 0.0
    for t in reversed(range(T)):
        next_values = last_values if t == T - 1 else values[t + 1]
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values * not_done - values[t]
        last = delta + gamma * lam * not_done * last
        adv[t] = last
    return adv, adv + values


class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = 1e-4

    def update(self, x):
        b_mean, b_var, b_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean = self.mean + delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta**2 * self.count * b_count / tot
        self.var = m2 / tot
        self.count = tot


class RewardNormalizer:
    """Dzieli nagrodę przez odchylenie zdyskontowanego zwrotu (jak SB3 VecNormalize)."""

    def __init__(self, n_envs, gamma, clip=10.0, eps=1e-8):
        self.rms = RunningMeanStd()
        self.returns = np.zeros(n_envs)
        self.gamma, self.clip, self.eps = gamma, clip, eps

    def __call__(self, rewards, dones):
        self.returns = self.returns * self.gamma + rewards
        self.rms.update(self.returns)
        out = np.clip(rewards / np.sqrt(self.rms.var + self.eps), -self.clip, self.clip)
        self.returns[dones] = 0.0
        return out.astype(np.float32)


def ppo_update(model, optimizer, batch, cfg, generator=None):
    """Jedna faza uczenia (n_epochs po minibatchach). Zwraca statystyki diagnostyczne."""
    obs, actions, old_logp, adv_all, returns = (batch[k] for k in ("obs", "actions", "logp", "adv", "returns"))
    n = len(obs)
    stats = {"pg_loss": [], "v_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}
    for _ in range(cfg.n_epochs):
        perm = torch.randperm(n, generator=generator)
        for start in range(0, n, cfg.batch_size):
            mb = perm[start:start + cfg.batch_size]
            dist = model.dist(obs[mb])
            logp = dist.log_prob(actions[mb])
            entropy = dist.entropy()
            values = model.value(obs[mb])
            adv = adv_all[mb]
            if len(adv) > 1:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            log_ratio = logp - old_logp[mb]
            ratio = log_ratio.exp()
            pg_loss = -torch.min(adv * ratio, adv * ratio.clamp(1 - cfg.clip_range, 1 + cfg.clip_range)).mean()
            v_loss = F.mse_loss(returns[mb], values)
            ent_loss = -entropy.mean()
            loss = pg_loss + cfg.ent_coef * ent_loss + cfg.vf_coef * v_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                stats["pg_loss"].append(pg_loss.item())
                stats["v_loss"].append(v_loss.item())
                stats["entropy"].append(-ent_loss.item())
                stats["approx_kl"].append(((ratio - 1) - log_ratio).mean().item())
                stats["clip_frac"].append(((ratio - 1).abs() > cfg.clip_range).float().mean().item())
    return {k: float(np.mean(v)) for k, v in stats.items()}


def explained_variance(pred, target):
    var = np.var(target)
    return float("nan") if var == 0 else float(1 - np.var(target - pred) / var)


def make_optimizer(model, cfg):
    return torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)


def train(vec_env, obs_size, n_actions, cfg, total_steps, on_update=None, seed=0):
    """Pętla PPO. `total_steps` = decyzje łącznie we wszystkich środowiskach.

    `on_update(model, info)` wołane po każdej aktualizacji (logowanie, ewaluacja, zapis);
    może zwrócić True, aby przerwać trening.
    """
    torch.manual_seed(seed)
    model = ActorCritic(obs_size, n_actions, cfg.hidden)
    optimizer = make_optimizer(model, cfg)
    n_envs = vec_env.n_envs
    reward_norm = RewardNormalizer(n_envs, cfg.gamma) if cfg.normalize_reward else None
    T = cfg.n_steps
    buf_obs = np.zeros((T, n_envs, obs_size), np.float32)
    buf_act = np.zeros((T, n_envs), np.int64)
    buf_logp = np.zeros((T, n_envs), np.float32)
    buf_rew = np.zeros((T, n_envs), np.float32)
    buf_done = np.zeros((T, n_envs), np.float32)
    buf_val = np.zeros((T, n_envs), np.float32)

    obs = vec_env.reset()
    steps, update = 0, 0
    t0 = time.time()
    while steps < total_steps:
        episodes = []
        model.eval()
        for t in range(T):
            with torch.no_grad():
                obs_t = torch.as_tensor(obs)
                dist = model.dist(obs_t)
                action = dist.sample()
                buf_logp[t] = dist.log_prob(action).numpy()
                buf_val[t] = model.value(obs_t).numpy()
            buf_obs[t] = obs
            buf_act[t] = action.numpy()
            obs, rewards, terminated, truncated, infos = vec_env.step(buf_act[t])
            dones = terminated | truncated
            if reward_norm is not None:
                rewards = reward_norm(rewards, dones)
            for i in np.flatnonzero(truncated & ~terminated):
                with torch.no_grad():
                    final_v = model.value(torch.as_tensor(infos[i]["final_obs"])).item()
                rewards[i] += cfg.gamma * final_v
            for info in infos:
                if "episode" in info:
                    episodes.append(info["episode"])
            buf_rew[t] = rewards
            buf_done[t] = dones
        steps += T * n_envs
        update += 1
        if cfg.lr_anneal:  # jak SB3: progress_remaining liczony po zebraniu rolloutu
            for g in optimizer.param_groups:
                g["lr"] = cfg.learning_rate * max(1.0 - steps / total_steps, 0.0)

        with torch.no_grad():
            last_values = model.value(torch.as_tensor(obs)).numpy()
        adv, returns = compute_gae(buf_rew, buf_val, buf_done, last_values, cfg.gamma, cfg.gae_lambda)
        batch = {
            "obs": torch.as_tensor(buf_obs.reshape(-1, obs_size)),
            "actions": torch.as_tensor(buf_act.reshape(-1)),
            "logp": torch.as_tensor(buf_logp.reshape(-1)),
            "adv": torch.as_tensor(adv.reshape(-1)),
            "returns": torch.as_tensor(returns.reshape(-1)),
        }
        model.train()
        rollout_threads = torch.get_num_threads()
        torch.set_num_threads(max(rollout_threads, UPDATE_THREADS))
        stats = ppo_update(model, optimizer, batch, cfg)
        torch.set_num_threads(rollout_threads)
        stats.update(
            update=update,
            steps=steps,
            lr=optimizer.param_groups[0]["lr"],
            explained_var=explained_variance(buf_val.reshape(-1), returns.reshape(-1)),
            elapsed=time.time() - t0,
            sps=steps / (time.time() - t0),
        )
        if on_update is not None and on_update(model, {"stats": stats, "episodes": episodes}):
            break
    return model


def save_checkpoint(path, model, obs_size, n_actions, cfg, extra=None):
    torch.save(
        {"model": model.state_dict(), "obs_size": obs_size, "n_actions": n_actions,
         "hidden": tuple(cfg.hidden), "config": cfg.to_dict(), "extra": extra or {}},
        path,
    )


def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = ActorCritic(ckpt["obs_size"], ckpt["n_actions"], tuple(ckpt["hidden"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def load_policy(path):
    """Checkpoint -> deterministyczna polityka `policy(obs, env) -> akcja` (argmax)."""
    model = load_model(path)

    def policy(obs, env=None):
        with torch.no_grad():
            return int(model.actor(torch.as_tensor(obs, dtype=torch.float32)).argmax().item())

    return policy

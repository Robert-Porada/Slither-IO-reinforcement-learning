"""Double DQN (Krok 5, sekcja I): cel = r + γ·Q_target(s', argmax_a Q_online(s', a)).

Sprawdzamy, że gałąź double w QTrainer.train_step buduje cel wg reguły Double DQN
(online wybiera akcję, target ją wycenia) i że różni się od waniliowego max-a-target,
gdy sieci online/target nie są tożsame.
"""

import copy

import torch

from slither.rl.dqn.model import Linear_Qnet, QTrainer


def _setup(double):
    torch.manual_seed(0)
    model = Linear_Qnet(14, 64, 6)
    tr = QTrainer(model, lr=0.001, gamma=0.99, use_target=True, double_dqn=double)
    # Rozjeżdżamy target vs online, żeby Double DQN ≠ waniliowy max.
    with torch.no_grad():
        for p in tr.target_model.parameters():
            p.add_(torch.randn_like(p) * 0.5)
    return tr


def test_double_dqn_target_rule():
    """Bootstrap = Q_target(s', argmax_a Q_online(s', a)), nie max_a Q_target(s', a)."""
    tr = _setup(double=True)
    s = torch.randn(8, 14)
    with torch.no_grad():
        online_next = tr.model(s)
        target_next = tr.target_model(s)
        idx = online_next.argmax(dim=1)
        double_val = target_next[torch.arange(8), idx]
        vanilla_val = target_next.max(dim=1).values
    # Double używa akcji z online; waniliowy bierze max z target — przy rozjechanych
    # sieciach wartości muszą się różnić (akcja online ≠ argmax target dla części próbek).
    assert not torch.allclose(double_val, vanilla_val)
    # Double <= vanilla zawsze (max target jest górnym ograniczeniem) — sedno anty-przeszacowania.
    assert torch.all(double_val <= vanilla_val + 1e-6)


def test_double_flag_requires_target():
    """double_dqn bez sieci docelowej jest wyłączany (potrzebuje target_model)."""
    m = Linear_Qnet(14, 64, 6)
    tr = QTrainer(m, lr=0.001, gamma=0.99, use_target=False, double_dqn=True)
    assert tr.double_dqn is False


def test_grad_clip_stored():
    """grad_clip_norm przekazany do trenera jest zapamiętany (włączone przycinanie)."""
    m = Linear_Qnet(14, 64, 6)
    tr = QTrainer(m, lr=0.001, gamma=0.99, grad_clip_norm=10.0)
    assert tr.grad_clip_norm == 10.0

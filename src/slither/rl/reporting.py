"""Automatyczne raportowanie procesu uczenia i wyników (per run treningu).

Każdy run treningu produkuje samodokumentujący się katalog
`internal_docs/runs/<timestamp>/` zawierający:

- `config.json`  — pełny zrzut konfiguracji runu (źródło prawdy strony konfiguracji),
- `metrics.csv`  — surowe metryki per epizod (do późniejszego replottu / porównań),
- `report.pdf`   — jeden spójny dokument (podsumowanie, konfiguracja, krzywe, wyniki).

PDF budowany jest przez matplotlib `PdfPages` (zero dodatkowych zależności). Używamy
obiektowego API (`Figure` + `FigureCanvasAgg`) zamiast `pyplot`, żeby nie kolidować
z żywym wykresem treningu (`plot_helper` woła `plt.ion()`).

Ten moduł jest neutralny względem logiki uczenia — wyłącznie zbiera i prezentuje dane.
"""

import csv
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from slither.paths import PROJECT_ROOT, RUNS_DIR
from slither.game.config import (
    REWARD_ORB,
    REWARD_KILL,
    REWARD_DEATH,
    FPS,
    NUM_ORBS,
    NUM_OF_ENEMIES,
    WINDOW_DIMS,
)
from slither.rl.agent import MAX_MEMORY, BATCH_SIZE, LR, EPS_MAX, EPS_MIN, EXPLORATION_FRACTION
from slither.rl.environment import STATE_SIZE, ACTION_SIZE

A4_PORTRAIT = (8.27, 11.69)  # cale


# --------------------------------------------------------------------------- #
# Konfiguracja runu
# --------------------------------------------------------------------------- #
def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "n/a"


def build_run_config(agent, env, run_params: dict | None = None) -> dict:
    """Zbiera kompletny opis konfiguracji runu z obiektów agenta/środowiska.

    `run_params` to opcjonalny słownik z parametrami uruchomienia (headless, episodes,
    max_steps_per_episode) — trafia do sekcji "run", żeby raport sam się dokumentował.
    """
    model = agent.model
    sizes = model.layer_sizes()
    architecture = " → ".join(str(s) for s in sizes)

    device = str(next(model.parameters()).device)

    return {
        "algorithm": "DQN (Linear Q-Net, experience replay, ε-greedy)",
        "run": dict(run_params) if run_params else {},
        "network": {
            "architecture": architecture,
            "layer_sizes": sizes,
            "activations": "ReLU, ReLU, Linear (wyjście)",
        },
        "hyperparameters": {
            "learning_rate": LR,
            "gamma": agent.gamma,
            "batch_size": BATCH_SIZE,
            "max_memory": MAX_MEMORY,
            "optimizer": "Adam",
            "loss": "MSE",
            "epsilon_schedule": (
                f"ε: liniowo {EPS_MAX}→{EPS_MIN} przez {agent.exploration_episodes} "
                f"epizodów ({int(EXPLORATION_FRACTION * 100)}% treningu), potem {EPS_MIN}"
            ),
        },
        "rewards": {
            "orb": REWARD_ORB,
            "kill_enemy": REWARD_KILL,
            "death": REWARD_DEATH,
        },
        "game": {
            "fps": FPS,
            "num_orbs": NUM_ORBS,
            "num_enemies": NUM_OF_ENEMIES,
            "window_dims": list(WINDOW_DIMS),
            "state_size": STATE_SIZE,
            "action_size": ACTION_SIZE,
        },
        "environment": {
            "torch_version": torch.__version__,
            "device": device,
            "cuda_available": torch.cuda.is_available(),
            "git_commit": _git_commit(),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        },
    }


# --------------------------------------------------------------------------- #
# Logger metryk per epizod
# --------------------------------------------------------------------------- #
class MetricsLogger:
    FIELDS = [
        "episode",
        "score",
        "mean_score",
        "record",
        "frames",
        "epsilon",
        "mean_train_loss",
        "long_memory_loss",
        "cumulative_steps",
        "elapsed_seconds",
        "truncated",
        "death_cause",
    ]

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self._start: float | None = None

    def start(self) -> None:
        self._start = time.time()

    def log_episode(
        self,
        episode,
        score,
        mean_score,
        record,
        frames,
        epsilon,
        mean_train_loss,
        long_memory_loss,
        cumulative_steps,
        truncated=False,
        death_cause=None,
    ) -> None:
        elapsed = time.time() - self._start if self._start is not None else 0.0
        self.rows.append(
            {
                "episode": episode,
                "score": score,
                "mean_score": mean_score,
                "record": record,
                "frames": frames,
                "epsilon": epsilon,
                "mean_train_loss": mean_train_loss,
                "long_memory_loss": long_memory_loss,
                "cumulative_steps": cumulative_steps,
                "elapsed_seconds": round(elapsed, 2),
                "truncated": truncated,
                "death_cause": death_cause,
            }
        )

    def to_csv(self, path: Path) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)

    def _col(self, key):
        return [r[key] for r in self.rows]

    def summary(self) -> dict:
        if not self.rows:
            return {
                "episodes": 0,
                "record": 0,
                "final_mean_score": 0.0,
                "best_mean_score": 0.0,
                "longest_episode_frames": 0,
                "avg_episode_frames": 0.0,
                "total_steps": 0,
                "elapsed_seconds": 0.0,
                "truncated_episodes": 0,
            }
        means = self._col("mean_score")
        frames = self._col("frames")
        return {
            "episodes": len(self.rows),
            # record jest monotoniczny (running max), więc ostatni == globalny.
            "record": self.rows[-1]["record"],
            "final_mean_score": round(means[-1], 2),
            "best_mean_score": round(max(means), 2),
            "longest_episode_frames": max(frames),
            "avg_episode_frames": round(float(np.mean(frames)), 1),
            "total_steps": self.rows[-1]["cumulative_steps"],
            "elapsed_seconds": self.rows[-1]["elapsed_seconds"],
            "truncated_episodes": sum(1 for r in self.rows if r["truncated"]),
        }


# --------------------------------------------------------------------------- #
# Generowanie raportu PDF
# --------------------------------------------------------------------------- #
def new_run_dir() -> Path:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = RUNS_DIR / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _new_page() -> Figure:
    fig = Figure(figsize=A4_PORTRAIT)
    FigureCanvasAgg(fig)
    return fig


def _table(ax, title, items):
    """Renderuje tabelę klucz–wartość na danej osi (oś bez ramki)."""
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left", pad=12)
    cell_text = [[str(k), str(v)] for k, v in items]
    table = ax.table(
        cellText=cell_text,
        colLabels=["Parametr", "Wartość"],
        cellLoc="left",
        colLoc="left",
        loc="upper left",
        colWidths=[0.45, 0.55],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)
    for (row, _col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#dfe6e6")


def _page_summary(pdf, run_config, summary):
    fig = _new_page()
    env = run_config["environment"]
    fig.text(0.5, 0.95, "Raport treningu DQN — Slither.io", ha="center",
             fontsize=18, fontweight="bold")
    meta = [
        f"Run:            {env['timestamp']}",
        f"Commit git:     {env['git_commit']}",
        f"Algorytm:       {run_config['algorithm']}",
        f"Sieć:           {run_config['network']['architecture']}",
        f"Urządzenie:     {env['device']}  (CUDA dostępne: {env['cuda_available']})",
        f"PyTorch:        {env['torch_version']}",
    ]
    fig.text(0.08, 0.86, "\n".join(meta), va="top", fontsize=10, family="monospace")

    ax = fig.add_axes([0.08, 0.30, 0.84, 0.45])
    _table(
        ax,
        "Wyniki końcowe",
        [
            ("Liczba epizodów", summary["episodes"]),
            ("Rekord (score)", summary["record"]),
            ("Finalny mean score", summary["final_mean_score"]),
            ("Najlepszy mean score", summary["best_mean_score"]),
            ("Najdłuższy epizod (klatki)", summary["longest_episode_frames"]),
            ("Średnia długość epizodu (klatki)", summary["avg_episode_frames"]),
            ("Epizody ucięte (truncation)", summary["truncated_episodes"]),
            ("Łączna liczba kroków", summary["total_steps"]),
            ("Czas treningu (s)", summary["elapsed_seconds"]),
        ],
    )
    pdf.savefig(fig)


def _page_config(pdf, run_config):
    fig = _new_page()
    fig.text(0.5, 0.97, "Konfiguracja runu", ha="center", fontsize=15, fontweight="bold")

    run = run_config.get("run") or {}
    if run:
        ax0 = fig.add_axes([0.08, 0.80, 0.84, 0.11])
        _table(ax0, "Parametry uruchomienia", list(run.items()))

    hp = run_config["hyperparameters"]
    ax1 = fig.add_axes([0.08, 0.53, 0.84, 0.21])
    _table(ax1, "Hiperparametry", list(hp.items()))

    rewards = run_config["rewards"]
    ax2 = fig.add_axes([0.08, 0.34, 0.40, 0.14])
    _table(
        ax2,
        "Funkcja nagrody",
        [
            ("Zjedzenie orba", rewards["orb"]),
            ("Zabicie wroga", rewards["kill_enemy"]),
            ("Śmierć", rewards["death"]),
        ],
    )

    net = run_config["network"]
    ax3 = fig.add_axes([0.52, 0.34, 0.40, 0.14])
    _table(
        ax3,
        "Sieć",
        [
            ("Architektura", net["architecture"]),
            ("Aktywacje", net["activations"]),
        ],
    )

    game = run_config["game"]
    ax4 = fig.add_axes([0.08, 0.06, 0.84, 0.22])
    _table(ax4, "Stałe gry / środowiska", list(game.items()))
    pdf.savefig(fig)


def _page_curves(pdf, logger):
    fig = _new_page()
    fig.suptitle("Krzywe uczenia", fontsize=15, fontweight="bold")
    if not logger.rows:
        fig.text(0.5, 0.5, "Brak ukończonych epizodów.", ha="center", fontsize=12)
        pdf.savefig(fig)
        return

    ep = logger._col("episode")
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(hspace=0.35, wspace=0.3, top=0.90, bottom=0.08)

    ax = axes[0][0]
    ax.plot(ep, logger._col("score"), label="score", linewidth=1)
    ax.plot(ep, logger._col("mean_score"), label="mean score", linewidth=2)
    ax.set_title("Score / mean score"); ax.set_xlabel("Epizod"); ax.legend(fontsize=8)

    ax = axes[0][1]

    def loss_series(key):
        pairs = [(e, v) for e, v in zip(ep, logger._col(key)) if v is not None]
        return zip(*pairs) if pairs else ([], [])

    short_ep, short = loss_series("mean_train_loss")
    long_ep, long = loss_series("long_memory_loss")
    if short_ep:
        ax.plot(short_ep, short, label="śr. strata (short)", linewidth=1)
    if long_ep:
        ax.plot(long_ep, long, label="strata (long)", linewidth=1)
    ax.set_title("Strata treningu"); ax.set_xlabel("Epizod"); ax.legend(fontsize=8)

    ax = axes[1][0]
    ax.plot(ep, logger._col("epsilon"), color="tab:green", linewidth=1)
    ax.set_title("ε (eksploracja)"); ax.set_xlabel("Epizod")

    ax = axes[1][1]
    ax.plot(ep, logger._col("frames"), color="tab:red", linewidth=1)
    ax.set_title("Długość epizodu (klatki)"); ax.set_xlabel("Epizod")

    pdf.savefig(fig)


def _page_results(pdf, logger, summary):
    fig = _new_page()
    fig.suptitle("Wyniki", fontsize=15, fontweight="bold")
    if not logger.rows:
        fig.text(0.5, 0.5, "Brak danych.", ha="center", fontsize=12)
        pdf.savefig(fig)
        return

    ax = fig.add_axes([0.12, 0.55, 0.76, 0.32])
    ax.hist(logger._col("score"), bins=20, color="tab:blue", edgecolor="white")
    ax.set_title("Rozkład score"); ax.set_xlabel("Score"); ax.set_ylabel("Liczba epizodów")

    ax2 = fig.add_axes([0.12, 0.12, 0.76, 0.30])
    _table(
        ax2,
        "Statystyki końcowe",
        [
            ("Rekord (score)", summary["record"]),
            ("Finalny mean score", summary["final_mean_score"]),
            ("Najlepszy mean score", summary["best_mean_score"]),
            ("Średnia długość epizodu", summary["avg_episode_frames"]),
            ("Łączna liczba kroków", summary["total_steps"]),
        ],
    )
    pdf.savefig(fig)


def _page_death_causes(pdf, logger, bucket=100):
    """Skumulowany udział przyczyn śmierci w czasie: jeden słupek na `bucket` epizodów,
    wysokość zawsze 100%, segmenty kolorów = odsetek danej przyczyny w tej grupie."""
    fig = _new_page()
    fig.suptitle("Przyczyny śmierci w czasie", fontsize=15, fontweight="bold")

    rows = logger.rows
    if not any(r.get("death_cause") for r in rows):
        fig.text(0.5, 0.5, "Brak zarejestrowanych przyczyn śmierci.",
                 ha="center", fontsize=12)
        pdf.savefig(fig)
        return

    # Stały porządek stosu + kolory + polskie etykiety; nieznane przyczyny na końcu.
    order = ["wall", "starvation", "enemy", "truncated"]
    labels_pl = {"wall": "ściana", "starvation": "głód",
                 "enemy": "wróg", "truncated": "ucięty (limit)"}
    colors = {"wall": "tab:blue", "starvation": "tab:orange",
              "enemy": "tab:red", "truncated": "tab:gray"}
    extra = sorted({r["death_cause"] for r in rows
                    if r.get("death_cause") and r["death_cause"] not in order})
    causes = order + extra

    # Grupowanie po `bucket` epizodów (wiersze są w kolejności epizodów).
    centers, labels, frac = [], [], {c: [] for c in causes}
    for i in range(0, len(rows), bucket):
        chunk = rows[i:i + bucket]
        counts = {c: 0 for c in causes}
        total = 0
        for r in chunk:
            dc = r.get("death_cause")
            if dc:
                counts[dc] = counts.get(dc, 0) + 1
                total += 1
        for c in causes:
            frac[c].append(100.0 * counts[c] / total if total else 0.0)
        centers.append(i // bucket)
        labels.append(str(min(i + bucket, len(rows))))  # górna granica epizodu w grupie

    ax = fig.add_axes([0.10, 0.30, 0.80, 0.52])
    import numpy as _np
    x = _np.arange(len(centers))
    bottom = _np.zeros(len(centers))
    for c in causes:
        vals = _np.array(frac[c])
        if vals.sum() == 0:
            continue
        ax.bar(x, vals, bottom=bottom, width=0.9,
               color=colors.get(c, "tab:green"), label=labels_pl.get(c, c),
               edgecolor="white", linewidth=0.3)
        bottom += vals

    ax.set_ylim(0, 100)
    ax.set_ylabel("% śmierci w grupie")
    ax.set_xlabel(f"Epizod (grupy po {bucket})")
    ax.set_title(f"Skład przyczyn śmierci na {bucket} epizodów", fontsize=11)
    ax.set_xticks(x)
    step = max(1, len(x) // 15)  # nie zagęszczaj etykiet przy długich runach
    ax.set_xticklabels(
        [lab if k % step == 0 else "" for k, lab in enumerate(labels)],
        rotation=45, fontsize=8,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32),
              ncol=len(causes), fontsize=9, frameon=False)
    pdf.savefig(fig)


def generate_report(run_dir: Path, run_config: dict, logger: MetricsLogger) -> Path:
    """Zapisuje config.json, metrics.csv i report.pdf w katalogu runu. Zwraca ścieżkę PDF."""
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)

    logger.to_csv(run_dir / "metrics.csv")

    summary = logger.summary()
    pdf_path = run_dir / "report.pdf"
    with PdfPages(pdf_path) as pdf:
        _page_summary(pdf, run_config, summary)
        _page_config(pdf, run_config)
        _page_curves(pdf, logger)
        _page_results(pdf, logger, summary)
        _page_death_causes(pdf, logger)

    return pdf_path

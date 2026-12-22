"""Automatyczne raportowanie procesu uczenia i wyników (per run treningu).

Każdy run treningu produkuje samodokumentujący się katalog
`internal_docs/runs/<timestamp>/` zawierający:

- `config.json`  — pełny zrzut konfiguracji runu (źródło prawdy strony konfiguracji),
- `metrics.csv`  — surowe metryki per epizod (do późniejszego replottu / porównań),
- `report.pdf`   — jeden spójny dokument generowany w pełni automatycznie po runie.

PDF budowany jest przez matplotlib `PdfPages` (zero dodatkowych zależności). Używamy
obiektowego API (`Figure` + `FigureCanvasAgg`) zamiast `pyplot`, żeby nie kolidować
z żywym wykresem treningu (`plot_helper` woła `plt.ion()`).

Filozofia raportu (zob. internal_docs/PLAN_WDROZENIA_REKOMENDACJI_DQN.md, sekcja
„Protokół testowania"): na pierwszym planie metryki **diagnostyczne** — te, na których
realnie podejmuje się decyzje (faza zachłanna, delty wczesne→późne z przedziałem ufności,
IQM, trend, degradacja końcowa, rozkład akcji, max Q, korelacje demaskujące skażenie
`score` boostem). Metryki łatwe, ale mylące (surowy `score`, jego histogram, mean score)
wędrują na koniec do sekcji „Legacy".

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
from slither.rl.dqn.agent import (
    MAX_MEMORY,
    BATCH_SIZE,
    LR,
    EPS_MAX,
    EPS_MIN,
    EXPLORATION_FRACTION,
    USE_TARGET_NETWORK,
    TARGET_SYNC_EVERY,
    DOUBLE_DQN,
    GRAD_CLIP_NORM,
    TARGET_TAU,
)
from slither.rl.dqn.environment import (
    STATE_SIZE,
    ACTION_SIZE,
    ACTION_LABELS,
    STATE_MODE,
    REWARD_MODE,
    ORB_POTENTIAL_COEF,
    FRAME_STACK,
)

A4_PORTRAIT = (8.27, 11.69)  # cale
RNG_SEED = 12345  # deterministyczny bootstrap -> powtarzalny raport z tych samych danych

# Etykiety akcji pochodzą z env (jedno źródło konwencji ruch/boost). Nazwy kolumn CSV
# wyprowadzamy z etykiet: "lewo+b" -> "act_lewo_boost" (slug to już sprawa raportu).
ACTION_FIELDS = [f"act_{lbl.replace('+b', '_boost')}" for lbl in ACTION_LABELS]

# Polskie etykiety przyczyn śmierci — jedna definicja współdzielona przez strony raportu.
DEATH_LABELS_PL = {"wall": "ściana", "starvation": "głód",
                   "enemy": "wróg", "truncated": "ucięty (limit)"}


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
            "target_network": (
                f"soft τ={TARGET_TAU}" if (USE_TARGET_NETWORK and TARGET_TAU)
                else f"on (sync co {TARGET_SYNC_EVERY} kroków)" if USE_TARGET_NETWORK else "off"
            ),
            "double_dqn": DOUBLE_DQN,
            "grad_clip_norm": GRAD_CLIP_NORM,
            "target_tau": TARGET_TAU,
        },
        "rewards": {
            "reward_mode": REWARD_MODE,
            "orb_potential_coef": ORB_POTENTIAL_COEF,
            "orb": REWARD_ORB,
            "kill_enemy": REWARD_KILL,
            "death": REWARD_DEATH,
        },
        "game": {
            "fps": FPS,
            "num_orbs": NUM_ORBS,
            "num_enemies": NUM_OF_ENEMIES,
            "window_dims": list(WINDOW_DIMS),
            "state_mode": STATE_MODE,
            "frame_stack": FRAME_STACK,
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
        "mean_max_q",
        "cumulative_steps",
        "elapsed_seconds",
        "truncated",
        "death_cause",
        "orbs_eaten",
    ] + ACTION_FIELDS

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
        orbs_eaten=0,
        action_counts=None,
        mean_max_q=None,
    ) -> None:
        elapsed = time.time() - self._start if self._start is not None else 0.0
        row = {
            "episode": episode,
            "score": score,
            "mean_score": mean_score,
            "record": record,
            "frames": frames,
            "epsilon": epsilon,
            "mean_train_loss": mean_train_loss,
            "long_memory_loss": long_memory_loss,
            "mean_max_q": mean_max_q,
            "cumulative_steps": cumulative_steps,
            "elapsed_seconds": round(elapsed, 2),
            "truncated": truncated,
            "death_cause": death_cause,
            "orbs_eaten": orbs_eaten,
        }
        counts = action_counts or [0] * ACTION_SIZE
        for field, c in zip(ACTION_FIELDS, counts):
            row[field] = int(c)
        self.rows.append(row)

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
                "avg_orbs_per_episode": 0.0,
                "total_orbs_eaten": 0,
            }
        means = self._col("mean_score")
        frames = self._col("frames")
        orbs = [float(o) for o in self._col("orbs_eaten")]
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
            "avg_orbs_per_episode": round(float(np.mean(orbs)), 2),
            "total_orbs_eaten": int(sum(orbs)),
        }


# --------------------------------------------------------------------------- #
# Diagnostyka — metryki, na których realnie podejmuje się decyzje
# --------------------------------------------------------------------------- #
def _num(rows, key):
    """Kolumna jako tablica float; None -> NaN."""
    out = []
    for r in rows:
        v = r.get(key)
        out.append(float(v) if v is not None else np.nan)
    return np.array(out, dtype=float)


def _finite(a):
    a = np.asarray(a, dtype=float)
    return a[np.isfinite(a)]


def _iqm(xs):
    """Interquartile mean — średnia z przedziału 25.–75. percentyla (odporna na ogony)."""
    xs = np.sort(_finite(xs))
    if xs.size == 0:
        return float("nan")
    lo = int(np.floor(0.25 * xs.size))
    hi = int(np.ceil(0.75 * xs.size))
    mid = xs[lo:hi] if hi > lo else xs
    return float(mid.mean())


def _bootstrap_diff_ci(early, late, n_boot=2000, seed=RNG_SEED):
    """Punkt i 95% CI dla różnicy średnich (late − early) przez stratyfikowany bootstrap."""
    early = _finite(early)
    late = _finite(late)
    if early.size == 0 or late.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    point = float(late.mean() - early.mean())
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        e = rng.choice(early, size=early.size, replace=True)
        l = rng.choice(late, size=late.size, replace=True)
        diffs[b] = l.mean() - e.mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return point, float(lo), float(hi)


def _ci_verdict(lo, hi):
    """Werdykt kierunku na podstawie 95% CI różnicy wczesne→późne."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "brak danych"
    if lo > 0:
        return "rośnie (istotnie)"
    if hi < 0:
        return "spada (istotnie)"
    return "płasko / nieokreślone (CI obejmuje 0)"


def _slope(y):
    """Nachylenie prostej dopasowanej do serii (na epizod)."""
    y = np.asarray(y, dtype=float)
    m = np.isfinite(y)
    if m.sum() < 2:
        return 0.0
    x = np.arange(y.size)[m]
    return float(np.polyfit(x, y[m], 1)[0])


def _rolling(y, w):
    y = np.asarray(y, dtype=float)
    if w <= 1 or y.size < w:
        return y
    c = np.cumsum(np.insert(y, 0, 0.0))
    return (c[w:] - c[:-w]) / w


def _corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _greedy_rows(rows):
    """Epizody w fazie zachłannej (ε na podłodze EPS_MIN) — wspólny filtr."""
    return [r for r in rows
            if r.get("epsilon") is not None and r["epsilon"] <= EPS_MIN + 1e-6]


def _greedy_slice(rows):
    """Podzbiór epizodów w fazie zachłannej (ε na podłodze EPS_MIN).

    Gdy run nie zdążył wejść w fazę zachłanną (krótki), wracamy do ostatnich ~20%
    epizodów i oznaczamy to w etykiecie — żeby nie raportować pustki.
    """
    greedy = _greedy_rows(rows)
    if len(greedy) >= 5:
        return greedy, f"faza zachłanna (ε≈{EPS_MIN})"
    k = max(5, len(rows) // 5)
    return rows[-k:], "ostatnie ~20% epizodów (brak wyraźnej fazy zachłannej)"


def _death_shares(rows):
    counts = {}
    total = 0
    for r in rows:
        dc = r.get("death_cause")
        if dc:
            counts[dc] = counts.get(dc, 0) + 1
            total += 1
    return {c: counts[c] / total for c in counts} if total else {}


def compute_diagnostics(logger) -> dict:
    """Liczy zestaw metryk diagnostycznych z surowych wierszy loggera.

    Zwraca słownik gotowy do prezentacji + listę automatycznych ostrzeżeń (`warnings`).
    Działa na pojedynczym runie: delty/CI to porównanie okna wczesnego z późnym TEGO
    runu — wewnątrzbiegowa proteza protokołu A/B (między runami robi to dopiero
    porównanie wielu ziaren, zob. plan wdrożenia).
    """
    rows = logger.rows
    diag = {"warnings": []}
    if not rows:
        diag["empty"] = True
        return diag
    diag["empty"] = False

    n = len(rows)
    orbs = _num(rows, "orbs_eaten")
    frames = _num(rows, "frames")
    score = _num(rows, "score")
    qmax = _num(rows, "mean_max_q")

    # Faza zachłanna (czysta polityka) — tu mierzymy „prawdziwy" poziom agenta.
    greedy, greedy_label = _greedy_slice(rows)
    diag["greedy_label"] = greedy_label
    diag["greedy_n"] = len(greedy)
    diag["orbs_iqm_greedy"] = _iqm(_num(greedy, "orbs_eaten"))
    diag["frames_iqm_greedy"] = _iqm(_num(greedy, "frames"))
    diag["score_iqm_greedy"] = _iqm(_num(greedy, "score"))

    # Okna wczesne/późne dla delt + bootstrapowy CI (na całym runie).
    w = min(int(np.clip(n // 5, 10, 100)), max(1, n // 2))
    early = rows[:w]
    late = rows[-w:]
    diag["window"] = w
    diag["orbs_delta"] = _bootstrap_diff_ci(_num(early, "orbs_eaten"), _num(late, "orbs_eaten"))
    diag["frames_delta"] = _bootstrap_diff_ci(_num(early, "frames"), _num(late, "frames"))
    diag["orbs_verdict"] = _ci_verdict(diag["orbs_delta"][1], diag["orbs_delta"][2])
    diag["frames_verdict"] = _ci_verdict(diag["frames_delta"][1], diag["frames_delta"][2])

    # Trend (nachylenie na epizod) — wygładzony, żeby nie liczyć z szumu. `win` trafia
    # do diag, żeby strony wykresów nie liczyły go drugi raz.
    win = max(1, n // 20)
    diag["win"] = win
    diag["orbs_slope"] = _slope(_rolling(orbs, win))
    diag["frames_slope"] = _slope(_rolling(frames, win))

    # Degradacja końcowa: czy wygładzona krzywa orbów spadła względem szczytu,
    # a szczyt wypadł wyraźnie przed końcem (objaw przeszacowania Q / ruchomego celu).
    roll = _rolling(orbs, win)
    diag["degradation"] = None
    if roll.size >= 4:
        peak_i = int(np.argmax(roll))
        peak = float(roll[peak_i])
        final = float(roll[-1])
        drop = (peak - final) / peak if peak > 0 else 0.0
        if drop > 0.15 and peak_i < 0.8 * roll.size:
            diag["degradation"] = {"drop_pct": 100 * drop, "peak_at_frac": peak_i / roll.size}
            diag["warnings"].append(
                f"Możliwa degradacja końcowa: orby/epizod spadły ~{100*drop:.0f}% od szczytu "
                f"(szczyt ~{100*peak_i/roll.size:.0f}% runu). Kandydat do Double DQN / sieci docelowej."
            )

    # Rozkład akcji + kolaps argmax (udokumentowany tryb awarii: „prosto+boost").
    act_totals = np.array([float(sum(r.get(f, 0) for r in rows)) for f in ACTION_FIELDS])
    tot = act_totals.sum()
    shares = act_totals / tot if tot > 0 else np.zeros_like(act_totals)
    diag["action_shares"] = shares
    dom = int(np.argmax(shares)) if tot > 0 else 0
    diag["action_dominant"] = (ACTION_LABELS[dom], float(shares[dom]) if tot > 0 else 0.0)
    # Znormalizowana entropia rozkładu (1 = równomierny, ~0 = kolaps na jedną akcję).
    p = shares[shares > 0]
    diag["action_entropy"] = float(-(p * np.log(p)).sum() / np.log(len(ACTION_FIELDS))) if p.size else 0.0
    if tot > 0 and shares[dom] > 0.8:
        diag["warnings"].append(
            f"Kolaps polityki: akcja „{ACTION_LABELS[dom]}” stanowi {100*shares[dom]:.0f}% wyborów "
            f"(entropia {diag['action_entropy']:.2f}). Sprawdź skalę nagród / stratę."
        )

    # max Q — poziom i dryf końcowy (przeszacowanie rośnie późno). Liczone z samych
    # skończonych wartości, odporne na sporadyczne None (kroki bez bootstrapu).
    qf = _finite(qmax)
    diag["q_final"] = float(qf[-min(win, qf.size):].mean()) if qf.size else float("nan")
    diag["q_slope_late"] = _slope(qmax[int(0.7 * n):]) if qf.size else 0.0
    if qf.size and diag["q_slope_late"] > 0 and diag.get("degradation"):
        diag["warnings"].append(
            "max Q rośnie w końcówce równolegle z degradacją wyniku — typowy podpis przeszacowania."
        )

    # Korelacje demaskujące, że `score` jest skażony boostem (−1/klatkę).
    diag["corr_score_orbs"] = _corr(score, orbs)
    diag["corr_frames_orbs"] = _corr(frames, orbs)
    if np.isfinite(diag["corr_score_orbs"]) and diag["corr_score_orbs"] < 0.6:
        diag["warnings"].append(
            f"Słaba korelacja score↔orby ({diag['corr_score_orbs']:.2f}): `score` myli jako metryka "
            f"(boost go obniża). Oceniaj po orbach/epizod i przeżywalności."
        )

    # Przyczyny śmierci: główna + przesunięcie wczesne→późne.
    diag["death_overall"] = _death_shares(rows)
    diag["death_early"] = _death_shares(early)
    diag["death_late"] = _death_shares(late)
    if diag["death_overall"]:
        main = max(diag["death_overall"], key=diag["death_overall"].get)
        diag["death_main"] = (main, diag["death_overall"][main])

    # Truncation (ucięcia limitem) — wysoki odsetek bywa objawem zdegenerowanego krążenia.
    diag["truncation_rate"] = sum(1 for r in rows if r.get("truncated")) / n
    if diag["truncation_rate"] > 0.3:
        diag["warnings"].append(
            f"Wysoki odsetek epizodów uciętych limitem ({100*diag['truncation_rate']:.0f}%): "
            f"możliwe bierne krążenie zamiast gry."
        )

    return diag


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


def _table(ax, title, items, col_labels=("Parametr", "Wartość"), col_widths=(0.45, 0.55)):
    """Renderuje tabelę klucz–wartość na danej osi (oś bez ramki)."""
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left", pad=12)
    cell_text = [[str(k), str(v)] for k, v in items]
    table = ax.table(
        cellText=cell_text,
        colLabels=list(col_labels),
        cellLoc="left",
        colLoc="left",
        loc="upper left",
        colWidths=list(col_widths),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)
    for (row, _col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#dfe6e6")


def _fmt_delta(d):
    point, lo, hi = d
    if not np.isfinite(point):
        return "brak danych"
    return f"{point:+.2f}  [95% CI {lo:+.2f}, {hi:+.2f}]"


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
            ("Średnio orbów / epizod", summary["avg_orbs_per_episode"]),
            ("Epizody ucięte (truncation)", summary["truncated_episodes"]),
            ("Łączna liczba kroków", summary["total_steps"]),
            ("Czas treningu (s)", summary["elapsed_seconds"]),
        ],
    )
    pdf.savefig(fig)


def _page_diagnostics(pdf, diag):
    """Strona-nagłówek: automatyczne ostrzeżenia + tabela metryk decyzyjnych."""
    fig = _new_page()
    fig.text(0.5, 0.96, "Diagnostyka — kluczowe wskaźniki", ha="center",
             fontsize=15, fontweight="bold")
    if diag.get("empty"):
        fig.text(0.5, 0.5, "Brak ukończonych epizodów.", ha="center", fontsize=12)
        pdf.savefig(fig)
        return

    # Blok automatycznych ostrzeżeń (czytane „na pierwszy rzut oka").
    warns = diag.get("warnings", [])
    if warns:
        header = "⚠ Automatyczne ostrzeżenia:"
        body = "\n".join(f"  • {w}" for w in warns)
    else:
        header = "✓ Brak automatycznych ostrzeżeń."
        body = ""
    fig.text(0.07, 0.90, header, va="top", fontsize=11, fontweight="bold",
             color=("#b00000" if warns else "#0a7a0a"))
    if body:
        fig.text(0.07, 0.865, body, va="top", fontsize=8.5, wrap=True)

    dom_label, dom_share = diag["action_dominant"]
    death_main = diag.get("death_main")
    death_main_str = (f"{death_main[0]} ({100*death_main[1]:.0f}%)" if death_main else "—")

    items = [
        ("Faza analizy", f"{diag['greedy_label']} (n={diag['greedy_n']})"),
        ("Orby/epizod — IQM (faza zachłanna)", f"{diag['orbs_iqm_greedy']:.2f}"),
        ("Orby/epizod — Δ wczesne→późne", f"{_fmt_delta(diag['orbs_delta'])}  → {diag['orbs_verdict']}"),
        ("Przeżywalność (klatki) — IQM", f"{diag['frames_iqm_greedy']:.0f}"),
        ("Klatki — Δ wczesne→późne", f"{_fmt_delta(diag['frames_delta'])}  → {diag['frames_verdict']}"),
        ("Trend orby (nachylenie/epizod)", f"{diag['orbs_slope']:+.4f}"),
        ("Trend klatki (nachylenie/epizod)", f"{diag['frames_slope']:+.3f}"),
        ("Degradacja końcowa", "tak" if diag.get("degradation") else "nie wykryto"),
        ("Rozkład akcji — dominująca", f"{dom_label} {100*dom_share:.0f}%  (entropia {diag['action_entropy']:.2f})"),
        ("Śr. max Q (koniec)", f"{diag['q_final']:.2f}  (trend końcowy {diag['q_slope_late']:+.3f})"),
        ("Korelacja score↔orby", f"{diag['corr_score_orbs']:.2f}"),
        ("Korelacja klatki↔orby", f"{diag['corr_frames_orbs']:.2f}"),
        ("Główna przyczyna śmierci", death_main_str),
        ("Truncation rate", f"{100*diag['truncation_rate']:.0f}%"),
    ]
    ax = fig.add_axes([0.07, 0.08, 0.86, 0.70])
    _table(ax, "Metryki decyzyjne (protokół ewaluacji)", items, col_widths=(0.42, 0.58))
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


def _greedy_span(logger):
    """Zakres epizodów (od, do) fazy zachłannej do zacieniowania na wykresach, albo None."""
    greedy = _greedy_rows(logger.rows)
    if len(greedy) >= 5:
        eps = [r["episode"] for r in greedy]
        return min(eps), max(eps)
    return None


def _page_diag_curves(pdf, logger, diag):
    """Krzywe diagnostyczne: orby i klatki (surowe + wygładzone + trend), max Q, strata."""
    fig = _new_page()
    fig.suptitle("Krzywe diagnostyczne", fontsize=15, fontweight="bold")
    if not logger.rows:
        fig.text(0.5, 0.5, "Brak ukończonych epizodów.", ha="center", fontsize=12)
        pdf.savefig(fig)
        return

    ep = np.array(logger._col("episode"), dtype=float)
    n = len(ep)
    win = diag.get("win") or max(1, n // 20)  # to samo wygładzanie co w compute_diagnostics
    span = _greedy_span(logger)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(hspace=0.42, wspace=0.30, top=0.90, bottom=0.08)

    def curve(ax, key, title, color):
        y = _num(logger.rows, key)
        ax.plot(ep, y, color=color, alpha=0.25, linewidth=0.8, label="surowe")
        roll = _rolling(y, win)
        if roll.size:
            ax.plot(ep[-roll.size:], roll, color=color, linewidth=2, label=f"śr. krocząca ({win})")
        if span:
            ax.axvspan(span[0], span[1], color="green", alpha=0.07, label="faza zachłanna")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epizod")
        ax.legend(fontsize=7)

    # PIERWOTNA metryka u góry po lewej — najważniejsza.
    curve(axes[0][0], "orbs_eaten", "Orby / epizod (metryka pierwotna)", "tab:purple")
    curve(axes[0][1], "frames", "Przeżywalność — klatki / epizod", "tab:red")

    ax = axes[1][0]
    q = _num(logger.rows, "mean_max_q")
    if np.isfinite(q).any():
        ax.plot(ep, q, color="tab:brown", alpha=0.3, linewidth=0.8)
        roll = _rolling(q, win)
        if roll.size:
            ax.plot(ep[-roll.size:], roll, color="tab:brown", linewidth=2)
        ax.set_title("Śr. max Q(s',·) — kontrola przeszacowania", fontsize=11)
    else:
        ax.axis("off")
        ax.set_title("max Q — brak danych", fontsize=11)
    ax.set_xlabel("Epizod")

    ax = axes[1][1]

    def loss_series(key):
        pairs = [(e, v) for e, v in zip(ep, logger._col(key)) if v is not None]
        return zip(*pairs) if pairs else ([], [])

    short_ep, short = loss_series("mean_train_loss")
    long_ep, long = loss_series("long_memory_loss")
    if short_ep:
        ax.plot(short_ep, short, label="śr. strata (short)", linewidth=1)
    if long_ep:
        ax.plot(long_ep, long, label="strata (long)", linewidth=1, alpha=0.7)
    ax.set_title("Strata treningu (kontrola dywergencji)", fontsize=11)
    ax.set_xlabel("Epizod")
    ax.legend(fontsize=7)

    pdf.savefig(fig)


def _stacked_share_over_time(ax, rows, fields, labels, colors, value_of, bucket,
                             *, skip_zero=False):
    """Słupki skumulowane %-w-czasie: grupy po `bucket` epizodów; udział każdego pola w grupie.

    `value_of(row, field)` zwraca wkład wiersza do pola (licznik akcji albo 1 dla pasującej
    przyczyny śmierci). Normalizacja do 100% sumą pól w grupie. Ustawia oś X (górne granice
    epizodów grup) — tytuł/legendę/etykiety osi dokłada strona wołająca.
    """
    labels_x = []
    fracs = {f: [] for f in fields}
    for i in range(0, len(rows), bucket):
        chunk = rows[i:i + bucket]
        totals = {f: sum(value_of(r, f) for r in chunk) for f in fields}
        s = sum(totals.values())
        for f in fields:
            fracs[f].append(100.0 * totals[f] / s if s else 0.0)
        labels_x.append(str(min(i + bucket, len(rows))))  # górna granica epizodu w grupie
    x = np.arange(len(labels_x))
    bottom = np.zeros(len(labels_x))
    for f, lab, col in zip(fields, labels, colors):
        vals = np.array(fracs[f])
        if skip_zero and vals.sum() == 0:
            continue
        ax.bar(x, vals, bottom=bottom, width=0.9, color=col, label=lab,
               edgecolor="white", linewidth=0.3)
        bottom += vals
    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    step = max(1, len(x) // 15)  # nie zagęszczaj etykiet przy długich runach
    ax.set_xticklabels([lab if k % step == 0 else "" for k, lab in enumerate(labels_x)],
                       rotation=45, fontsize=8)


def _page_actions(pdf, logger, diag, bucket=100):
    """Rozkład wybranych akcji: udział łączny + zmiana w czasie (detekcja kolapsu argmax)."""
    fig = _new_page()
    fig.suptitle("Rozkład akcji (kolaps argmax)", fontsize=15, fontweight="bold")
    rows = logger.rows
    if not rows:
        fig.text(0.5, 0.5, "Brak danych.", ha="center", fontsize=12)
        pdf.savefig(fig)
        return

    colors = ["tab:blue", "tab:cyan", "tab:green",
              "tab:orange", "tab:red", "tab:purple"]

    # Udział łączny (bar).
    ax1 = fig.add_axes([0.10, 0.58, 0.80, 0.30])
    shares = diag.get("action_shares", np.zeros(len(ACTION_FIELDS)))
    ax1.bar(ACTION_LABELS, 100 * np.asarray(shares), color=colors, edgecolor="white")
    ax1.set_ylabel("% wszystkich kroków")
    ax1.set_title(f"Udział akcji w całym runie (entropia {diag.get('action_entropy', 0):.2f}; "
                  f"1=równomierny, 0=kolaps)", fontsize=10)

    # Zmiana w czasie (stos %).
    ax2 = fig.add_axes([0.10, 0.10, 0.80, 0.34])
    _stacked_share_over_time(ax2, rows, ACTION_FIELDS, ACTION_LABELS, colors,
                             lambda r, f: r.get(f, 0), bucket)
    ax2.set_ylabel("% akcji w grupie")
    ax2.set_xlabel(f"Epizod (grupy po {bucket})")
    ax2.set_title("Skład akcji w czasie", fontsize=10)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.38),
               ncol=len(ACTION_FIELDS), fontsize=8, frameon=False)
    pdf.savefig(fig)


def _page_deltas(pdf, logger, diag):
    """Porównanie wczesne→późne (z CI) + przesunięcie przyczyn śmierci + korelacje."""
    fig = _new_page()
    fig.suptitle("Delty wczesne→późne i zależności", fontsize=15, fontweight="bold")
    if diag.get("empty"):
        fig.text(0.5, 0.5, "Brak danych.", ha="center", fontsize=12)
        pdf.savefig(fig)
        return

    w = diag.get("window", 0)

    # Słupki delt z CI (orby, klatki) — skala znormalizowana do odczytu kierunku.
    ax = fig.add_axes([0.12, 0.62, 0.76, 0.26])
    names = ["orby/epizod", "klatki/epizod"]
    deltas = [diag["orbs_delta"], diag["frames_delta"]]
    points = [d[0] for d in deltas]
    err_lo = [d[0] - d[1] for d in deltas]
    err_hi = [d[2] - d[0] for d in deltas]
    colors_bar = ["tab:green" if (d[1] > 0) else ("tab:red" if d[2] < 0 else "tab:gray")
                  for d in deltas]
    ax.bar(names, points, yerr=[err_lo, err_hi], capsize=6, color=colors_bar,
           edgecolor="white")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"Δ (późne − wczesne), okno {w} epizodów, 95% CI bootstrap", fontsize=10)
    ax.set_ylabel("różnica średnich")

    # Przesunięcie przyczyn śmierci wczesne→późne.
    early = diag.get("death_early", {})
    late = diag.get("death_late", {})
    causes = sorted(set(early) | set(late))
    rows_tbl = [
        (DEATH_LABELS_PL.get(c, c),
         f"{100*early.get(c, 0):.0f}%",
         f"{100*late.get(c, 0):.0f}%",
         f"{100*(late.get(c, 0) - early.get(c, 0)):+.0f} pp")
        for c in causes
    ]
    ax2 = fig.add_axes([0.10, 0.30, 0.52, 0.22])
    if rows_tbl:
        _table(ax2, "Przyczyny śmierci: wczesne→późne",
               [(r[0], f"{r[1]} → {r[2]}  ({r[3]})") for r in rows_tbl],
               col_labels=("Przyczyna", "udział (Δ)"), col_widths=(0.4, 0.6))
    else:
        ax2.axis("off")

    ax3 = fig.add_axes([0.66, 0.30, 0.28, 0.22])
    _table(ax3, "Korelacje",
           [("score↔orby", f"{diag['corr_score_orbs']:.2f}"),
            ("klatki↔orby", f"{diag['corr_frames_orbs']:.2f}")],
           col_labels=("Para", "r"), col_widths=(0.6, 0.4))

    fig.text(0.10, 0.20,
             "Interpretacja: niska korelacja score↔orby potwierdza, że `score` jest skażony\n"
             "boostem (−1/klatkę) i nie powinien być metryką oceny — stąd metryka pierwotna to\n"
             "orby/epizod, a przeżywalność (klatki) jest metryką stabilności.",
             va="top", fontsize=8.5)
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

    # Stały porządek stosu + kolory; nieznane przyczyny na końcu.
    order = ["wall", "starvation", "enemy", "truncated"]
    colors = {"wall": "tab:blue", "starvation": "tab:orange",
              "enemy": "tab:red", "truncated": "tab:gray"}
    extra = sorted({r["death_cause"] for r in rows
                    if r.get("death_cause") and r["death_cause"] not in order})
    causes = order + extra

    ax = fig.add_axes([0.10, 0.30, 0.80, 0.52])
    _stacked_share_over_time(
        ax, rows, causes,
        [DEATH_LABELS_PL.get(c, c) for c in causes],
        [colors.get(c, "tab:green") for c in causes],
        lambda r, c: 1 if r.get("death_cause") == c else 0,
        bucket, skip_zero=True,
    )
    ax.set_ylabel("% śmierci w grupie")
    ax.set_xlabel(f"Epizod (grupy po {bucket})")
    ax.set_title(f"Skład przyczyn śmierci na {bucket} epizodów", fontsize=11)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32),
              ncol=len(causes), fontsize=9, frameon=False)
    pdf.savefig(fig)


def _page_legacy(pdf, logger, summary):
    """Metryki łatwe, ale mało użyteczne / mylące — celowo na końcu raportu.

    `score` jest skażony boostem (−1/klatkę), więc jego krzywa, mean score i histogram
    nie nadają się na metrykę oceny (zob. korelacje na stronie delt). Trzymane dla
    ciągłości z wcześniejszymi raportami i jako materiał pomocniczy.
    """
    fig = _new_page()
    fig.suptitle("Legacy — metryki pomocnicze (score: mylące, patrz korelacje)",
                 fontsize=13, fontweight="bold")
    if not logger.rows:
        fig.text(0.5, 0.5, "Brak danych.", ha="center", fontsize=12)
        pdf.savefig(fig)
        return

    ep = logger._col("episode")

    ax = fig.add_axes([0.10, 0.55, 0.80, 0.32])
    ax.plot(ep, logger._col("score"), label="score", linewidth=1, alpha=0.5)
    ax.plot(ep, logger._col("mean_score"), label="mean score", linewidth=2)
    ax.set_title("Score / mean score (skażone boostem)", fontsize=10)
    ax.set_xlabel("Epizod")
    ax.legend(fontsize=8)

    ax2 = fig.add_axes([0.10, 0.10, 0.52, 0.32])
    ax2.hist(logger._col("score"), bins=20, color="tab:blue", edgecolor="white")
    ax2.set_title("Rozkład score", fontsize=10)
    ax2.set_xlabel("Score")
    ax2.set_ylabel("Liczba epizodów")

    ax3 = fig.add_axes([0.66, 0.10, 0.26, 0.32])
    _table(
        ax3,
        "Wartości",
        [
            ("Rekord", summary["record"]),
            ("Finalny mean", summary["final_mean_score"]),
            ("Najlepszy mean", summary["best_mean_score"]),
        ],
        col_widths=(0.6, 0.4),
    )
    pdf.savefig(fig)


def generate_report(run_dir: Path, run_config: dict, logger: MetricsLogger) -> Path:
    """Zapisuje config.json, metrics.csv i report.pdf w katalogu runu. Zwraca ścieżkę PDF.

    Wołane automatycznie na końcu treningu (`scripts/dqn/train.py`, blok finally), więc
    raport powstaje po każdym runie bez żadnego ręcznego generowania wykresów.
    """
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)

    logger.to_csv(run_dir / "metrics.csv")

    summary = logger.summary()
    diag = compute_diagnostics(logger)
    pdf_path = run_dir / "report.pdf"
    with PdfPages(pdf_path) as pdf:
        _page_summary(pdf, run_config, summary)
        _page_diagnostics(pdf, diag)            # nowy nagłówek diagnostyczny
        _page_config(pdf, run_config)
        _page_diag_curves(pdf, logger, diag)    # orby/klatki/maxQ/strata + faza zachłanna
        _page_actions(pdf, logger, diag)        # rozkład akcji / kolaps argmax
        _page_deltas(pdf, logger, diag)         # delty z CI + przyczyny śmierci + korelacje
        _page_death_causes(pdf, logger)
        _page_legacy(pdf, logger, summary)      # score & spółka — na końcu

    return pdf_path

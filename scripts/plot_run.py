"""Wykresy z runu PPO: python scripts/plot_run.py internal_docs/experiments/runs/E2 [inne runy...]

Zapisuje <run>/curves.png (dla jednego runu) albo porównanie do pierwszego katalogu.
Linie poziome = punkty odniesienia z E0 (greedy, potential; protokół k=4).
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASELINES = {"greedy": 63.5, "potential": 200.3}


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def col(rows, key):
    out = []
    for r in rows:
        try:
            out.append(float(r[key]))
        except (ValueError, TypeError, KeyError):
            out.append(np.nan)
    return np.array(out)


def smooth(x, k=10):
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    for i in range(len(x)):
        w = x[max(0, i - k + 1): i + 1]
        w = w[~np.isnan(w)]
        out[i] = w.mean() if len(w) else np.nan
    return out


def main():
    runs = [Path(p) for p in sys.argv[1:]]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    ax_orbs, ax_val, ax_death, ax_kills, ax_ent, ax_ev = axes.ravel()
    for run in runs:
        tr = read_csv(run / "train_log.csv")
        fr = col(tr, "frames") / 1e6
        ax_orbs.plot(fr, smooth(col(tr, "ep_orbs")), label=run.name)
        ax_kills.plot(fr, smooth(col(tr, "ep_kills")), label=run.name)
        ax_ent.plot(fr, col(tr, "entropy"), label=f"{run.name} H")
        ax_ev.plot(fr, col(tr, "explained_var"), label=f"{run.name} EV")
        if len(runs) == 1:
            for key, c in [("death_starvation", "tab:orange"), ("death_wall", "tab:gray"),
                           ("death_enemy", "tab:red"), ("truncated", "tab:green")]:
                ax_death.plot(fr, smooth(col(tr, key)), label=key, color=c)
        else:
            ax_death.plot(fr, smooth(col(tr, "truncated")), label=f"{run.name} przeżycie")
        ev_path = run / "eval_log.csv"
        if ev_path.exists() and ev_path.stat().st_size:
            ev = read_csv(ev_path)
            if ev:
                efr = col(ev, "frames") / 1e6
                ax_val.errorbar(efr, col(ev, "orbs_mean"),
                                yerr=[col(ev, "orbs_mean") - col(ev, "orbs_lo"), col(ev, "orbs_hi") - col(ev, "orbs_mean")],
                                marker="o", capsize=3, label=run.name)
    for ax in (ax_orbs, ax_val):
        for name, v in BASELINES.items():
            ax.axhline(v, ls="--", lw=1, color="gray")
            ax.text(0, v, f" {name}", va="bottom", fontsize=8, color="gray")
    titles = ["orby/ep (trening, stochastycznie)", "walidacja: orby/ep (deterministycznie, 95% CI)",
              "koniec epizodu (udział)", "kills/ep (trening)", "entropia polityki", "explained variance"]
    for ax, t in zip(axes.ravel(), titles):
        ax.set_title(t)
        ax.set_xlabel("klatki gry [M]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = runs[0] / ("curves.png" if len(runs) == 1 else "compare.png")
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()

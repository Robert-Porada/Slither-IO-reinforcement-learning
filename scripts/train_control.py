"""Pauza / wznowienie trwającego treningu (zwalnia CPU, pamięć zostaje zajęta).

Zawiesza na poziomie systemu proces `train_ppo.py` i wszystkie jego procesy potomne
(workery środowisk, pula ewaluacji). Działa też dla runów uruchomionych wcześniej —
nie wymaga wsparcia w kodzie treningu. Po wznowieniu trening idzie dalej dokładnie
od miejsca zatrzymania (czas pauzy wlicza się tylko do `elapsed` w logach).

    python scripts/train_control.py status
    python scripts/train_control.py pause  [--run-id E5]
    python scripts/train_control.py resume [--run-id E5]
"""

import argparse
import sys
import time

import psutil


def find_trainings(run_id=None):
    """Procesy główne treningu (cmdline zawiera train_ppo.py, opcjonalnie --run-id X)."""
    found = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        cmd = p.info["cmdline"] or []
        if not any(c.endswith("train_ppo.py") for c in cmd):
            continue
        if run_id is not None:
            try:
                if cmd[cmd.index("--run-id") + 1] != run_id:
                    continue
            except (ValueError, IndexError):
                continue
        found.append(p)
    return found


def run_label(p):
    cmd = p.cmdline()
    return cmd[cmd.index("--run-id") + 1] if "--run-id" in cmd else "?"


def tree(p):
    try:
        return p.children(recursive=True)
    except psutil.NoSuchProcess:
        return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["status", "pause", "resume"])
    ap.add_argument("--run-id", help="który run (domyślnie: wszystkie trwające treningi)")
    args = ap.parse_args()

    mains = find_trainings(args.run_id)
    if not mains:
        sys.exit("Nie znaleziono trwającego treningu (train_ppo.py).")
    for p in mains:
        children = tree(p)
        label = f"run {run_label(p)} (PID {p.pid}, procesów potomnych: {len(children)})"
        if args.action == "status":
            procs = [p] + children
            for c in procs:
                c.cpu_percent(interval=None)  # pierwsze wywołanie = punkt odniesienia
            time.sleep(1.0)
            cpu = sum(c.cpu_percent(interval=None) for c in procs if c.is_running())
            state = "WSTRZYMANY (~0% CPU)" if cpu < 5 else f"działa ({cpu:.0f}% CPU)"
            print(f"{label}: {state}")
        elif args.action == "pause":
            # Najpierw proces główny (żeby nie wysłał nowych zadań), potem workery.
            p.suspend()
            for c in children:
                c.suspend()
            print(f"Wstrzymano {label}. Wznów: python scripts/train_control.py resume --run-id {run_label(p)}")
        else:
            # Odwrotna kolejność: workery, potem proces główny.
            for c in children:
                c.resume()
            p.resume()
            print(f"Wznowiono {label}.")


if __name__ == "__main__":
    main()

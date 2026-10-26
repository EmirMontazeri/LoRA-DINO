"""Old run vs its protocol-2 rerun, for every run in the queue plan.

Masks no GPU, trains nothing -- reads results.json only.

A rerun is *seed-matched* when it trained on exactly its source's recorded
config: same seed and same --eval-every (eval cadence changes the RNG stream,
so a different cadence is a valid but different random draw).  For a
seed-matched pair the training is identical and only scoring changed, so

    new final - old final  ~  +0.07   (LoveDA: ~2.4% double-counted edge
                                       pixels removed; measured +0.06/+0.07)

Pairs outside SHIFT_OK are flagged: either the training did change, or the
source run was not what the plan assumed it was.

    uv run python scripts/compare_p2.py
    uv run python scripts/compare_p2.py --plan-only      # before any rerun
"""
import argparse
import json
from pathlib import Path

from make_p2_queue import plan

SHIFT_OK = (-0.05, 0.20)


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--plan-only", action="store_true",
                    help="only show each source's recorded batch / eval_every / final")
    a = ap.parse_args()
    runs = Path(a.runs)

    print(f"{'group':<18} {'source':<20} {'batch':>5} {'ee':>3} {'old':>7} "
          f"{'new':>7} {'diff':>7}  note")
    flagged = 0
    for g, src, name, over in plan():
        s = load(runs / src / "results.json")
        if s is None:
            print(f"{g:<18} {src:<20}  MISSING SOURCE")
            flagged += 1
            continue
        sa = s["args"]
        old = s.get("final_miou")
        line = (f"{g:<18} {src:<20} {sa.get('batch', '?'):>5} "
                f"{sa.get('eval_every', '?'):>3} {old:>7.2f}")
        if a.plan_only:
            print(line)
            continue

        n = load(runs / f"p2_{name}" / "results.json")
        if n is None:
            print(line + "       —        —  not run yet")
            continue
        na = n["args"]
        new = n["final_miou"]
        matched = ("seed" not in over
                   and na.get("seed") == sa.get("seed")
                   and na.get("eval_every") == sa.get("eval_every", 1)
                   and na.get("batch") == sa.get("batch"))
        d = new - old
        if matched:
            ok = SHIFT_OK[0] <= d <= SHIFT_OK[1]
            note = "seed-matched" + ("" if ok else "   <-- FLAG")
            flagged += not ok
        else:
            note = "new draw (seed / eval cadence differs)"
        print(line + f" {new:>7.2f} {d:>+7.2f}  {note}")

    print(f"\n{flagged} flagged")


if __name__ == "__main__":
    main()
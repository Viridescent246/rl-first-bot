"""Summarize training_log.txt as a table: one row per chunk of training steps.

Usage (venv active, in the rl-bot folder):
    python summarize_log.py                  # newest run (e.g. bot-v3), 5M-step rows
    python summarize_log.py --bucket 1       # 1M-step rows (good for the first few million)
    python summarize_log.py --all            # every run in the log, oldest first

It reads the UTF-16 file that Tee-Object writes, so there is no need to convert it first.
A new "run" starts wherever Cumulative Timesteps drops (a fresh start like v3 begins at 0 again).
"""
import argparse
import re

PATTERNS = {
    "entropy": r"Policy Entropy: ([\d.]+)",
    "clip": r"SB3 Clip Fraction: ([\d.]+)",
    "steps/s": r"Overall Steps per Second: ([\d,.]+)",
    "hits/min": r"hits per game minute: ([\d.]+)",
    "speed": r"avg ball speed after hit: (\d+)",
    "on tgt %": r"on target: ([\d.]+)%",
    "power/min": r"powershots per game minute: ([\d.]+)",
    "saves/min": r"saves per game minute: ([\d.]+)",
    "lineup deg": r"line-up angle (\d+) deg",
    "car spd": r"car speed (\d+) uu/s",
    "flip %": r"mid-flip ([\d.]+)%",
    "boost": r"mid-flip [\d.]+% \| boost (\d+)",
    "b collect": r"collected (\d+) \|",
    "b used": r"\| used (\d+) \(",
    "b waste%": r"\(wasted (\d+)%\)",
    "big pads": r"pads big ([\d.]+)",
    "sm pads": r"small ([\d.]+) \|",
    "empty %": r"empty tank (\d+)%",
    "air hit %": r"air hits ([\d.]+)% of hits",
    "hit height": r"ball height at hit (\d+) uu",
    "high/min": r"high balls per game minute ([\d.]+)",
    "air taken%": r"taken in the air ([\d.]+)%",
    "launch deg": r"shot height: launch angle ([-\d.]+) deg",
    "lifted %": r"lifted \(>\d+ deg\) ([\d.]+)% of shots",
    "air shot%": r"on-target arriving in the air ([\d.]+)%",
    "fast hit%": r"fast hits \(car >= \d+ uu/s\): ([\d.]+)% of hits",
    "fast flip%": r"fast flips ([\d.]+)% of them",
    "chips/min": r"chips: chances [\d.]+ per car-minute \| chips ([\d.]+) per car-minute",
    "chip %": r"chips [\d.]+ per car-minute \(([\d.]+)% of chances\)",
    "shot rw": r"^Shot\s+([\d.]+)",
    "ptouch rw": r"^Power touch\s+([\d.]+)",
}


def read_text(path):
    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def parse_runs(text):
    runs, rows, cur, last_ts = [], [], {}, -1
    for line in text.splitlines():
        for key, pattern in PATTERNS.items():
            m = re.search(pattern, line)
            if m:
                cur[key] = float(m.group(1).replace(",", ""))
        m = re.search(r"Cumulative Timesteps: ([\d,]+)", line)
        if m:
            ts = int(m.group(1).replace(",", ""))
            if ts < last_ts and rows:        # steps went down -> a fresh run started
                runs.append(rows)
                rows = []
            cur["ts"] = ts
            rows.append(cur)
            cur, last_ts = {}, ts
    if rows:
        runs.append(rows)
    return runs


def print_run(rows, bucket_m):
    bucket = int(bucket_m * 1_000_000)
    groups = {}
    for r in rows:
        groups.setdefault(r["ts"] // bucket, []).append(r)
    cols = list(PATTERNS)
    print(f"{'steps (M)':<12}" + "".join(f"{c:>11}" for c in cols))
    for g in sorted(groups):
        cells = []
        for c in cols:
            vals = [r[c] for r in groups[g] if c in r]
            cells.append(f"{sum(vals) / len(vals):>11.4g}" if vals else f"{'-':>11}")
        label = f"{g * bucket_m:g}-{(g + 1) * bucket_m:g}"
        print(f"{label:<12}" + "".join(cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="training_log.txt")
    parser.add_argument("--bucket", type=float, default=5, help="million steps per row")
    parser.add_argument("--all", action="store_true", help="show every run, not just the newest")
    args = parser.parse_args()

    runs = parse_runs(read_text(args.log))
    if not runs:
        print("No iteration reports found yet.")
    for i, rows in enumerate(runs if args.all else runs[-1:]):
        print(f"\n=== run {i + 1 if args.all else len(runs)} of {len(runs)}: "
              f"{rows[0]['ts']:,} -> {rows[-1]['ts']:,} steps ===")
        print_run(rows, args.bucket)

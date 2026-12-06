"""Step 11: data-quality check of every Cornell recording (giver's arm, reach phase).

usage:  python data_quality.py ["data/Bimanual Handovers Dataset"] [--side R] [--results results_all]

For every recording it reports:
  phase counts, number of reach rows,
  % of reach rows with missing shoulder / elbow / wrist / hand rotation / shoulder bones,
  longest gap of missing arm data (frames and seconds),
  a status:  OK, WARN (gaps the filter has to bridge, > 0.1 s), or EXCLUDE (with the reason).
If <results>/all_recordings.csv exists (from analyze_all.py) it joins the swivel range, so
you can see whether extreme swivel values come from recordings with gaps.
Writes <results>/data_quality.csv and prints a summary and the problem files.
Needs cornell.py in the same folder.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import cornell

MAX_BRIDGE_S = 0.1          # the alpha-beta filter extrapolates at most this long, then holds


def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def check(f, side):
    info = cornell.parse_name(f)
    row = dict(pair=f.parent.parent.name, file=f.name, giver=f"P{info['giver']}")
    try:
        rec = cornell.load(f, "giver", side)
    except Exception as e:
        return {**row, "status": "EXCLUDE", "reason": f"cannot load: {type(e).__name__}: {e}"}
    phases, counts = np.unique(rec.phase, return_counts=True)
    row["phases"] = ", ".join(f"{p} {c}" for p, c in zip(phases, counts))
    sl = cornell.segment(rec, "reach")
    n = sl.stop - sl.start
    row["reach_rows"] = n
    if n == 0:
        return {**row, "status": "EXCLUDE", "reason": "no 'reach' rows"}
    miss = {}
    for name, arr in (("shoulder", rec.pS), ("elbow", rec.pE), ("wrist", rec.pW),
                      ("hand_rot", rec.Rh), ("RShoulder_bone", rec.pRS), ("LShoulder_bone", rec.pLS)):
        m = np.isnan(arr[sl]).reshape(n, -1).any(1)
        miss[name] = m
        row[f"miss_{name}_%"] = round(100 * m.mean(), 1)
    arm = miss["shoulder"] | miss["elbow"] | miss["wrist"] | miss["hand_rot"]
    dt = float(np.median(np.diff(rec.t))) if len(rec.t) > 1 else 1 / 120
    gap = longest_run(arm)
    row["arm_missing_%"] = round(100 * arm.mean(), 1)
    row["longest_gap_frames"] = gap
    row["longest_gap_s"] = round(gap * dt, 3)

    full = [k for k in ("shoulder", "elbow", "wrist", "hand_rot") if miss[k].all()]
    if full:
        row.update(status="EXCLUDE", reason="missing in every reach row: " + ", ".join(full))
    elif miss["RShoulder_bone"].all() and miss["LShoulder_bone"].all():
        row.update(status="EXCLUDE", reason="both shoulder bones missing (no facing direction)")
    elif gap * dt > MAX_BRIDGE_S:
        row.update(status="WARN", reason=f"gap of {gap * dt:.2f} s (filter holds last value)")
    elif arm.any():
        row.update(status="OK", reason="short gaps only (bridged by filter)")
    else:
        row.update(status="OK", reason="")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="data/Bimanual Handovers Dataset")
    ap.add_argument("--side", default="R")
    ap.add_argument("--results", default="results_all")
    a = ap.parse_args()
    files = sorted(Path(a.root).glob("P*_P*/OptiTrack_Global_Frame/P*_P*_*.csv"))
    if not files:
        raise SystemExit(f"no recordings under {a.root}")
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    rows = []
    for i, f in enumerate(files, 1):
        rows.append(check(f, a.side))
        if i % 60 == 0 or i == len(files):
            print(f"  checked {i}/{len(files)}")
    q = pd.DataFrame(rows)

    res = Path(a.results) / "all_recordings.csv"
    if res.exists():
        r = pd.read_csv(res)
        r = r[(r["mode"] == "rel") & (r.error.fillna("") == "")][["file", "swivel_range_deg"]]
        q = q.merge(r, on="file", how="left")

    out = Path(a.results)
    out.mkdir(parents=True, exist_ok=True)
    q.to_csv(out / "data_quality.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    print(f"\n{len(q)} recordings:  " + ",  ".join(f"{k} {v}" for k, v in q.status.value_counts().items()))
    ex = q[q.status == "EXCLUDE"]
    if len(ex):
        print("\nEXCLUDE:")
        print(ex[["file", "reason"]].to_string(index=False))
        print("\nexclusion reasons:")
        print(ex.reason.str.replace(r": .*", "", regex=True).value_counts().to_string())
    wa = q[q.status == "WARN"].sort_values("longest_gap_s", ascending=False)
    cols = ["file", "arm_missing_%", "longest_gap_s"] + (["swivel_range_deg"] if "swivel_range_deg" in q else [])
    if len(wa):
        print(f"\nWARN ({len(wa)} recordings with gaps longer than {MAX_BRIDGE_S} s):")
        print(wa[cols].to_string(index=False))
    if "swivel_range_deg" in q:
        top = q.dropna(subset=["swivel_range_deg"]).nlargest(10, "swivel_range_deg")
        print("\n10 largest swivel ranges and their data quality:")
        print(top[cols + ["status"]].to_string(index=False))
        ok = q[q.status == "OK"].swivel_range_deg.dropna()
        bad = q[q.status == "WARN"].swivel_range_deg.dropna()
        if len(bad):
            print(f"\nswivel range median: OK recordings {ok.median():.1f}°, "
                  f"WARN recordings {bad.median():.1f}°")
    print(f"\nsaved: {(out / 'data_quality.csv').resolve()}")


if __name__ == "__main__":
    main()

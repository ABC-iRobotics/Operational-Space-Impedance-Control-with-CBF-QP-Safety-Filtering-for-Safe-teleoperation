"""Step 10: map ALL Cornell recordings and check whether the amount of data is enough.

usage:  python analyze_all.py ["data/Bimanual Handovers Dataset"] [--urdf fr3_hand.urdf]
                              [--phase reach] [--out results_all] [--force] [--clean]
        --clean  keep only recordings marked OK by data_quality.py

1. Maps every recording of every pair in both modes (rel = shoulder-relative, abs = absolute)
   and stores one row per recording+mode in <out>/all_recordings.csv
   (reused on the next run; --force recomputes).
2. Summarises per person (giver), because recordings of one person are not independent.
3. Population estimates with 95% confidence intervals by bootstrapping over PEOPLE.
4. Convergence: how each estimate changes as people are added (random orders).
   If the curve is flat at the right end, more people would hardly change the number.
Outputs: estimates.csv, per_person.csv, convergence.png, per_person.png in <out>.
Needs cornell.py, map_arm.py, batch_map.py in the same folder.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import batch_map
import cornell

RNG = np.random.default_rng(0)

# name -> (description, function of a DataFrame with rows of ONE mode, mode)
METRICS = {
    "out_of_reach_rel_%": ("reaches out of FR3 reach, shoulder-relative [%]",
                           lambda d: 100 * d.out_of_reach.mean(), "rel"),
    "out_of_reach_abs_%": ("reaches out of FR3 reach, absolute [%]",
                           lambda d: 100 * d.out_of_reach.mean(), "abs"),
    "torso_move_median_m": ("torso (shoulder) movement during reach, median [m]",
                            lambda d: d.torso_move_m.median(), "rel"),
    "tcp_move_median_m": ("robot TCP movement, median [m]",
                          lambda d: d.tcp_move_m.median(), "rel"),
    "swivel_range_median_deg": ("swivel range, median [deg]",
                                lambda d: d.swivel_range_deg.median(), "rel"),
    "swivel_range_p95_deg": ("swivel range, 95th percentile [deg]",
                             lambda d: d.swivel_range_deg.quantile(0.95), "rel"),
    "robot_swivel_median_deg": ("robot swivel range (psi_d), median [deg]",
                                lambda d: d.robot_swivel_range_deg.median(), "rel"),
    "robot_swivel_p95_deg": ("robot swivel range (psi_d), 95th percentile [deg]",
                             lambda d: d.robot_swivel_range_deg.quantile(0.95), "rel"),
    "gated_recordings_%": ("recordings where gating reduces the swivel [%]",
                           lambda d: 100 * (d.gated_frac > 0).mean(), "rel"),
    "peak_speed_p95_mps": ("peak reference speed, 95th percentile [m/s]",
                           lambda d: d.peak_speed_mps.quantile(0.95), "rel"),
}


def map_everything(root, urdf, phase, cache, force):
    if cache.exists() and not force:
        print(f"using cached results {cache} (use --force to recompute)")
        return pd.read_csv(cache)
    files = sorted(Path(root).glob("P*_P*/OptiTrack_Global_Frame/P*_P*_*.csv"))
    if not files:
        raise SystemExit(f"no recordings under {root}")
    rows = []
    for n, f in enumerate(files, 1):
        info = cornell.parse_name(f)
        for mode in ("rel", "abs"):
            base = dict(pair=f.parent.parent.name, file=f.name, giver=f"P{info['giver']}",
                        kind=info["kind"], object=info["obj"], mode=mode)
            try:
                rows.append({**base, **batch_map.metrics(f, urdf, phase, mode == "abs"), "error": ""})
            except Exception as e:
                rows.append({**base, "error": f"{type(e).__name__}: {e}"})
        if n % 10 == 0 or n == len(files):
            print(f"  mapped {n}/{len(files)}")
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


def estimate(df, people, fn, mode):
    d = df[(df["mode"] == mode) & df.giver.isin(people)]
    return fn(d) if len(d) else np.nan


def _index(df, people, mode):
    """Rows of one mode plus, per person, the row positions (fast resampling with iloc)."""
    d = df[df["mode"] == mode].reset_index(drop=True)
    return d, {p: np.flatnonzero(d.giver.to_numpy() == p) for p in people}


def bootstrap(df, people, fn, mode, n=2000):
    """Resample PEOPLE with replacement (all recordings of a drawn person come along)."""
    d, by = _index(df, people, mode)
    vals = []
    for _ in range(n):
        pick = RNG.choice(people, len(people), replace=True)
        vals.append(fn(d.iloc[np.concatenate([by[p] for p in pick])]))
    return np.percentile(vals, [2.5, 97.5])


def convergence(df, people, fn, mode, n_orders=200):
    """Estimate after k people, for random orders of the people. Returns (k, 5%, 50%, 95%)."""
    d, by = _index(df, people, mode)
    curves = np.full((n_orders, len(people)), np.nan)
    for i in range(n_orders):
        order = RNG.permutation(people)
        idx = np.concatenate([by[p] for p in order])
        ends = np.cumsum([len(by[p]) for p in order])
        for k, e in enumerate(ends):
            curves[i, k] = fn(d.iloc[idx[:e]])
    q = np.nanpercentile(curves, [5, 50, 95], axis=0)
    return np.arange(1, len(people) + 1), q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="data/Bimanual Handovers Dataset")
    ap.add_argument("--urdf", default="fr3_hand.urdf")
    ap.add_argument("--phase", default="reach")
    ap.add_argument("--out", default="results_all")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--clean", action="store_true",
                    help="use only recordings with status OK in <out>/data_quality.csv")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = map_everything(a.root, a.urdf, a.phase, out / "all_recordings.csv", a.force)
    if "robot_swivel_range_deg" not in df:
        raise SystemExit("cached results are from an older version: rerun with --force")
    errs = df[df.error.fillna("") != ""]
    df = df[df.error.fillna("") == ""]
    if a.clean:
        qf = out / "data_quality.csv"
        if not qf.exists():
            raise SystemExit(f"{qf} not found: run data_quality.py first")
        q = pd.read_csv(qf)
        ok = set(q.query("status == 'OK'").file)
        df = df[df.file.isin(ok)]
        errs = errs[errs.file.isin(ok)]          # failures among OK files would be a real bug
        print(f"--clean: using {df.file.nunique()} OK recordings, leaving out "
              + ", ".join(f"{n} {s}" for s, n in q.status.value_counts().items() if s != "OK"))
    people = sorted(df.giver.unique())
    print(f"\n{df.file.nunique()} recordings, {df.pair.nunique()} pairs, {len(people)} people as giver"
          f"{f', {len(errs)} failed runs' if len(errs) else ''}")

    # ---- per person ----
    rel, ab = df[df["mode"] == "rel"], df[df["mode"] == "abs"]
    pp = rel.groupby("giver").agg(recordings=("file", "count"),
                                  torso_move_m=("torso_move_m", "median"),
                                  tcp_move_m=("tcp_move_m", "median"),
                                  swivel_range_deg=("swivel_range_deg", "median"),
                                  swivel_max_deg=("swivel_range_deg", "max"),
                                  robot_swivel_deg=("robot_swivel_range_deg", "median"),
                                  robot_swivel_max_deg=("robot_swivel_range_deg", "max"),
                                  gated_recordings=("gated_frac", lambda x: (x > 0).mean()),
                                  out_of_reach_rel=("out_of_reach", "mean"))
    pp["out_of_reach_abs"] = ab.groupby("giver").out_of_reach.mean()
    pp.round(3).to_csv(out / ("per_person_clean.csv" if a.clean else "per_person.csv"))
    pd.set_option("display.width", 200)
    print("\nPer person (as giver), shoulder-relative unless noted:")
    print(pp.round(3).to_string())

    # ---- estimates with CIs and convergence ----
    est_rows, conv = [], {}
    for key, (desc, fn, mode) in METRICS.items():
        v = estimate(df, people, fn, mode)
        lo, hi = bootstrap(df, people, fn, mode)
        k, q = convergence(df, people, fn, mode)
        conv[key] = (k, q, desc, v)
        # how much would the estimate still move if we had 2 fewer people?
        spread_end = q[2, -3] - q[0, -3] if len(people) > 3 else np.nan
        est_rows.append(dict(metric=key, description=desc, estimate=v, ci95_low=lo,
                             ci95_high=hi, spread_with_2_fewer_people=spread_end))
    est = pd.DataFrame(est_rows)
    sfx = "_clean" if a.clean else ""
    est.to_csv(out / f"estimates{sfx}.csv", index=False)
    print("\nPopulation estimates (95% CI from bootstrapping over people):")
    for r in est.itertuples():
        print(f"  {r.description:52s} {r.estimate:8.3f}   [{r.ci95_low:.3f}, {r.ci95_high:.3f}]")

    # ---- figures ----
    n = len(conv)
    fig, axs = plt.subplots(2, (n + 1) // 2, figsize=(4.2 * ((n + 1) // 2), 7.5))
    for ax, (key, (k, q, desc, v)) in zip(axs.flat, conv.items()):
        ax.fill_between(k, q[0], q[2], alpha=.25, label="5–95% over orders")
        ax.plot(k, q[1], label="median")
        ax.axhline(v, c="k", ls=":", lw=1, label="all people")
        ax.set(title=desc, xlabel="number of people", )
        ax.title.set_fontsize(8)
    axs.flat[0].legend(fontsize=7)
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Convergence: does adding people still change the estimate?"
                 + ("  (OK recordings only)" if a.clean else ""))
    fig.tight_layout()
    fig.savefig(out / f"convergence{sfx}.png", dpi=110)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    order = pp.index.tolist()
    pos = np.arange(1, len(order) + 1)
    b1 = ax[0].boxplot([rel[rel.giver == p].swivel_range_deg for p in order],
                       positions=pos - 0.18, widths=0.3, patch_artist=True)
    b2 = ax[0].boxplot([rel[rel.giver == p].robot_swivel_range_deg for p in order],
                       positions=pos + 0.18, widths=0.3, patch_artist=True)
    for b, c in ((b1, "#c6dbef"), (b2, "#fdae6b")):
        for patch in b["boxes"]:
            patch.set_facecolor(c)
    ax[0].set_xticks(pos, order)
    ax[0].legend([b1["boxes"][0], b2["boxes"][0]], ["human ψ_h", "robot ψ_d"], fontsize=8)
    ax[0].set(title="Swivel range per recording, by person", ylabel="deg")
    ax[1].boxplot([rel[rel.giver == p].torso_move_m for p in order])
    ax[1].set_xticks(np.arange(1, len(order) + 1), order)
    ax[1].set(title="Torso movement during reach, by person", ylabel="m")
    x = np.arange(len(order))
    ax[2].bar(x - .2, 100 * pp.out_of_reach_rel, .4, label="shoulder-relative")
    ax[2].bar(x + .2, 100 * pp.out_of_reach_abs, .4, label="absolute")
    ax[2].set_xticks(x, order)
    ax[2].set(title="Reaches out of FR3 reach, by person", ylabel="%")
    ax[2].legend(fontsize=8)
    for a_ in ax:
        a_.tick_params(axis="x", rotation=90, labelsize=7)
    fig.tight_layout()
    fig.savefig(out / f"per_person{sfx}.png", dpi=110)

    if len(errs):
        print("\nFailed runs:")
        print(errs[["file", "mode", "error"]].to_string(index=False))
    print(f"\nsaved in {out.resolve()}: all_recordings.csv, per_person{sfx}.csv, estimates{sfx}.csv, "
          f"convergence{sfx}.png, per_person{sfx}.png")


if __name__ == "__main__":
    main()

"""Loader for the Cornell bimanual handover dataset (Zenodo 7767535). Standalone file.

Layout (checked on P07_P08_double_bag.csv):
  Index, Giver, Receiver, Time                       Giver/Receiver = phase per row
  Bone:P07:<Bone>:Rotation:X|Y|Z|W                   13 bones, quaternion xyzw
  Bone:P07:<Bone>:Position:X|Y|Z                     metres
  Bone Marker:P07:<Marker>:Position:X|Y|Z            27 raw markers (not used)
  Rigid Body:object:Position / Rotation              the handed-over object
  120 Hz, each file trimmed to one handover (reach / transfer / retreat).
  File name Pab_Pcd_...: first ID = giver.

Arm points (OptiTrack bone position = start of the bone):
  shoulder p_S = RUArm,  elbow p_E = RFArm,  wrist p_W = RHand,  hand rotation = RHand.

usage:  python cornell.py <file.csv> [--role giver|receiver] [--side R|L]
"""
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

AXES = "XYZ"


# ---------- small rotation helpers ----------
def quat_xyzw_to_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# ---------- data container ----------
@dataclass
class ArmRecording:
    t: np.ndarray          # (N,) seconds
    pS: np.ndarray         # (N,3) shoulder, z-up frame, metres
    pE: np.ndarray         # (N,3) elbow
    pW: np.ndarray         # (N,3) wrist
    Rh: np.ndarray         # (N,3,3) hand rotation
    pRS: np.ndarray        # (N,3) RShoulder bone (only for facing direction)
    pLS: np.ndarray        # (N,3) LShoulder bone
    phase: np.ndarray      # (N,) 'reach' / 'transfer' / 'retreat'
    valid: np.ndarray      # (N,) True where no arm value is missing
    meta: dict


# ---------- reading columns ----------
def parse_name(path):
    m = re.search(r"P(\d+)_P(\d+)_(double|single)_(.+)\.csv$", Path(path).name, re.I)
    if not m:
        raise ValueError(f"unexpected file name {path}")
    return dict(giver=m.group(1), receiver=m.group(2), kind=m.group(3), obj=m.group(4))


def _col(df, pid, bone, kind, axis):
    """Column 'Bone:P07:RUArm:Position:X'. kind 'Rotation' also accepts 'Orientation'."""
    k = "(?:Rotation|Orientation)" if kind.lower() in ("rotation", "orientation") else kind
    pat = re.compile(rf"^Bone:\s*P?0*{int(pid)}\s*:\s*{bone}\s*:\s*{k}\s*:\s*{axis}$", re.I)
    hits = [c for c in df.columns if pat.match(str(c).strip())]
    if len(hits) != 1:
        raise KeyError(f"column for P{pid} {bone} {kind} {axis}: found {hits}")
    return hits[0]


def _vec(df, pid, bone, kind="Position", axes="XYZ"):
    return np.stack([df[_col(df, pid, bone, kind, a)].to_numpy(float) for a in axes], 1)


def detect_up_axis(head, hip):
    d = np.nanmedian(head - hip, axis=0)
    i = int(np.argmax(np.abs(d)))
    return i, float(np.sign(d[i])), d


def to_z_up(up_idx, sign):
    """Rotation that turns the detected up axis into +Z (right-handed, no mirroring)."""
    if up_idx == 2:
        return np.eye(3) if sign > 0 else Rx(np.pi)
    if up_idx == 1:            # Y-up (Motive default): (x, y, z) -> (x, -z, y)
        return Rx(np.pi / 2) if sign > 0 else Rx(-np.pi / 2)
    return Rx(np.pi / 2) @ Rz(np.pi / 2) if sign > 0 else Rx(np.pi / 2) @ Rz(-np.pi / 2)


# ---------- main loader ----------
def load(path, role="giver", side="R"):
    info = parse_name(path)
    pid = info[role]
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    head, hip = _vec(df, pid, "Head"), _vec(df, pid, "Hip")
    up, sgn, d = detect_up_axis(head, hip)
    C = to_z_up(up, sgn)
    rot = lambda P: P @ C.T

    pS = rot(_vec(df, pid, f"{side}UArm"))
    pE = rot(_vec(df, pid, f"{side}FArm"))
    pW = rot(_vec(df, pid, f"{side}Hand"))
    q = _vec(df, pid, f"{side}Hand", "Rotation", "XYZW")
    okq = ~np.isnan(q).any(1)
    Rh = np.full((len(df), 3, 3), np.nan)
    if okq.any():
        Rh[okq] = np.einsum("ij,njk->nik", C, np.stack([quat_xyzw_to_R(x) for x in q[okq]]))

    tcol = next(c for c in df.columns if c.lower() == "time")
    pcol = next(c for c in df.columns if c.lower() == role)
    valid = ~(np.isnan(pS).any(1) | np.isnan(pE).any(1) | np.isnan(pW).any(1) | ~okq)
    info.update(role=role, side=side, pid=pid, up_axis=AXES[up], up_sign=int(sgn),
                head_minus_hip=d, file=str(path), n=len(df))
    return ArmRecording(df[tcol].to_numpy(float), pS, pE, pW, Rh,
                        rot(_vec(df, pid, "RShoulder")), rot(_vec(df, pid, "LShoulder")),
                        df[pcol].astype(str).str.strip().str.lower().to_numpy(), valid, info)


def bone_lengths(rec):
    """Upper-arm and forearm length per frame."""
    return np.linalg.norm(rec.pE - rec.pS, axis=1), np.linalg.norm(rec.pW - rec.pE, axis=1)


def segment(rec, phase="reach"):
    """Index range of the first contiguous block with this phase label."""
    idx = np.flatnonzero(rec.phase == phase)
    if idx.size == 0:
        return slice(0, 0)
    br = np.flatnonzero(np.diff(idx) > 1)
    return slice(idx[0], (idx[br[0]] + 1) if br.size else idx[-1] + 1)


def summary(rec):
    m = rec.meta
    L1, L2 = bone_lengths(rec)
    dt = np.median(np.diff(rec.t))
    sl = segment(rec, "reach")
    print(f"file          : {Path(m['file']).name}   ({m['role']} = P{m['pid']}, {m['side']} arm)")
    print(f"samples       : {m['n']}  at {1 / dt:.1f} Hz  ({rec.t[-1] - rec.t[0]:.2f} s)")
    print(f"phases        : " + ", ".join(f"{p} {np.sum(rec.phase == p)}"
                                         for p in dict.fromkeys(rec.phase)))
    print(f"head - hip    : {np.round(m['head_minus_hip'], 3)} m (sensor frame)"
          f"  -> up axis {'+' if m['up_sign'] > 0 else '-'}{m['up_axis']}")
    print(f"valid frames  : {rec.valid.mean():.1%}")
    print(f"upper arm     : {np.nanmedian(L1):.3f} m  (std {np.nanstd(L1) * 1000:.1f} mm)")
    print(f"forearm       : {np.nanmedian(L2):.3f} m  (std {np.nanstd(L2) * 1000:.1f} mm)")
    print(f"shoulder z    : {np.nanmedian(rec.pS[:, 2]):.3f} m (z-up frame)")
    if sl.stop > sl.start:
        move = np.linalg.norm(rec.pW[sl.stop - 1] - rec.pW[sl.start])
        print(f"reach         : rows {sl.start}-{sl.stop - 1}, wrist moves {move:.3f} m")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--role", default="giver")
    ap.add_argument("--side", default="R")
    a = ap.parse_args()
    summary(load(a.file, a.role, a.side))
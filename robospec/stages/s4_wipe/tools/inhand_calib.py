"""Calibrate and check the wrist-camera in-hand fit (robospec/stages/s4_wipe/perception/inhand_cv.py) for one grip.

Uses the oracle's wrist dumps (wrist_<tag>.json + wrist_<tag>_<side>.png), which carry the true hand and
sponge poses. --build_hidden writes the finger mask from the train frames (pixels inside the true sponge
outline, bright and not teal in at least half of the frames where the outline covers them) and prints the
mean depth error to use as the grip's DEPTH_BIAS_M. Then it prints the fit error per frame.

usage (repo root): python -m robospec.stages.s4_wipe.tools.inhand_calib --grip grasp_right --tag 0_lift \
    --train 'eval_result/wipe_true/seed_*' --test 'eval_result/wipe_blind/*' \
    [--build_hidden robospec/stages/s4_wipe/perception/data/wrist_right_hidden_pick.png]
"""
import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np

from robospec.stages.s4_wipe.perception import inhand_cv as ic

PLAN = Path(__file__).resolve().parents[1] / "config" / "wipe_plan.json"
SYM = [np.diag(v) for v in ([1, 1, 1, 1.0], [-1, -1, 1, 1.0], [-1, 1, -1, 1.0], [1, -1, -1, 1.0])]


def frames(patterns, tag, side):
    out = []
    for pat in patterns:
        for d in sorted(glob.glob(pat)):
            j, im = Path(d) / f"wrist_{tag}.json", Path(d) / f"wrist_{tag}_{side}.png"
            if j.exists() and im.exists():
                out.append((d, j, im))
    return out


def truth(j, side, nominal):
    """True sponge in hand (symmetric frame nearest nominal) and its (d0, d1, deg) from nominal."""
    d = json.loads(j.read_text())
    H = np.linalg.inv(np.array(d[side])) @ np.array(d["sponge"])
    T = min((H @ m for m in SYM), key=lambda T: np.linalg.norm(np.linalg.inv(nominal) @ T - np.eye(4)))
    D = np.linalg.inv(nominal) @ T
    ax = ic.closing_axis(nominal)
    if ax == 2:
        d1, th = D[1, 3], np.arctan2(D[1, 0], D[0, 0])
    else:
        d1, th = D[2, 3], np.arctan2(D[0, 2], D[2, 2])
    return T, (D[0, 3], d1, np.degrees(th))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grip", default="grasp_right", help="wipe_plan.json key of the planned hand-in-sponge grip")
    ap.add_argument("--side", default="right")
    ap.add_argument("--tag", default="0_lift")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--build_hidden", default=None)
    a = ap.parse_args()
    nominal = np.linalg.inv(np.array(json.loads(PLAN.read_text())[a.grip]))
    ax = ic.closing_axis(nominal)
    tr, te = frames(a.train, a.tag, a.side), frames(a.test, a.tag, a.side)
    tr_set = {d for d, _, _ in tr}
    te = [f for f in te if f[0] not in tr_set]
    T_ch = np.linalg.inv(ic.cam_in_hand(a.side))
    hidden = None
    if a.build_hidden:
        n_in, n_hid = np.zeros((ic.H, ic.W)), np.zeros((ic.H, ic.W))
        for _, j, im in tr:
            rgb = cv2.cvtColor(cv2.imread(str(im)), cv2.COLOR_BGR2RGB)
            sil = ic.silhouette(T_ch @ truth(j, a.side, nominal)[0])
            if sil is None:
                continue
            bright = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 2] >= ic.DARK_V
            n_in += sil
            n_hid += sil & bright & ~ic.mask(rgb)
        hidden = (n_in >= 3) & (n_hid >= 0.5 * np.maximum(n_in, 1))
        cv2.imwrite(a.build_hidden, hidden.astype(np.uint8) * 255)
        print(f"hidden mask: {int(hidden.sum())} px -> {a.build_hidden}")
    for name, fs, bias in (("train", tr, 0.0), ("test", te, None)):
        err = []
        for d, j, im in fs:
            rgb = cv2.cvtColor(cv2.imread(str(im)), cv2.COLOR_BGR2RGB)
            _, t = truth(j, a.side, nominal)
            r = ic.fit(rgb, a.side, nominal, hidden=hidden, bias=bias)
            if r is None:
                print(f"{name} {d}: no fit")
                continue
            e = (r["dx"] - t[0], r["dy"] - t[1], r["deg"] - t[2])
            err.append(e)
            print(f"{name} {Path(d).name:24s} true ({t[0]*100:+5.1f} {t[1]*100:+5.1f} cm {t[2]:+5.1f} deg)"
                  f"  fit ({r['dx']*100:+5.1f} {r['dy']*100:+5.1f} cm {r['deg']:+5.1f} deg)  cost {r['cost']:.3f}")
        if err:
            e = np.array(err)
            print(f"{name}: n={len(e)} mean err {np.round(e.mean(0) * [100, 100, 1], 2)} (cm, cm, deg),"
                  f" max abs {np.round(np.abs(e).max(0) * [100, 100, 1], 2)}")
            if name == "train":
                print(f"depth bias (fit minus truth, sponge x): {e[:, 0].mean():.4f} m (closing axis {'yz'[ax - 1]})")


if __name__ == "__main__":
    main()

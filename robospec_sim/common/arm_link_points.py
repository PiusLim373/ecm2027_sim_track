"""Write robospec/common/config/arm_link_points.json: collider vertices of arm links 2-6 (link frames, both arms),
thinned to one per 1.5 cm cell, for the planner's arm-vs-rim check (the joint-line spheres miss the housings).

Several collider instances carry a mirroring transform (y flipped). PhysX can't mirror a convex shape: in the sim
those colliders end up turned 180 deg about x instead, i.e. z-flipped vs the visual (the upper arm's collider points
up/out and caught the x+ rim, contact points verified). The points here follow the physics, not the visuals.

usage (sim env, repo root): python robospec_sim/common/arm_link_points.py
"""
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

USD = "robofinals/data/assets/galbot_one_golf_description/usd/galbot_one_golf.usda"
OUT = Path(__file__).resolve().parents[2] / "robospec" / "common" / "config" / "arm_link_points.json"
CELL = 0.015


def main():
    st = Usd.Stage.Open(USD, Usd.Stage.LoadAll)
    xc = UsdGeom.XformCache()
    out = {}
    for side in ("left", "right"):
        for k in range(2, 7):
            name = f"{side}_arm_link{k}"
            link = st.GetPrimAtPath(f"/galbot_one_golf/{name}")
            M_l = np.linalg.inv(np.array(xc.GetLocalToWorldTransform(link)).T)
            pts = []
            for p in Usd.PrimRange(st.GetPrimAtPath(f"/galbot_one_golf/{name}/collisions"), Usd.TraverseInstanceProxies()):
                if p.IsA(UsdGeom.Mesh):
                    M = M_l @ np.array(xc.GetLocalToWorldTransform(p)).T
                    if np.linalg.det(M[:3, :3]) < 0:  # mirrored instance: PhysX applies it as a rotation
                        M[:3, :3] = M[:3, :3] @ np.diag([1.0, 1.0, -1.0])
                    v = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float)
                    pts.append((M[:3, :3] @ v.T).T + M[:3, 3])
            w = np.vstack(pts)
            _, keep = np.unique(np.floor(w / CELL).astype(int), axis=0, return_index=True)
            out[name] = np.round(w[np.sort(keep)], 4).tolist()
            print(name, len(w), "->", len(keep))
    OUT.write_text(json.dumps(out))


if __name__ == "__main__":
    main()

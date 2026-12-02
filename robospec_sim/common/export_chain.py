"""Export the Galbot kinematic chains (base_link -> each arm's link7) from the robot USD to JSON, so
robospec.common.kinematics can do FK/IK in numpy without pxr.

usage (sim env, repo root): python robospec_sim/common/export_chain.py [OUT.json]
Each joint: T_child = T_parent @ T0 @ Rot(axis, q) @ inv(T1) (UsdPhysics local frames, column vectors).
"""
import json
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

REPO = Path(__file__).resolve().parents[2]
ROBOT_USD = REPO / "robofinals/data/assets/galbot_one_golf_description/usd/galbot_one_golf.usda"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "robospec/common/config/galbot_chain.json"
TIPS = ("right_arm_link7", "left_arm_link7")
BODY_LINKS = ("leg_link3", "leg_link4", "leg_link5", "head_link1", "head_link2")  # torso and head, for arm-vs-body checks


def tf(pos, q):
    """4x4 from position and Gf.Quatf."""
    w, (x, y, z) = q.GetReal(), q.GetImaginary()
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = list(pos)
    return m


def main():
    stage = Usd.Stage.Open(str(ROBOT_USD))
    joints = {}
    for p in stage.Traverse():
        if not p.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(p)
        b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if not b0 or not b1:
            continue
        rev = p.IsA(UsdPhysics.RevoluteJoint)
        rj = UsdPhysics.RevoluteJoint(p) if rev else None
        joints[b1[0].name] = {
            "name": p.GetName(), "parent": b0[0].name, "child": b1[0].name, "revolute": rev,
            "axis": rj.GetAxisAttr().Get() if rev else None,
            "lower_deg": rj.GetLowerLimitAttr().Get() if rev else None,
            "upper_deg": rj.GetUpperLimitAttr().Get() if rev else None,
            "T0": tf(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get()).tolist(),
            "T1": tf(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get()).tolist()}
    chains = {}
    for tip in TIPS + BODY_LINKS:
        chain, link = [], tip
        while link in joints:
            chain.append(joints[link])
            link = joints[link]["parent"]
        if link != "base_link":
            raise SystemExit(f"{tip}: chain ends at {link}, not base_link")
        chains[tip] = chain[::-1]
    # collider boxes of the body links, in each link's own frame
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "proxy", "render", "guide"])
    boxes = {}
    for link in BODY_LINKS:
        lp = next(p for p in stage.Traverse() if p.GetName() == link)
        boxes[link] = []
        for c in Usd.PrimRange(lp, Usd.TraverseInstanceProxies()):
            if c != lp and c.HasAPI(UsdPhysics.CollisionAPI):
                r = bb.ComputeRelativeBound(c, lp).ComputeAlignedRange()
                boxes[link].append([list(r.GetMin()), list(r.GetMax())])
    # arm link masses and centres of mass (link frame), for the controller copy's gravity sag
    masses = {}
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.MassAPI) and "_arm_link" in p.GetName():
            m = UsdPhysics.MassAPI(p)
            masses[p.GetName()] = [float(m.GetMassAttr().Get() or 0.0), list(m.GetCenterOfMassAttr().Get())]
    OUT.write_text(json.dumps({"source": str(ROBOT_USD.relative_to(REPO)), "root": "base_link", "chains": chains,
                               "body_boxes": boxes, "masses": masses}, indent=1))
    for tip, c in chains.items():
        print(tip, [j["name"] for j in c])


if __name__ == "__main__":
    main()

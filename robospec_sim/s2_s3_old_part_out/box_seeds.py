"""Write simulator configs with the empty box, the chamber and the robot start moved, one per seed. Test-only.

Each seed gets a USD override layer on top of the scene that moves and turns the empty box (Box291) and
the chamber (Chamber001_01, with the old part Chamber002 in its jig); physics and the scorer read these
poses from the stage at load, so nothing upstream changes. The robot start is offset in the config.

usage (sim env, repo root): python -m robospec_sim.s2_s3_old_part_out.box_seeds OUT_DIR [--n 10] [--seed 0] [--n_still 4]
    [--dxy 0.05] [--dyaw 15] [--chamber_dxy 0.03] [--chamber_dyaw 10] [--robot_dxy 0.10] [--robot_dyaw 10]
    [--base robospec/configs/chamber_act_eval.json]
Writes OUT_DIR/<name>.usd (text USD), OUT_DIR/<name>.json (eval config) and OUT_DIR/seeds.json (true poses,
env frame: box centre, chamber = the part's centre in the jig, robot offset in its own start frame).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from robospec.common.scene import BOX_XY, BOX_Z, CHAMBER_ROOT, PART  # noqa: F401
from robospec_sim.s1_open_lid.stress_poses import apply as apply_robot_offset

REPO = Path(__file__).resolve().parents[2]
SCENE = REPO / "robofinals/data/assets/Scene/scene04_1.usd"
BOX_HALF = 0.175
# Sponge spawn (ChamberServiceTaskAssets): nominal +- jitter in x and y, any yaw.
SPONGE_XY, SPONGE_JITTER, SPONGE_RADIUS = (0.37, -0.50), 0.05, float(np.hypot(0.05, 0.025))
OVERLAP_MARGIN = 0.02
CHAMBER_HALF = (0.35, 0.361)  # chamber body footprint about its root (local x, y)
START_MARGIN = 0.05           # the robot's hands at the start stay this far outside the chamber
BASE_CFG = REPO / "robospec/configs/chamber_act_eval.json"


def box_corners(x: float, y: float, yaw_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    local = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * BOX_HALF
    return local @ np.array([[c, s], [-s, c]]) + (x, y)


def box_overlaps_sponge(x: float, y: float, yaw_deg: float) -> bool:
    """Box footprint within reach of any sponge the reset can spawn (square region grown by the sponge)."""
    lo = np.array(SPONGE_XY) - SPONGE_JITTER - SPONGE_RADIUS - OVERLAP_MARGIN
    hi = np.array(SPONGE_XY) + SPONGE_JITTER + SPONGE_RADIUS + OVERLAP_MARGIN
    # Separating axis test: the two box axes plus the world axes.
    poly = box_corners(x, y, yaw_deg)
    rect = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    t = math.radians(yaw_deg)
    for ax in (np.array([1.0, 0]), np.array([0, 1.0]), np.array([math.cos(t), math.sin(t)]),
               np.array([-math.sin(t), math.cos(t)])):
        a, b = poly @ ax, rect @ ax
        if a.max() < b.min() or b.max() < a.min():
            return False
    return True


def chamber_root(ch: dict) -> tuple[float, float, float]:
    """Chamber001_01 translate for a chamber pose given by the part's centre and yaw (turned about the part)."""
    t = math.radians(ch["yaw_deg"])
    dx, dy = CHAMBER_ROOT[0] - PART[0], CHAMBER_ROOT[1] - PART[1]
    return (ch["x"] + math.cos(t) * dx - math.sin(t) * dy, ch["y"] + math.sin(t) * dx + math.cos(t) * dy,
            CHAMBER_ROOT[2])


def start_hand_points(cfg: dict) -> np.ndarray:
    """World xy of both hands (link7, mid-gripper, pads) at the default arm pose for a config's robot start."""
    from robospec.galbot import DEFAULT_JOINT_POS, JOINT_NAMES
    from robospec.common.grasps import PAD
    from robospec.common.kinematics import Arm
    x, y, _ = cfg["init_robot_base_pos"]
    yaw = cfg["init_robot_base_ori"][2]
    B = np.array([[math.cos(yaw), -math.sin(yaw), 0, x], [math.sin(yaw), math.cos(yaw), 0, y], [0, 0, 1, 0], [0, 0, 0, 1]])
    pts = []
    for side in ("left", "right"):
        a = Arm(side)
        H = B @ a.fk(np.array([DEFAULT_JOINT_POS[JOINT_NAMES.index(n)] for n in a.arm_names], np.float64))
        for f in (0.0, 0.5, 1.0):
            pts.append((H @ np.array([*(f * PAD), 1.0]))[:2])
    return np.array(pts)


def robot_hits_chamber(cfg: dict, ch: dict) -> bool:
    """Robot start hands inside the moved chamber's footprint (plus START_MARGIN)."""
    cx, cy, _ = chamber_root(ch)
    t = math.radians(ch["yaw_deg"])
    d = start_hand_points(cfg) - (cx, cy)
    local = d @ np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])  # world -> chamber axes
    inside = (np.abs(local[:, 0]) <= CHAMBER_HALF[0] + START_MARGIN) & (np.abs(local[:, 1]) <= CHAMBER_HALF[1] + START_MARGIN)
    return bool(inside.any())


def sample_seeds(n: int, seed: int, dxy: float = 0.05, dyaw_deg: float = 15.0, chamber_dxy: float = 0.03,
                 chamber_dyaw_deg: float = 10.0, n_still: int = 4, robot_dxy: float = 0.10,
                 robot_dyaw_deg: float = 10.0, base_cfg: dict | None = None) -> list[dict]:
    """The first n_still seeds keep the chamber at its scene pose. Draws whose robot starts with a hand in the
    chamber, or whose box overlaps the sponge spawn, are redrawn."""
    base_cfg = base_cfg or json.loads(BASE_CFG.read_text())
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        dx, dy = rng.uniform(-dxy, dxy, 2)
        yaw = float(rng.uniform(-dyaw_deg, dyaw_deg))
        cdx, cdy = rng.uniform(-chamber_dxy, chamber_dxy, 2)
        cyaw = float(rng.uniform(-chamber_dyaw_deg, chamber_dyaw_deg))
        fwd, left = rng.uniform(-robot_dxy, robot_dxy, 2)
        ryaw = float(rng.uniform(-robot_dyaw_deg, robot_dyaw_deg))
        x, y = BOX_XY[0] + dx, BOX_XY[1] + dy
        if box_overlaps_sponge(x, y, yaw):
            continue
        if len(out) < n_still:
            cdx = cdy = cyaw = 0.0
        s = {"name": f"s{len(out):02d}",
             "box": {"x": round(float(x), 5), "y": round(float(y), 5), "yaw_deg": round(yaw, 2)},
             "chamber": {"x": round(float(PART[0] + cdx), 5), "y": round(float(PART[1] + cdy), 5),
                         "yaw_deg": round(cyaw, 2)},
             "robot": {"forward": round(float(fwd), 4), "left": round(float(left), 4), "yaw_deg": round(ryaw, 2)}}
        if robot_hits_chamber(apply_robot_offset(base_cfg, s["robot"]), s["chamber"]):
            continue
        out.append(s)
    return out


def _quat(yaw_deg: float) -> str:
    h = math.radians(yaw_deg) / 2
    return f"({math.cos(h)}, 0, 0, {math.sin(h)})"


def layer_text(s: dict) -> str:
    b, ch = s["box"], s["chamber"]
    cr = chamber_root(ch)

    def over(name, xyz, yaw):
        return (f'    over "{name}"\n    {{\n'
                f'        double3 xformOp:translate = ({xyz[0]}, {xyz[1]}, {xyz[2]})\n'
                f'        quatf xformOp:orient = {_quat(yaw)}\n    }}\n')
    return (f'#usda 1.0\n(\n    defaultPrim = "World"\n    subLayers = [@{SCENE}@]\n)\n\n'
            f'over "World"\n{{\n'
            + over("Box291", (b["x"], b["y"], BOX_Z), b["yaw_deg"])
            + over("Chamber001_01", cr, ch["yaw_deg"])
            + over("Chamber002", (ch["x"], ch["y"], PART[2]), ch["yaw_deg"])
            + '}\n')


def write_seed(out_dir: Path, base: dict, s: dict) -> None:
    layer = (out_dir / f"{s['name']}.usd").resolve()
    layer.write_text(layer_text(s))
    cfg = apply_robot_offset(base, s["robot"])
    cfg["layout"] = str(layer)
    (out_dir / f"{s['name']}.json").write_text(json.dumps(cfg, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_still", type=int, default=4)
    p.add_argument("--dxy", type=float, default=0.05)
    p.add_argument("--dyaw", type=float, default=15.0)
    p.add_argument("--chamber_dxy", type=float, default=0.03)
    p.add_argument("--chamber_dyaw", type=float, default=10.0)
    p.add_argument("--robot_dxy", type=float, default=0.10)
    p.add_argument("--robot_dyaw", type=float, default=10.0)
    p.add_argument("--base", type=Path, default=BASE_CFG)
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    base = json.loads(a.base.read_text())
    seeds = sample_seeds(a.n, a.seed, a.dxy, a.dyaw, a.chamber_dxy, a.chamber_dyaw, a.n_still, a.robot_dxy,
                         a.robot_dyaw, base)
    for s in seeds:
        write_seed(a.out_dir, base, s)
    (a.out_dir / "seeds.json").write_text(json.dumps(seeds, indent=1) + "\n")
    print(f"[box_seeds] wrote {len(seeds)} seeds to {a.out_dir}")


if __name__ == "__main__":
    main()

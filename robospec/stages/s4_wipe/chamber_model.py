"""Chamber geometry for wipe planning, in the chamber frame C: origin at the old part's resting pose
(root position), world-aligned axes. Values from the collision meshes in scene04_1.usd; the chamber
is static, so they hold in every episode. The cavity has 5 faces to wipe; a holder (post + plate) stands
in the middle and the open lid stands vertically on the y+ edge.
"""
import numpy as np

CAV_X = (-0.344, 0.343)    # inner wall faces
CAV_Y = (-0.350, 0.344)
FLOOR_Z = -0.182           # floor top
WALL_TOP_Z = 0.137         # top of the inner walls
RIM_TOP_Z = 0.163          # top of the rim frame
RIM_INNER = 0.325          # the rim frame overhangs the walls inward to +-this (from WALL_TOP_Z up to RIM_TOP_Z)
OUTER_X = (-0.350, 0.350)
OUTER_Y = (-0.364, 0.352)
PLATE_HALF = 0.1125        # holder plate (square) around the post
PLATE_Z = (-0.011, -0.005)
POST_HALF = 0.022
POST_TOP_Z = 0.015
LID_Y = (0.336, 0.417)     # open lid (vertical slab, outside the y+ wall)
LID_Z = (0.164, 0.864)
TABLE_TOP_Z = -0.239
TABLE_X = (-0.378, 1.422)
TABLE_Y = (-0.351, 0.849)
SPONGE_HALF = np.array([0.05, 0.025, 0.015])  # Sponge027 collider half-extents (sponge frame)

# Face: inward normal (pointing into the cavity), the coordinate it fixes, and its value.
FACES = {
    "floor": {"normal": np.array([0, 0, 1.0]), "axis": 2, "value": FLOOR_Z},
    "wall_x_neg": {"normal": np.array([1.0, 0, 0]), "axis": 0, "value": CAV_X[0]},
    "wall_x_pos": {"normal": np.array([-1.0, 0, 0]), "axis": 0, "value": CAV_X[1]},
    "wall_y_neg": {"normal": np.array([0, 1.0, 0]), "axis": 1, "value": CAV_Y[0]},
    "wall_y_pos": {"normal": np.array([0, -1.0, 0]), "axis": 1, "value": CAV_Y[1]},
}


def _in_box(p, lo, hi, r):
    return all(lo[i] - r < p[i] < hi[i] + r for i in range(3))


def point_collides(p: np.ndarray, r: float) -> str | None:
    """Name of what a sphere (centre p in C, radius r) hits, or None. Inside the cavity is free space."""
    over_chamber = OUTER_X[0] - r < p[0] < OUTER_X[1] + r and OUTER_Y[0] - r < p[1] < OUTER_Y[1] + r
    if over_chamber and p[2] < RIM_TOP_Z + r:
        inside = (CAV_X[0] + r < p[0] < CAV_X[1] - r and CAV_Y[0] + r < p[1] < CAV_Y[1] - r
                  and p[2] > FLOOR_Z + r)
        if not inside:
            return "chamber"
        if _in_box(p, (-PLATE_HALF, -PLATE_HALF, PLATE_Z[0]), (PLATE_HALF, PLATE_HALF, PLATE_Z[1]), r):
            return "plate"
        if _in_box(p, (-POST_HALF, -POST_HALF, FLOOR_Z), (POST_HALF, POST_HALF, POST_TOP_Z), r):
            return "post"
    if _in_box(p, (OUTER_X[0], LID_Y[0], LID_Z[0]), (OUTER_X[1], LID_Y[1], LID_Z[1]), r):
        return "lid"
    if not over_chamber and TABLE_X[0] < p[0] < TABLE_X[1] and TABLE_Y[0] < p[1] < TABLE_Y[1] and p[2] < TABLE_TOP_Z + r:
        return "table"
    return None


def sponge_points(S: np.ndarray, n: int = 3) -> np.ndarray:
    """Points on the sponge box surface (n per edge) in C, for a sponge pose S (4x4 in C)."""
    g = [np.linspace(-h, h, n) for h in SPONGE_HALF]
    pts = np.array([[x, y, z] for x in g[0] for y in g[1] for z in g[2]])
    return pts @ S[:3, :3].T + S[:3, 3]


def sponge_penetration(S: np.ndarray, face: str) -> float:
    """How far (m) the sponge box reaches past a face plane (negative: gap)."""
    f = FACES[face]
    d = (sponge_points(S, 2) @ f["normal"]) - f["value"] * f["normal"][f["axis"]]
    return float(-d.min())


def sponge_collides(S: np.ndarray, allow: str | None = None, tol: float = 0.003) -> str | None:
    """Sponge vs holder and the faces other than `allow` (the one being pressed)."""
    for p in sponge_points(S):
        if _in_box(p, (-PLATE_HALF, -PLATE_HALF, PLATE_Z[0]), (PLATE_HALF, PLATE_HALF, PLATE_Z[1]), 0.0):
            return "plate"
        if _in_box(p, (-POST_HALF, -POST_HALF, FLOOR_Z), (POST_HALF, POST_HALF, POST_TOP_Z), 0.0):
            return "post"
    for name in FACES:
        if name != allow and sponge_penetration(S, name) > tol and _sponge_over_cavity(S):
            return name
    return None


def _sponge_over_cavity(S: np.ndarray) -> bool:
    c = S[:3, 3]
    return CAV_X[0] - 0.05 < c[0] < CAV_X[1] + 0.05 and CAV_Y[0] - 0.05 < c[1] < CAV_Y[1] + 0.05 and c[2] < WALL_TOP_Z

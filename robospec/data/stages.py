"""Stage detection on recorded states, using the same thresholds as the task scorer
(robofinals_tasks/chamber_service_task.py). Indices returned here are state indices."""
import numpy as np

DT = 0.02
LID_LENGTH_M = 0.698        # hinge axis to front edge
LID_LIFT_HEIGHT_M = 0.01
LID_OPEN_THRESHOLD = 0.4    # normalized opening
LID_STABLE_ANG_VEL = 0.1    # rad/s
STABLE_DURATION_S = 1.0
LID_SPAN_RAD = np.pi / 2    # lid joint: 0 = closed, -pi/2 = fully open
PART_LIFT_HEIGHT_M = 0.01
REFERENCE_SETTLE_S = 0.5    # old part's resting pose is taken this long after start
STABLE_LIN_VEL = 0.05       # m/s
# Packing box, env-local frame (scorer's fallback values from scene04_1.usd).
BOX_CENTER_XY = (0.6979, -0.4223)
BOX_HALF_SIZE_XY = 0.175
BOX_TOP_Z = 0.8049
# Chamber cavity relative to the old part's resting pose, and the wipe rule (scorer stage 4).
SPONGE_LIFT_HEIGHT_M = 0.01
CHAMBER_INNER_HALF_X = 0.344
CHAMBER_INNER_HALF_Y = 0.347
CHAMBER_FLOOR_BELOW_PART_M = 0.183
CHAMBER_INNER_HEIGHT_M = 0.30
WIPE_FACE_OUTSIDE_TOLERANCE_M = 0.01
WIPE_CONTACT_S = 0.5
WIPE_FACE_NAMES = ("wall_x_neg", "wall_x_pos", "wall_y_neg", "wall_y_pos", "floor")
# Recordings have no contact sensor: count a face as touched while the sponge centre is this close to it
# (pressed on a face it sits ~2-4 cm away; the scorer allows 8 cm when contact is reported).
WIPE_PROXY_DIST_M = 0.06
SPONGE_DOWN_HOLD_S = 0.5
# Replacement part (scorer stage 5) and lid closing (stage 6).
NEW_PART_PLACE_DISTANCE_M = 0.05  # centre to the old part's resting pose
LID_CLOSED_THRESHOLD = 0.005      # normalized opening


def lid_opening(q_lid):
    """Normalized opening in [0, 1] and opening angle (rad) from the raw lid hinge joint position."""
    norm = np.clip(-np.asarray(q_lid, np.float64) / LID_SPAN_RAD, 0.0, 1.0)
    return norm, norm * LID_SPAN_RAD


def lid_events(q_lid, dt=DT):
    """Return (t_lifted, t_open_stable) state indices, or None where not reached.

    lifted: lid front edge risen >= 1 cm. open_stable: after lifted, opening >= 0.4 with
    angular speed <= 0.1 rad/s, held continuously for 1 s (scorer points 1a / 1b)."""
    norm, angle = lid_opening(q_lid)
    lifted = LID_LENGTH_M * np.sin(angle) >= LID_LIFT_HEIGHT_M
    t_lift = int(np.argmax(lifted)) if lifted.any() else None
    if t_lift is None:
        return None, None
    rate = np.r_[np.inf, np.abs(np.diff(angle)) / dt]
    still_open = (norm >= LID_OPEN_THRESHOLD) & (rate <= LID_STABLE_ANG_VEL)
    held = 0.0
    for t in range(t_lift, len(norm)):
        held = held + dt if still_open[t] else 0.0
        if held >= STABLE_DURATION_S - 1e-9:
            return t_lift, t
    return t_lift, None


def part_events(part_pos, t_after, dt=DT):
    """Return (t_lifted, t_in_box_stable) state indices, or None where not reached.

    part_pos: (T, 3) old part (Chamber002) positions. lifted: >= 1 cm above its pose 0.5 s after start,
    at or after t_after (the scorer checks it only once the lid stage is done). in_box_stable: after lifted,
    centre inside the box footprint, below the rim and moving <= 0.05 m/s, held for 1 s (scorer points 2 / 3)."""
    p = np.asarray(part_pos, np.float64)
    ref = p[min(int(round(REFERENCE_SETTLE_S / dt)), len(p) - 1)]
    lifted = (p[:, 2] >= ref[2] + PART_LIFT_HEIGHT_M) & (np.arange(len(p)) >= t_after)
    if not lifted.any():
        return None, None
    t_lift = int(np.argmax(lifted))
    speed = np.r_[np.inf, np.linalg.norm(np.diff(p, axis=0), axis=1) / dt]
    in_box = ((np.abs(p[:, 0] - BOX_CENTER_XY[0]) <= BOX_HALF_SIZE_XY)
              & (np.abs(p[:, 1] - BOX_CENTER_XY[1]) <= BOX_HALF_SIZE_XY)
              & (p[:, 2] < BOX_TOP_Z) & (speed <= STABLE_LIN_VEL))
    held = 0.0
    for t in range(t_lift, len(p)):
        held = held + dt if in_box[t] else 0.0
        if held >= STABLE_DURATION_S - 1e-9:
            return t_lift, t
    return t_lift, None


def cavity_faces(sponge_pos, part_ref):
    """(inside (T,), nearest face index (T,), distance to it (T,)) of the sponge centre in the chamber cavity."""
    rel = np.asarray(sponge_pos, np.float64) - np.asarray(part_ref, np.float64)
    height = rel[:, 2] + CHAMBER_FLOOR_BELOW_PART_M
    dist = np.stack([rel[:, 0] + CHAMBER_INNER_HALF_X, CHAMBER_INNER_HALF_X - rel[:, 0],
                     rel[:, 1] + CHAMBER_INNER_HALF_Y, CHAMBER_INNER_HALF_Y - rel[:, 1], height], 1)
    nearest = dist.min(1)
    inside = (nearest >= -WIPE_FACE_OUTSIDE_TOLERANCE_M) & (height <= CHAMBER_INNER_HEIGHT_M)
    return inside, dist.argmin(1), nearest


def sponge_events(sponge_pos, part_pos, grippers, t_after, dt=DT):
    """Sponge pick-up, per-face wipe (proxy) and put-down, all after t_after (the part-in-box state index).

    picked: sponge >= 1 cm above its lowest height so far (scorer point 4a). face k wiped: centre in the cavity,
    face k nearest and within WIPE_PROXY_DIST_M, held 0.5 s, after picked (proxy for the contact-based 4b points).
    down: after the last step in the cavity, sponge moving <= 0.05 m/s with both grippers commanded open (>= 0),
    held 0.5 s. grippers: (T, 2) commanded gripper actions. Returns (t_picked, [t_face] * 5, t_down), None where
    not reached."""
    p = np.asarray(sponge_pos, np.float64)
    T = len(p)
    ref = np.asarray(part_pos, np.float64)[min(int(round(REFERENCE_SETTLE_S / dt)), T - 1)]
    steps = np.arange(T)
    picked = (p[:, 2] >= np.minimum.accumulate(p[:, 2]) + SPONGE_LIFT_HEIGHT_M) & (steps >= t_after)
    if not picked.any():
        return None, [None] * len(WIPE_FACE_NAMES), None
    t_pick = int(np.argmax(picked))
    inside, face, nearest = cavity_faces(p, ref)
    touch = inside & (nearest <= WIPE_PROXY_DIST_M) & (steps >= t_pick)
    t_faces = []
    for k in range(len(WIPE_FACE_NAMES)):
        on_face, held, t_k = touch & (face == k), 0.0, None
        for t in range(t_pick, T):
            held = held + dt if on_face[t] else 0.0
            if held >= WIPE_CONTACT_S - 1e-9:
                t_k = t
                break
        t_faces.append(t_k)
    in_cavity = np.flatnonzero(inside & (steps >= t_pick))
    if len(in_cavity) == 0:
        return t_pick, t_faces, None
    speed = np.r_[np.inf, np.linalg.norm(np.diff(p, axis=0), axis=1) / dt]
    resting = (speed <= STABLE_LIN_VEL) & (np.asarray(grippers) >= 0).all(1) & ~inside
    held = 0.0
    for t in range(int(in_cavity[-1]) + 1, T):
        held = held + dt if resting[t] else 0.0
        if held >= SPONGE_DOWN_HOLD_S - 1e-9:
            return t_pick, t_faces, t
    return t_pick, t_faces, None


def _held_from(cond, t_from, hold_s, dt=DT):
    """First index >= t_from where cond has held continuously for hold_s, else None."""
    held = 0.0
    for t in range(t_from, len(cond)):
        held = held + dt if cond[t] else 0.0
        if held >= hold_s - 1e-9:
            return t
    return None


def new_part_events(new_pos, part_pos, t_after, dt=DT):
    """Return (t_lifted, t_placed_stable) state indices, or None where not reached.

    lifted: replacement part >= 1 cm above its lowest height so far, at or after t_after (scorer point 5a).
    placed_stable: after lifted, centre within 5 cm of the old part's pose 0.5 s after start and moving
    <= 0.05 m/s, held for 1 s (scorer point 5b)."""
    p = np.asarray(new_pos, np.float64)
    ref = np.asarray(part_pos, np.float64)[min(int(round(REFERENCE_SETTLE_S / dt)), len(p) - 1)]
    lifted = (p[:, 2] >= np.minimum.accumulate(p[:, 2]) + PART_LIFT_HEIGHT_M) & (np.arange(len(p)) >= t_after)
    if not lifted.any():
        return None, None
    t_lift = int(np.argmax(lifted))
    speed = np.r_[np.inf, np.linalg.norm(np.diff(p, axis=0), axis=1) / dt]
    placed = (np.linalg.norm(p - ref, axis=1) <= NEW_PART_PLACE_DISTANCE_M) & (speed <= STABLE_LIN_VEL)
    return t_lift, _held_from(placed, t_lift, STABLE_DURATION_S, dt)


def lid_close_event(q_lid, t_after, dt=DT):
    """State index where the lid has been closed (opening <= 0.005) and still (<= 0.1 rad/s) for 1 s,
    counting from t_after (scorer point 6), or None."""
    norm, angle = lid_opening(q_lid)
    rate = np.r_[np.inf, np.abs(np.diff(angle)) / dt]
    return _held_from((norm <= LID_CLOSED_THRESHOLD) & (rate <= LID_STABLE_ANG_VEL), t_after, STABLE_DURATION_S, dt)

"""Per-foot footskate cleanup: Y-only ankle lock with knee damping.

Pass 2 of the foot-grounding pipeline. Inspired by Kovar 2002
("Footskate Cleanup for Motion Capture Editing") but adapted for
SAM-derived monocular tracking data, where the canonical XYZ ankle
lock over-constrains the foot's natural motion during plants.

What this module does, frame-by-frame, during each detected foot plant:
  - Target the ankle to: (current frame's ankle X, floor_y, current
    frame's ankle Z). Y is locked, X and Z follow the source.
  - Solve analytic 2-bone IK on the leg (UpLeg + Leg) to put the
    ankle there, with Kovar-style knee damping near full extension.
  - Compensate the foot bone's local rotation so its WORLD rotation
    is preserved (heel-toe roll passes through unchanged).

Why Y-only lock instead of full XYZ lock (the previous version):
  When the body shifts forward over a planted foot in monocular video,
  the leg should travel from diagonal → vertical → diagonal. The
  ankle's X/Z position changes during this — that's the natural
  ankle-over-bottom-of-foot arc. A full XYZ lock pins the ankle to
  one place and forces the leg to compensate, distorting the leg
  geometry and causing visible artifacts ("looks like an extra step
  back," "leg stays diagonal when it should be vertical"). Y-only
  lock leaves the ankle's horizontal trajectory alone (= source
  motion) and only enforces the floor contact. Body-over-foot motion
  passes through unchanged.

XZ pinning (ON by default; --no-foot-pin disables):
  Deliberately re-introduces the horizontal constraint, per plant,
  with the safeguards the old always-on XYZ lock lacked. Anchors,
  drift, and release all live in the frame the VIEWER sees: this
  stage runs on the in-place skeleton (Root X/Z locomotion is added
  after cleanup), so with --root-motion the ankle series must first
  add the locomotion back (locomotion_xz) — otherwise a truly
  planted walking foot reads as sliding backward at body speed and
  a pinned foot would be glued to the BODY frame and skate with the
  Root. A fully-covered region (stance + bridged gaps) whose source
  ankle stays within --foot-pin-release of its median gets that
  median as its one anchor, and its frames lerp toward it by
  --foot-pin-strength. A region that drifts farther is no longer
  released outright (that verdict was written for one plant, and the
  detector's regions often span several: a region of small steps
  always failed it, and takes with footwork came out all but
  unpinned). Instead each STILL PIECE of it — the ankle under
  PIN_STILL_SPEED_MPS for PIN_STILL_MIN_SEC — is pinned to its own
  anchor, and the frames between pieces keep the Y-only target, so a
  real slide still comes out intact. If the historical "leg stays
  diagonal" artifact resurfaces on a clip, the strength slider (not
  code) is the first dial.

Pin hand-over:
  A pin ends with the foot some distance from where the source has
  it. That offset used to be given back over the 4 IK blend frames,
  which shows as the foot catching up (up to 4 m/s on real takes).
  It now fades over the step that follows (PIN_HANDOVER_SEC), and
  fades in the same way before a pin starts: the frames get a full-
  weight IK whose target is the source ankle plus the fading offset,
  with the height blending exactly as before. Two pins closer
  together than that crossfade their offsets across the gap.

Travelling feet (upright only):
  The detector's Y-only extension and the time+height bridge both
  cover frames without looking at sideways movement, so a low quick
  step was held at floor height while it travelled (2 m in 2.4 s on
  one take). Covered frames where the foot's REAL movement — the
  locomotion added back whether or not the export carries it, so an
  in-place walk reads the same — is over TRAVEL_SPEED_MPS net across
  a quarter second are dropped from the lock and keep their tracked
  height. A region cut this way is pinned on its still part only,
  so the pin lets go where the foot starts to move, not where the
  lock ends.

Knee direction (upright only):
  The knee's bend direction is carried over to the re-aimed leg
  (_knee_pole_dir) instead of the hip-to-knee vector being projected
  off the new leg line. The projection was harmless while the lock
  only moved the ankle up and down; with the ankle pinned sideways on
  a near-straight leg it turned the knee to follow the pin offset.

Toe floor (upright only):
  The lock holds the ANKLE at its rest height, which is right for a
  flat foot. With the foot pitched toes-down the toe went under the
  floor (3 to 5 cm at the 90th percentile on lively takes). The
  ankle is now held high enough that the toe sits at its own rest
  height: target Y = max(rest ankle Y, rest toe Y - toe's offset
  below the ankle that frame). The foot's world rotation is passed
  through, so the offset measured before the IK still holds after.

  "Upright only": the last two (and the still pieces) are for
  standing contacts. The trunk's tilt from vertical gates them, full
  to UPRIGHT_FULL_DEG and none past UPRIGHT_NONE_DEG, so rolls, falls
  and lying come out as before — Body Grounding runs after this pass
  on the finished skeleton and would otherwise seat the body to the
  changed feet.

Why knee damping is still needed:
  Even with Y-only lock, when Pass 1's body grounding pulls the body
  down during a deep stance, the leg can be forced to extend further
  to keep the foot Y at the floor. Without damping, near full
  extension a small Y change requires a large knee-angle change,
  manifesting as a "knee pop." Kovar's f(x) function smoothly limits
  knee rotation as θ → π. Below ρ=160°, f=1 (no damping); above ρ,
  smoothly tapers to 0 at π.

Bridging close-adjacent plants:
  When two plants of the same foot are within 2*BLEND_FRAMES of each
  other (e.g., a brief mis-detected gap mid-stance), the linear-blend
  in/out at the boundaries would partially restore the original FK
  rotations in the middle of the gap — making the foot briefly rise
  back toward its uneven pre-Pass-2 position. To avoid that, we mark
  short gaps as fully covered (weight=1.0) and let the per-frame X/Z
  target carry the foot smoothly across.

Simplifications kept from earlier revs:
  - No leg stretching (BVH OFFSETs are static; we'd need per-frame
    position channels). At max-reach the ankle clamps and the foot
    sits a cm or two above floor — preferred over knee popping.
  - No phase-3 root reachability (Pass 1 handles body Y).
  - No heel/ball distinction; just the ankle is constrained (at a
    height that keeps the toe on the floor, see "Toe floor"), with
    foot rotation pass-through preserving heel-toe roll.

Floor target Y: rest-pose ankle Y, averaged left/right. Same value
for every plant, every frame — that's what fixes "uneven feet in low
squat" by making both planted ankles target the same height.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .foot_grounding import detect_stances_per_foot
from .bvh_math import quats_xyzw_to_rotmats
from .tracking_repair import _rotmats_to_quats_xyzw, _slerp_quats_xyzw


# ============================================================
# TUNABLES
# ============================================================

# Frames over which the IK adjustment fades into adjacent unconstrained
# frames (Kovar's L4). At 24fps, 4 frames ≈ 0.17s — long enough to hide
# the FK→IK transition, short enough not to lag.
BLEND_FRAMES = 4

# Knee-damping threshold (Kovar's ρ). Above this interior knee angle,
# damping kicks in to prevent the abrupt straightening near θ=π that
# manifests as a knee pop. 160° matches Kovar's recommendation.
KNEE_DAMP_RHO_RAD = np.radians(160.0)

# Recover Glitches horizontal-displacement threshold. When Recover
# Glitches is on, a gap is bridged only if the foot didn't move much
# horizontally between the two adjacent plants — distinguishing a
# tracking misread (foot stayed put, looked like it lifted) from a
# real fast step (foot moved to a new position). 15cm catches typical
# misreads while leaving real steps unmerged. Not exposed as a slider
# (yet); add one if real-world clips need per-clip tuning.
RECOVER_HORIZ_THRESHOLD_M = 0.15

# Still pieces. Inside a region that fails the whole-region pin test,
# a piece is pinned when the ankle's net speed stays under this for at
# least PIN_STILL_MIN_SEC. Net speed = displacement across a short
# centred window (PIN_STILL_HALF_WINDOW_SEC each side) over its
# duration: depth jitter does not add up to net movement, so this is
# far steadier than the frame-to-frame speed. Measured on 23 takes
# (2026-11-30): 0.15 pins less (floor frames held still 77% vs 81%),
# 0.30 pins more (85%) at the cost of more catch-ups.
PIN_STILL_SPEED_MPS = 0.20
PIN_STILL_HALF_WINDOW_SEC = 0.085
PIN_STILL_MIN_SEC = 0.20

# Travelling feet. A covered frame is dropped from the lock when the
# foot's real net speed across TRAVEL_HALF_WINDOW_SEC each side is
# above this, for at least TRAVEL_MIN_FRAMES in a row. 0.5 m/s is
# 12 cm in a quarter second: well above what a planted foot's
# tracking wanders, well below a step. Raising it to 0.7 keeps a few
# more frames of calm takes pinned and gives back part of the knee
# and height jumps this removes (same 23 takes). What is left of a
# covered run after the cut is dropped too when it is shorter than
# COVER_MIN_FRAMES (a 1-2 frame lock between two steps only flickers).
TRAVEL_SPEED_MPS = 0.50
TRAVEL_HALF_WINDOW_SEC = 0.125
TRAVEL_MIN_FRAMES = 2
COVER_MIN_FRAMES = 3

# Pin hand-over: how long a pin's sideways offset takes to fade into
# (or out of) the neighbouring step. 0.33 s is 8 frames at 24 fps,
# about the swing of a quick step. Never shorter than BLEND_FRAMES.
PIN_HANDOVER_SEC = 0.33

# Upright gate for the still pieces, the travelling-feet rule and the
# toe floor: trunk tilt from vertical (hips to neck). Full effect up
# to UPRIGHT_FULL_DEG, none past UPRIGHT_NONE_DEG, eased over time.
# A deep squat or a forward bend stays under 45; rolls, falls and
# lying are past 65.
UPRIGHT_FULL_DEG = 45.0
UPRIGHT_NONE_DEG = 65.0


# Per-leg bone-name spec. Resolved against the pruned skeleton's
# `names` list at runtime.
_LEG_CHAINS = (
    {'side': 'L', 'upper': 'LeftUpLeg', 'lower': 'LeftLeg',
     'foot': 'LeftFoot', 'toe': 'LeftToe', 'foot_y_idx': 0},
    {'side': 'R', 'upper': 'RightUpLeg', 'lower': 'RightLeg',
     'foot': 'RightFoot', 'toe': 'RightToe', 'foot_y_idx': 1},
)

# Top of the trunk for the upright gate, first one the skeleton has.
_TRUNK_TOP_NAMES = ('Neck', 'Spine2', 'Spine1', 'Head')


# ============================================================
# FK helpers (BVH frame: rest = identity, globals = cumulative locals)
# ============================================================

def _local_to_global_bvh(parents, local_rots_frame):
    """Compose local rotations into BVH-frame globals for one frame.

    BVH convention has rest = identity (compute_local_rotations applies
    R0 normalization), so the joint's world rotation is just the
    cumulative composition of locals along the parent chain.
    """
    n_joints = local_rots_frame.shape[0]
    g = np.empty_like(local_rots_frame)
    g[0] = local_rots_frame[0]
    for j in range(1, n_joints):
        p = parents[j]
        g[j] = g[p] @ local_rots_frame[j]
    return g


def _fk_world_positions_bvh(parents, bvh_offsets, globals_frame, root_world):
    """Forward kinematics with a runtime override of the root's world
    position (Hips position channel, post-Pass-1).
    """
    n_joints = len(parents)
    pos = np.zeros((n_joints, 3))
    pos[0] = root_world
    for j in range(1, n_joints):
        p = parents[j]
        pos[j] = pos[p] + globals_frame[p] @ bvh_offsets[j]
    return pos


def _world_rest_positions(parents, bvh_offsets):
    """World rest position of each joint = cumulative bvh_offset sum
    along the parent chain. bvh_offsets[0] for the root is its own
    world rest position (per prune_skeleton convention)."""
    n = len(parents)
    pos = np.zeros((n, 3))
    pos[0] = bvh_offsets[0]
    for j in range(1, n):
        pos[j] = pos[parents[j]] + bvh_offsets[j]
    return pos


def _rotation_between(v1, v2):
    """Minimum rotation matrix taking direction v1 to direction v2.

    Returns identity if either input is too short or they're already
    parallel; returns a 180° rotation around an arbitrary perpendicular
    axis if they're antiparallel.
    """
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return np.eye(3)
    a = v1 / n1
    b = v2 / n2
    cos_t = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if cos_t > 1.0 - 1e-9:
        return np.eye(3)
    if cos_t < -1.0 + 1e-9:
        perp = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(a, np.array([0.0, 1.0, 0.0]))
        perp = perp / np.linalg.norm(perp)
        K = np.array([[0, -perp[2], perp[1]],
                      [perp[2], 0, -perp[0]],
                      [-perp[1], perp[0], 0]])
        return np.eye(3) + 2.0 * (K @ K)
    axis = np.cross(a, b)
    axis = axis / np.linalg.norm(axis)
    angle = np.arccos(cos_t)
    s = np.sin(angle)
    c = np.cos(angle)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _slerp_rotmat(R_a, R_b, t):
    """Slerp between two rotation matrices via quaternions. t=0 → A, t=1 → B."""
    qa = _rotmats_to_quats_xyzw(R_a[None])[0]
    qb = _rotmats_to_quats_xyzw(R_b[None])[0]
    q = _slerp_quats_xyzw(qa, qb, float(t))
    return quats_xyzw_to_rotmats(q[None])[0]


# ============================================================
# Knee damping (Kovar Section 4.4)
# ============================================================

def _alpha_blend(t):
    """Cubic Hermite blend: α(0)=1, α(1)=0, derivatives zero at endpoints.
    Used both for knee damping and for blending IK adjustments out into
    adjacent unconstrained frames."""
    return 2.0 * t**3 - 3.0 * t**2 + 1.0


def _alpha_integral(u):
    """Antiderivative of α(u) = 2u³−3u²+1. ∫α du = u⁴/2 − u³ + u."""
    return u**4 / 2.0 - u**3 + u


def _knee_damp_integral(a, b, rho=KNEE_DAMP_RHO_RAD, pi_=np.pi):
    """∫[a to b] f(x) dx, where f is Kovar's knee-damping function:
        f(x) = 1                  for x < ρ
        f(x) = α((x-ρ)/(π-ρ))     for ρ ≤ x ≤ π
        f(x) = 0                  for x > π
    Always returns a non-negative value (caller signs it for direction).
    """
    if a >= b:
        return 0.0
    const_part = max(0.0, min(b, rho) - max(a, 0.0))
    damped_lo = max(a, rho)
    damped_hi = min(b, pi_)
    damped_part = 0.0
    if damped_hi > damped_lo:
        u_lo = (damped_lo - rho) / (pi_ - rho)
        u_hi = (damped_hi - rho) / (pi_ - rho)
        damped_part = (pi_ - rho) * (_alpha_integral(u_hi) - _alpha_integral(u_lo))
    return const_part + damped_part


def _damped_knee_angle(theta_0, delta_theta):
    """Apply Kovar damping. Reduces the magnitude of the angle change
    when the leg is near full extension (above ρ), in either direction —
    physically, the joint resists big changes near full extension whether
    straightening or folding.
    """
    if delta_theta == 0:
        return theta_0
    target = theta_0 + delta_theta
    if delta_theta > 0:
        return theta_0 + _knee_damp_integral(theta_0, target)
    return theta_0 - _knee_damp_integral(target, theta_0)


# ============================================================
# 2-bone IK with knee damping
# ============================================================

def _solve_2bone_ik_kovar(hip_world, target_world,
                           rest_to_knee, rest_to_ankle,
                           pole_dir, current_knee_angle,
                           R_upper_old_world, R_lower_old_world):
    """Analytic 2-bone IK with Kovar knee damping.

    Returns (R_upper_world, R_lower_world, actual_ankle_world):
    - R_upper_world / R_lower_world: BVH-frame world rotations for the
      upper (hip→knee) and lower (knee→ankle) bones.
    - actual_ankle_world: where the ankle ends up in world space. May
      differ from target_world if the leg is at full reach (we don't
      stretch bones) or if the knee damping reduced the effective angle.

    Bone twist preservation: instead of rebuilding the leg's world
    rotation from rest with `_rotation_between(rest_dir, new_dir)`,
    which has zero twist about the bone axis by construction and
    therefore strips SAM's tracked bone twist (knee bend plane,
    pronation, etc.), we compute the SWING DELTA — the minimum rotation
    from the bone's CURRENT world direction to the new desired
    direction — and left-multiply it onto SAM's current world rotation.
    Foot still lands at the target (the bone now points the right way),
    but everything else SAM tracked about the bone is preserved. Avoids
    visible "leg twist on plant entry/exit" that the rest-rebuild path
    produced when SAM's bend plane disagreed with the rest-pose plane.
    """
    l1 = float(np.linalg.norm(rest_to_knee))
    l2 = float(np.linalg.norm(rest_to_ankle))

    delta = target_world - hip_world
    d_target = float(np.linalg.norm(delta))

    eps = 1e-4
    d_max = (l1 + l2) - eps
    d_min = abs(l1 - l2) + eps

    # Clamp target distance to the reachable annulus. Without leg
    # stretching, this is the best we can do — visually the foot will
    # sit at max-reach instead of at the unreachable target.
    if d_target > d_max:
        d_target = d_max
    if d_target < d_min:
        d_target = d_min

    cos_theta_target = (l1*l1 + l2*l2 - d_target*d_target) / (2.0 * l1 * l2)
    cos_theta_target = float(np.clip(cos_theta_target, -1.0, 1.0))
    theta_target = float(np.arccos(cos_theta_target))

    delta_theta = theta_target - current_knee_angle
    theta_damped = _damped_knee_angle(current_knee_angle, delta_theta)

    cos_theta_damped = float(np.cos(theta_damped))
    d_actual = float(np.sqrt(max(0.0, l1*l1 + l2*l2 - 2.0*l1*l2*cos_theta_damped)))

    if np.linalg.norm(delta) < 1e-6:
        forward = np.array([0.0, -1.0, 0.0])
    else:
        forward = delta / np.linalg.norm(delta)

    actual_ankle = hip_world + d_actual * forward

    pole_proj = pole_dir - np.dot(pole_dir, forward) * forward
    pole_norm = float(np.linalg.norm(pole_proj))
    if pole_norm < 1e-6:
        for fb in (np.array([0.0, 0.0, -1.0]),
                   np.array([1.0, 0.0, 0.0]),
                   np.array([0.0, 1.0, 0.0])):
            cand = fb - np.dot(fb, forward) * forward
            if np.linalg.norm(cand) > 1e-6:
                pole_proj = cand
                break
    pole_proj = pole_proj / np.linalg.norm(pole_proj)

    cos_hip = (l1*l1 + d_actual*d_actual - l2*l2) / (2.0 * l1 * max(d_actual, 1e-9))
    cos_hip = float(np.clip(cos_hip, -1.0, 1.0))
    sin_hip = float(np.sqrt(max(0.0, 1.0 - cos_hip*cos_hip)))

    knee_world = hip_world + l1 * (cos_hip * forward + sin_hip * pole_proj)

    upper_world_dir = knee_world - hip_world
    lower_world_dir = actual_ankle - knee_world

    # Swing-delta IK: redirect each bone with the minimum rotation
    # taking its CURRENT world direction to the new desired direction,
    # applied to SAM's current world rotation. Preserves SAM's bone
    # twist about the new direction.
    rk_norm = float(np.linalg.norm(rest_to_knee))
    ra_norm = float(np.linalg.norm(rest_to_ankle))
    if rk_norm < 1e-9 or ra_norm < 1e-9:
        # Degenerate rest geometry — fall back to rest-rebuild so we
        # still produce a valid rotation rather than blowing up.
        R_upper_world = _rotation_between(rest_to_knee, upper_world_dir)
        R_lower_world = _rotation_between(rest_to_ankle, lower_world_dir)
        return R_upper_world, R_lower_world, actual_ankle

    upper_old_dir = R_upper_old_world @ (rest_to_knee / rk_norm)
    lower_old_dir = R_lower_old_world @ (rest_to_ankle / ra_norm)

    swing_upper = _rotation_between(upper_old_dir, upper_world_dir)
    swing_lower = _rotation_between(lower_old_dir, lower_world_dir)

    R_upper_world = swing_upper @ R_upper_old_world
    R_lower_world = swing_lower @ R_lower_old_world
    return R_upper_world, R_lower_world, actual_ankle


# ============================================================
# Helpers for the pin pieces / travelling feet / upright gate
# ============================================================

def _net_speed(xz, fps, half_sec):
    """Net horizontal speed (m/s) across a short centred window:
    displacement between the frames `half_sec` either side, over the
    time between them. Jitter does not add up to net movement, so
    this is far steadier than the frame-to-frame speed. The window
    shrinks at the ends of the take."""
    n = len(xz)
    half = max(1, int(round(half_sec * fps)))
    idx = np.arange(n)
    a = np.clip(idx - half, 0, n - 1)
    b = np.clip(idx + half, 0, n - 1)
    dist = np.linalg.norm(xz[b] - xz[a], axis=1)
    return dist / np.maximum((b - a) / max(fps, 1e-6), 1e-6)


def _true_runs(mask, min_len=1):
    """(start, end) inclusive index pairs for runs of True at least
    min_len long."""
    runs = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i >= min_len:
                runs.append((i, j - 1))
            i = j
        else:
            i += 1
    return runs


def _upright_weight(tilt_deg, fps):
    """Per-frame 0..1 weight for the standing-contact rules, from the
    trunk's tilt off vertical: 1 up to UPRIGHT_FULL_DEG, 0 past
    UPRIGHT_NONE_DEG, eased over time so a gate that opens mid-take
    does not step."""
    w = np.clip((UPRIGHT_NONE_DEG - tilt_deg)
                / (UPRIGHT_NONE_DEG - UPRIGHT_FULL_DEG), 0.0, 1.0)
    return gaussian_filter1d(w, sigma=max(1.0, 0.1 * fps), mode='nearest')


def _knee_pole_dir(hip_world, knee_world, ankle_world, target_world,
                   upright_w=1.0):
    """Which way the knee should point once the ankle is moved to
    target_world: the pole vector for _solve_2bone_ik_kovar.

    The leg's own bend direction (the knee's offset from the hip-ankle
    line), carried over to the new leg line by the smallest rotation
    between the two. The hip-to-knee vector used to be passed as it
    was and projected off the new leg line inside the solve; on a
    near-straight leg that projection is ruled by how far the TARGET
    was moved, not by the knee: with the ankle pinned 10+ cm from the
    source the knee direction followed the pin offset round (30
    degrees a frame on a real take, a quarter turn of the whole leg on
    an IK rig after retargeting). A dead-straight leg has no bend
    direction to carry and keeps the hip-to-knee vector.

    upright_w (0..1) mixes the two: standing work only, like the other
    1.1.2 rules. On the floor the knees are contact points Body
    Grounding seats the body by, and that stays as it was.
    """
    pole_dir = knee_world - hip_world
    old_line = ankle_world - hip_world
    new_line = target_world - hip_world
    old_len = float(np.linalg.norm(old_line))
    if (upright_w <= 0.0 or old_len <= 1e-6
            or float(np.linalg.norm(new_line)) <= 1e-6):
        return pole_dir
    bend = pole_dir - (np.dot(pole_dir, old_line)
                       / (old_len * old_len)) * old_line
    if float(np.linalg.norm(bend)) <= 1e-4:
        return pole_dir
    carried = _rotation_between(old_line, new_line) @ bend
    # Same length as the vector it stands in for, so the mix across
    # the upright gate is a plain turn.
    carried *= (float(np.linalg.norm(pole_dir))
                / float(np.linalg.norm(carried)))
    return (1.0 - upright_w) * pole_dir + upright_w * carried


# ============================================================
# Per-frame target / weight builder (Y-only lock + gap bridging)
# ============================================================

def _build_per_frame_target_weight(stances, ankle_world_seq, foot_y_series,
                                    floor_y, n_frames,
                                    max_gap_frames, max_lift_m,
                                    recover_glitches, recovery_lift_m,
                                    pin_feet=False, pin_strength=1.0,
                                    pin_release_m=0.20,
                                    locomotion_xz=None,
                                    fps=24.0, toe_off_y=None,
                                    rest_toe_y=None, upright=None,
                                    travel_xz=None):
    """For one leg, build (n_frames, 3) target and (n_frames,) weight.

    Y-only lock: target = (current X, held Y, current Z) per frame.
    The held Y is floor_y, raised where needed to keep the toe at its
    own rest height (toe_off_y / rest_toe_y; see "Toe floor" in the
    module docstring). With pin_feet, pinned spans additionally pull
    X/Z toward an anchor (step 3 below).
    Plant frames get weight=1.0; gaps between adjacent plants get
    bridged (also weight=1.0) under either condition:

      Time + height: gap_frames ≤ max_gap_frames  AND
                     max(foot_y in gap) - floor_y ≤ max_lift_m
                     (catches tiny detection blips with low foot lift)

      Recover Glitches: max(foot_y in gap) - floor_y ≤ recovery_lift_m
                        AND foot didn't move much horizontally
                        (catches longer SAM misreads where the foot
                        stayed put but velocity blipped)

    Covered frames where the foot is clearly travelling are then
    dropped again ("Travelling feet" in the module docstring).
    Other near-plant frames get cubic-blended weight in [0, 1].

    fps:        take frame rate (the speed tests and the hand-over
                length are in seconds).
    toe_off_y:  (n_frames,) toe Y minus ankle Y in world, before the
                IK, or None to hold the ankle at floor_y always.
    rest_toe_y: the toe's rest height (with toe_off_y).
    upright:    (n_frames,) 0..1 weight from _upright_weight, or None
                to treat every frame as upright.
    travel_xz:  (n_frames, 2) the take's locomotion, added to the
                ankle for the travelling test whether or not the
                export carries it. None falls back to locomotion_xz.

    Returns (target, weight, n_bridged, pin_info, n_freed). pin_info
    is a per-covered-region list of (kind, max_drift_m), kind being
    'pinned' (whole region, one anchor), 'trimmed' (the same, on the
    still part of a region the travelling test cut), 'N piece(s)'
    (still pieces of a region past the release distance) or
    'released' — empty when pin_feet is off. n_freed is how many
    covered frames the travelling test dropped.
    """
    target = np.zeros((n_frames, 3))
    weight = np.zeros(n_frames)
    if not stances:
        return target, weight, 0, [], 0

    sorted_stances = sorted(stances, key=lambda s: s[0])

    # Height the ankle is held at: floor_y for a flat foot, higher by
    # however far the toe would otherwise go under its own rest height
    # (standing contacts only — the gate takes it out for floor work).
    target_y = np.full(n_frames, floor_y)
    if toe_off_y is not None and rest_toe_y is not None:
        raise_y = np.maximum(0.0, (rest_toe_y - toe_off_y) - floor_y)
        if upright is not None:
            raise_y = raise_y * upright
        target_y = floor_y + raise_y

    # Mark which frames are "fully covered" (weight=1.0).
    # Plant frames first, then bridge gaps between adjacent plants.
    covered = np.zeros(n_frames, dtype=bool)
    for s_start, s_end in sorted_stances:
        covered[s_start:s_end + 1] = True

    n_bridged = 0
    for i in range(len(sorted_stances) - 1):
        a_start, a_end = sorted_stances[i]
        b_start, b_end = sorted_stances[i + 1]
        gap_size = b_start - a_end - 1
        if gap_size <= 0:
            continue
        # Foot lift in the gap, used by both bridging conditions.
        gap_max_lift = (
            float(np.max(foot_y_series[a_end + 1:b_start])) - floor_y
        )
        # Time+height: short gap with low foot lift.
        if gap_size <= max_gap_frames and gap_max_lift <= max_lift_m:
            covered[a_end + 1:b_start] = True
            n_bridged += 1
            continue
        # Recover Glitches: any gap, low foot lift, low horizontal motion.
        if recover_glitches and gap_max_lift <= recovery_lift_m:
            # Horizontal displacement between A's last frame and B's
            # first frame (X/Z only — Y is floor-locked).
            a_xz = ankle_world_seq[a_end][[0, 2]]
            b_xz = ankle_world_seq[b_start][[0, 2]]
            horiz_disp = float(np.linalg.norm(b_xz - a_xz))
            if horiz_disp <= RECOVER_HORIZ_THRESHOLD_M:
                covered[a_end + 1:b_start] = True
                n_bridged += 1

    # Travelling feet: drop covered frames where the foot is clearly
    # on the move. Judged on the foot's REAL movement (travel_xz is
    # the locomotion, passed whether or not the export carries it), so
    # an in-place export does not read a planted walking foot as
    # travelling backwards under the body. cut_frames remembers where
    # the lock was taken away: the pin step trims a region's anchor
    # span on that side.
    if travel_xz is not None:
        real_xz = ankle_world_seq[:, (0, 2)] + travel_xz
    elif locomotion_xz is None:
        real_xz = ankle_world_seq[:, (0, 2)]
    else:
        real_xz = ankle_world_seq[:, (0, 2)] + locomotion_xz
    travelling = (_net_speed(real_xz, fps, TRAVEL_HALF_WINDOW_SEC)
                  > TRAVEL_SPEED_MPS)
    if upright is not None:
        travelling &= upright > 0.5
    freed = np.zeros(n_frames, dtype=bool)
    for a, b in _true_runs(travelling, TRAVEL_MIN_FRAMES):
        freed[a:b + 1] = True
    n_covered_before = int(covered.sum())
    cut_frames = freed & covered
    covered &= ~freed
    for a, b in _true_runs(covered, 1):
        if b - a + 1 < COVER_MIN_FRAMES:
            covered[a:b + 1] = False
    n_freed = n_covered_before - int(covered.sum())

    # Step 1: full-weight Y-only-lock targets on covered frames.
    for f in range(n_frames):
        if covered[f]:
            target[f] = ankle_world_seq[f].copy()
            target[f, 1] = target_y[f]
            weight[f] = 1.0

    # Step 2: cubic blends on each side of each covered region.
    # Find covered regions (contiguous runs of True).
    regions = _true_runs(covered, 1)

    for r_start, r_end in regions:
        # Backward blend (frames before r_start)
        for k in range(1, BLEND_FRAMES + 1):
            f = r_start - k
            if f < 0 or covered[f]:
                break
            w = _alpha_blend(k / (BLEND_FRAMES + 1.0))
            if w > weight[f]:
                target[f] = ankle_world_seq[f].copy()
                target[f, 1] = target_y[f]
                weight[f] = w
        # Forward blend (frames after r_end)
        for k in range(1, BLEND_FRAMES + 1):
            f = r_end + k
            if f >= n_frames or covered[f]:
                break
            w = _alpha_blend(k / (BLEND_FRAMES + 1.0))
            if w > weight[f]:
                target[f] = ankle_world_seq[f].copy()
                target[f, 1] = target_y[f]
                weight[f] = w

    # Step 3: optional XZ pinning (on by default; --no-foot-pin).
    # Pinned SPANS each hold one anchor; between spans the sideways
    # offset fades over the step (the hand-over). Pin-off keeps the
    # Y-only targets built above.
    pin_info = []
    if pin_feet:
        s = float(np.clip(pin_strength, 0.0, 1.0))
        # Viewer-frame ankle XZ: this stage's skeleton is in-place
        # (Root locomotion is added AFTER cleanup), so with
        # --root-motion the locomotion must be added back before
        # anchoring — otherwise a planted walking foot reads as
        # sliding backward at body speed and a pinned foot skates
        # along with the Root. The offsets below are viewer-frame
        # deltas, so adding them to the cleanup-frame ankle lands it
        # at the anchor on screen.
        if locomotion_xz is None:
            world_xz = ankle_world_seq[:, (0, 2)]
        else:
            world_xz = ankle_world_seq[:, (0, 2)] + locomotion_xz
        still_speed = _net_speed(world_xz, fps, PIN_STILL_HALF_WINDOW_SEC)
        min_piece = max(3, int(round(PIN_STILL_MIN_SEC * fps)))
        n_handover = max(BLEND_FRAMES, int(round(PIN_HANDOVER_SEC * fps)))

        def _drift(a, b, anchor):
            return float(np.hypot(world_xz[a:b + 1, 0] - anchor[0],
                                  world_xz[a:b + 1, 1] - anchor[1]).max())

        spans = []      # (first frame, last frame, anchor XZ)
        for r_start, r_end in regions:
            anchor = np.median(world_xz[r_start:r_end + 1], axis=0)
            max_drift = _drift(r_start, r_end, anchor)
            if max_drift <= pin_release_m:
                # One plant: one anchor for the whole region. Where
                # the travelling test took the lock away next to it,
                # the foot is already speeding up (or still slowing
                # down) at that end, so the span stops at the still
                # part and the hand-over starts there.
                a, b = r_start, r_end
                cut_before = r_start > 0 and cut_frames[r_start - 1]
                cut_after = (r_end < n_frames - 1
                             and cut_frames[r_end + 1])
                if cut_before:
                    while a < b and still_speed[a] >= PIN_STILL_SPEED_MPS:
                        a += 1
                if cut_after:
                    while b > a and still_speed[b] >= PIN_STILL_SPEED_MPS:
                        b -= 1
                if cut_before or cut_after:
                    if b - a + 1 < min_piece:
                        pin_info.append(('released', max_drift))
                        continue
                    anchor = np.median(world_xz[a:b + 1], axis=0)
                    pin_info.append(('trimmed', max_drift))
                else:
                    pin_info.append(('pinned', max_drift))
                spans.append((a, b, anchor))
                continue
            # Past the release distance: the region holds more than
            # one plant (or a real slide). Pin its still pieces, each
            # to its own anchor and each held to the same release
            # distance; what lies between them keeps the Y-only
            # target. Standing contacts only.
            n_pieces = 0
            for a, b in _true_runs(
                    still_speed[r_start:r_end + 1] < PIN_STILL_SPEED_MPS,
                    min_piece):
                a += r_start
                b += r_start
                if (upright is not None
                        and float(np.mean(upright[a:b + 1])) < 0.5):
                    continue
                piece_anchor = np.median(world_xz[a:b + 1], axis=0)
                if _drift(a, b, piece_anchor) > pin_release_m:
                    continue
                spans.append((a, b, piece_anchor))
                n_pieces += 1
            pin_info.append((f"{n_pieces} piece(s)" if n_pieces
                             else 'released', max_drift))
        spans.sort(key=lambda span: span[0])

        # The sideways offset per frame: anchor minus source on a
        # span, faded between spans.
        offset = np.zeros((n_frames, 2))
        for a, b, anchor in spans:
            offset[a:b + 1] = s * (anchor[None, :] - world_xz[a:b + 1])
        gaps = []       # (first, last, offset before or None, after or None)
        if spans:
            if spans[0][0] > 0:
                gaps.append((0, spans[0][0] - 1, None,
                             offset[spans[0][0]].copy()))
            for i in range(len(spans) - 1):
                gaps.append((spans[i][1] + 1, spans[i + 1][0] - 1,
                             offset[spans[i][1]].copy(),
                             offset[spans[i + 1][0]].copy()))
            if spans[-1][1] < n_frames - 1:
                gaps.append((spans[-1][1] + 1, n_frames - 1,
                             offset[spans[-1][1]].copy(), None))
        for g_start, g_end, off_a, off_b in gaps:
            gap_len = g_end - g_start + 1
            if gap_len <= 0:
                continue
            for i, f in enumerate(range(g_start, g_end + 1)):
                if (off_a is not None and off_b is not None
                        and gap_len < 2 * n_handover):
                    # Two pins closer than two hand-overs: crossfade
                    # one offset into the other across the gap.
                    u = (i + 1.0) / (gap_len + 1.0)
                    t = u * u * (3.0 - 2.0 * u)
                    offset[f] = (1.0 - t) * off_a + t * off_b
                    continue
                k_a = i + 1             # frames after the pin before
                k_b = gap_len - i       # frames before the pin after
                fade = np.zeros(2)
                if off_a is not None and k_a <= n_handover:
                    fade += _alpha_blend(k_a / (n_handover + 1.0)) * off_a
                if off_b is not None and k_b <= n_handover:
                    fade += _alpha_blend(k_b / (n_handover + 1.0)) * off_b
                offset[f] = fade

        # Apply. A covered frame already has full weight and the held
        # height; a frame outside the lock gets a full-weight IK whose
        # height blends exactly as its blend weight did (source height
        # where it had none), so only the sideways hand-over is new.
        for f in range(n_frames):
            if np.hypot(offset[f, 0], offset[f, 1]) < 1e-4:
                continue
            if covered[f]:
                target[f, 0] += offset[f, 0]
                target[f, 2] += offset[f, 1]
            else:
                y = ankle_world_seq[f, 1] + weight[f] * (
                    target_y[f] - ankle_world_seq[f, 1])
                target[f] = (ankle_world_seq[f, 0] + offset[f, 0], y,
                             ankle_world_seq[f, 2] + offset[f, 1])
                weight[f] = 1.0

    return target, weight, n_bridged, pin_info, n_freed


# ============================================================
# Main entrypoint
# ============================================================

def apply_footskate_cleanup(parents, bvh_offsets, local_rots, hips_pos,
                             names, joint_coords, translation, fps,
                             sensitivity=0.5, max_gap_sec=0.33,
                             max_lift_m=0.10, recover_glitches=False,
                             recovery_lift_m=0.15, pin_feet=False,
                             pin_strength=1.0, pin_release_m=0.20,
                             pin_locomotion_xz=None,
                             robust_floor=False,
                             local_height_base=False,
                             progress_range=None, valid_feet=None):
    """Modify `local_rots` in place: replace leg rotations during
    detected foot plants with Y-only-locked 2-bone IK + knee damping.

    parents:           (K,) parent indices in the pruned skeleton.
    bvh_offsets:       (K, 3) world-aligned rest deltas (post-prune).
    local_rots:        (n_frames, K, 3, 3) post-Savitzky-Golay rotations.
                       MODIFIED IN PLACE.
    hips_pos:          (n_frames, 3) Hips world position with Pass 1
                       body grounding already applied.
    names:             (K,) bone names (post-prune index order).
    joint_coords:      (n_frames, n_sam_joints, 3) — fed to Pass 1's
                       detect_stances_per_foot for stance lists.
    translation:       (n_frames, 3) — same as Pass 1.
    fps:               float.
    sensitivity:       0..1, mapped to (V, H, MIN) thresholds in
                       foot_grounding.sensitivity_to_thresholds.
    max_gap_sec:       seconds. Adjacent plants closer than this in
                       time are considered for time+height bridging.
    max_lift_m:        meters. Time+height bridging requires the foot
                       to stay below this height above floor in the gap.
    recover_glitches:  if True, also bridge longer gaps where the foot
                       stayed below recovery_lift_m AND didn't move much
                       horizontally (catches longer SAM misreads).
    recovery_lift_m:   meters. Lift cap for the Recover Glitches path.
    pin_feet:          if True, pin each covered region's ankle X/Z to
                       its median anchor (see module docstring / step 3
                       of _build_per_frame_target_weight). False keeps
                       the Y-only targets byte-identical.
    pin_strength:      0..1 lerp toward the anchor on pinned frames.
    pin_release_m:     meters. How far the source ankle may drift from
                       a pin's anchor: a region within it is pinned
                       whole, one past it is pinned by its still pieces
                       (each held to the same limit).
    pin_locomotion_xz: (n_frames, 2) X/Z the synthetic Root will add
                       AFTER cleanup (i.e. translation[:, (0, 2)] when
                       --root-motion is set), or None when the output
                       is in-place. Pin anchors/release measure drift
                       in the viewer's frame — see module docstring.
    robust_floor:      passed through to detect_stances_per_foot so the
                       stance detector's height cap matches Pass 1's
                       (see foot_grounding.ROBUST_FLOOR_PERCENTILE).
    local_height_base: passed through to detect_stances_per_foot;
                       set by Feet-Define-the-Floor mode so this
                       pass's stances match the ones that built the
                       vertical channel.
    progress_range:    optional (lo, hi) percentage span to emit
                       `[PROGRESS pct] msg` markers into. If None, no
                       progress markers are emitted (back-compat for
                       direct callers / tests).
    """
    def _emit(local_frac, msg):
        if not progress_range:
            return
        lo, hi = progress_range
        pct = lo + max(0.0, min(1.0, local_frac)) * (hi - lo)
        print(f"[PROGRESS {int(pct)}] {msg}", flush=True)

    n_frames = local_rots.shape[0]
    if n_frames < 2:
        return

    left_stances, right_stances, foot_y = detect_stances_per_foot(
        joint_coords, translation, fps, sensitivity=sensitivity,
        robust_floor=robust_floor, local_height_base=local_height_base,
        valid_feet=valid_feet)
    if not left_stances and not right_stances:
        print("       Footskate cleanup: no plants detected, skipping")
        return

    # Convert max_gap_sec to frames using the take's fps so the
    # threshold is framerate-independent.
    max_gap_frames = max(1, int(round(max_gap_sec * max(fps, 1.0))))

    chains = []
    for ch in _LEG_CHAINS:
        try:
            up_idx = names.index(ch['upper'])
            lo_idx = names.index(ch['lower'])
            ft_idx = names.index(ch['foot'])
            toe_idx = names.index(ch['toe']) if ch['toe'] in names else -1
        except ValueError:
            print(f"       Footskate cleanup: skipping {ch['side']} chain "
                  f"({ch['upper']}/{ch['lower']}/{ch['foot']} "
                  f"not in skeleton)")
            continue
        chains.append({
            'side': ch['side'],
            'up_idx': up_idx, 'lo_idx': lo_idx, 'ft_idx': ft_idx,
            'toe_idx': toe_idx,
            'foot_y_idx': ch['foot_y_idx'],
            'stances': left_stances if ch['side'] == 'L' else right_stances,
        })
    if not chains:
        return

    # Floor target Y: rest-pose ankle Y in world, averaged L+R. Same
    # for every plant, every frame — fixes uneven feet during simul-
    # taneous plants by giving both ankles the same Y target.
    world_rest = _world_rest_positions(parents, bvh_offsets)
    rest_ankle_ys = [world_rest[c['ft_idx']][1] for c in chains]
    floor_y = float(np.mean(rest_ankle_ys))
    # Toe floor: the toe's own rest height, same averaging. None when
    # the skeleton has no toe joints (the toe rule is then off).
    rest_toe_ys = [world_rest[c['toe_idx']][1] for c in chains
                   if c['toe_idx'] >= 0]
    rest_toe_y = float(np.mean(rest_toe_ys)) if rest_toe_ys else None
    # Upright gate: trunk joints, and the foot's real movement for the
    # travelling test (the locomotion, whether the export carries it
    # or not).
    hips_idx = names.index('Hips') if 'Hips' in names else -1
    top_idx = next((names.index(nm) for nm in _TRUNK_TOP_NAMES
                    if nm in names), -1)
    travel_xz = np.asarray(translation[:, (0, 2)], dtype=np.float64)

    rg_str = "ON" if recover_glitches else "off"
    print(f"       Footskate cleanup: {len(left_stances)} L + "
          f"{len(right_stances)} R plants, "
          f"floor_target_y={floor_y*100:+.1f}cm "
          f"(sens={sensitivity:.2f}, max_gap={max_gap_sec:.2f}s/"
          f"{max_gap_frames}f, max_lift={max_lift_m*100:.0f}cm, "
          f"recover_glitches={rg_str}, "
          f"recovery_lift={recovery_lift_m*100:.0f}cm, "
          f"pin={'on' if pin_feet else 'off'})")

    n_modified = 0
    # Total per-frame passes for progress accounting: each active leg
    # chain runs a pre-compute pass and an IK-apply pass.
    active_chains = [c for c in chains if c['stances']]
    n_passes = max(1, len(active_chains) * 2)
    pass_idx = 0
    # Tick at most ~20 times per per-frame loop to keep stdout chatter low.
    tick_every = max(1, n_frames // 20)

    for ch in chains:
        if not ch['stances']:
            continue

        # Pre-compute ankle world positions for this leg using the
        # CURRENT (pre-IK) local_rots. The X/Z components are used as
        # the per-frame target — Y-only lock means we don't average
        # or fix the horizontal position; we follow the source's
        # natural ankle trajectory and only enforce floor Y.
        ankle_world_seq = np.zeros((n_frames, 3))
        # Toe's height relative to the ankle (the IK keeps the foot's
        # world rotation, so this holds after it too), and the trunk's
        # tilt from vertical, both from the same FK pass.
        toe_off_y = np.zeros(n_frames) if ch['toe_idx'] >= 0 else None
        tilt_deg = np.zeros(n_frames)
        for f in range(n_frames):
            globals_f = _local_to_global_bvh(parents, local_rots[f])
            wpos = _fk_world_positions_bvh(
                parents, bvh_offsets, globals_f, hips_pos[f])
            ankle_world_seq[f] = wpos[ch['ft_idx']]
            if toe_off_y is not None:
                toe_off_y[f] = wpos[ch['toe_idx']][1] - wpos[ch['ft_idx']][1]
            if hips_idx >= 0 and top_idx >= 0:
                spine = wpos[top_idx] - wpos[hips_idx]
                tilt_deg[f] = np.degrees(np.arccos(np.clip(
                    spine[1] / max(float(np.linalg.norm(spine)), 1e-9),
                    -1.0, 1.0)))
            if f % tick_every == 0:
                _emit((pass_idx + (f / max(n_frames, 1))) / n_passes,
                      f"Footskate {ch['side']}: FK pre-compute")
        pass_idx += 1

        # Per-leg foot Y series (smoothed bottom-of-foot from Pass 1's
        # detection — used for the gap-lift checks during bridging).
        leg_foot_y = foot_y[:, ch['foot_y_idx']]

        upright = _upright_weight(tilt_deg, fps)
        target, weight, n_bridged, pin_info, n_freed = \
            _build_per_frame_target_weight(
                ch['stances'], ankle_world_seq, leg_foot_y, floor_y,
                n_frames, max_gap_frames, max_lift_m,
                recover_glitches, recovery_lift_m,
                pin_feet=pin_feet, pin_strength=pin_strength,
                pin_release_m=pin_release_m,
                locomotion_xz=pin_locomotion_xz,
                fps=fps, toe_off_y=toe_off_y, rest_toe_y=rest_toe_y,
                upright=upright, travel_xz=travel_xz)

        sorted_stances = sorted(ch['stances'], key=lambda s: s[0])
        plant_log = ", ".join(f"f={s}..{e}" for s, e in sorted_stances)
        bridged_log = f"; bridged {n_bridged} gap(s)" if n_bridged else ""
        freed_log = (f"; freed {n_freed} travelling frame(s)"
                     if n_freed else "")
        print(f"         {ch['side']} plants: {plant_log}{bridged_log}"
              f"{freed_log}")
        if pin_feet:
            n_pinned = sum(1 for kind, _ in pin_info
                           if kind in ('pinned', 'trimmed'))
            n_pieces = sum(int(kind.split()[0]) for kind, _ in pin_info
                           if kind.endswith('piece(s)'))
            n_released = sum(1 for kind, _ in pin_info
                             if kind == 'released')
            detail = ", ".join(f"{kind} {d*100:.1f}cm"
                               for kind, d in pin_info)
            print(f"         {ch['side']} pin ({n_pinned} pinned, "
                  f"{n_pieces} still piece(s), {n_released} released, "
                  f"release={pin_release_m*100:.0f}cm): {detail}")

        # Apply IK + slerp blend per frame.
        for f in range(n_frames):
            if f % tick_every == 0:
                _emit((pass_idx + (f / max(n_frames, 1))) / n_passes,
                      f"Footskate {ch['side']}: IK apply")
            w = float(weight[f])
            if w <= 0.0:
                continue

            globals_f = _local_to_global_bvh(parents, local_rots[f])
            world_pos_f = _fk_world_positions_bvh(
                parents, bvh_offsets, globals_f, hips_pos[f])
            hip_world = world_pos_f[ch['up_idx']]
            current_knee = world_pos_f[ch['lo_idx']]
            current_ankle = world_pos_f[ch['ft_idx']]

            v_knee_to_hip = hip_world - current_knee
            v_knee_to_ankle = current_ankle - current_knee
            l1_curr = float(np.linalg.norm(v_knee_to_hip))
            l2_curr = float(np.linalg.norm(v_knee_to_ankle))
            if l1_curr < 1e-6 or l2_curr < 1e-6:
                continue
            cos_knee = float(np.clip(
                np.dot(v_knee_to_hip, v_knee_to_ankle) / (l1_curr * l2_curr),
                -1.0, 1.0))
            current_knee_angle = float(np.arccos(cos_knee))

            target_ankle = target[f]

            pole_dir = _knee_pole_dir(hip_world, current_knee,
                                      current_ankle, target_ankle,
                                      float(upright[f]))

            R_upper_world, R_lower_world, _ = _solve_2bone_ik_kovar(
                hip_world, target_ankle,
                bvh_offsets[ch['lo_idx']], bvh_offsets[ch['ft_idx']],
                pole_dir, current_knee_angle,
                globals_f[ch['up_idx']], globals_f[ch['lo_idx']])

            hip_parent_idx = parents[ch['up_idx']]
            R_hip_global = globals_f[hip_parent_idx]
            R_upper_local_new = R_hip_global.T @ R_upper_world
            R_lower_local_new = R_upper_world.T @ R_lower_world

            # Foot compensation: preserve the foot bone's WORLD rotation
            # across the leg-rotation change (keeps heel-toe roll).
            R_lower_world_old = globals_f[ch['lo_idx']]
            local_foot_old = local_rots[f, ch['ft_idx']]
            R_foot_local_new = (R_lower_world.T @ R_lower_world_old
                                @ local_foot_old)

            if w >= 1.0:
                local_rots[f, ch['up_idx']] = R_upper_local_new
                local_rots[f, ch['lo_idx']] = R_lower_local_new
                local_rots[f, ch['ft_idx']] = R_foot_local_new
            else:
                local_rots[f, ch['up_idx']] = _slerp_rotmat(
                    local_rots[f, ch['up_idx']], R_upper_local_new, w)
                local_rots[f, ch['lo_idx']] = _slerp_rotmat(
                    local_rots[f, ch['lo_idx']], R_lower_local_new, w)
                local_rots[f, ch['ft_idx']] = _slerp_rotmat(
                    local_rots[f, ch['ft_idx']], R_foot_local_new, w)
            n_modified += 1
        pass_idx += 1

    print(f"       Footskate cleanup: modified {n_modified} frame-foot pairs")

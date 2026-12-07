"""Offline v1 geometry observation contract (actor72+10 / critic78+10).

No simulator imports or fitted normalization. Inputs are metres in a common world
frame, with native link poses and local collision-bound spheres. Spheres must
already enclose their actual collision geometry; this function cannot certify
that provenance. Clearances are conservative capsule/sphere proxies, not actual
mesh clearances. The caller owns frozen wood and the actual palm/index1/middle1
bound association. Positive yaw matches policy_frame.rotate_vectors.
"""
import math

SCHEMA = "parent_capsule_geometry10_v1"
FEATURE_COUNT = 10
LINK_ORDER = ("palm", "index1", "middle1")
ACTOR_SIZE = 82
CRITIC_SIZE = 88


def _vector(value, size, name):
    try:
        result = tuple(float(x) for x in value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid {name}") from exc
    if len(result) != size or not all(math.isfinite(x) for x in result):
        raise ValueError(f"Invalid {name}: expected finite shape ({size},)")
    return result


def _rows(value, width, name):
    try:
        return tuple(_vector(row, width, name) for row in value)
    except TypeError as exc:
        raise ValueError(f"Invalid {name}") from exc


def _distance(point, start, end):
    delta = tuple(b-a for a, b in zip(start, end))
    length = math.dist(start, end)
    direction = tuple(d/length for d in delta)
    projection = sum((p-a)*d for p, a, d in zip(point, start, direction))
    if not math.isfinite(projection):
        raise ValueError("Nonfinite distance arithmetic")
    along = max(0., min(length, projection))
    return math.dist(point, tuple(a+along*d for a, d in zip(start, direction)))


def _rotate(point, quaternion):
    x, y, z, w = quaternion
    # q v q^-1 for unit xyzw native link orientation.
    vx, vy, vz = point
    tx, ty, tz = 2*(y*vz-z*vy), 2*(z*vx-x*vz), 2*(x*vy-y*vx)
    return (vx+w*tx+y*tz-z*ty, vy+w*ty+z*tx-x*tz, vz+w*tz+x*ty-y*tx)


def build_geometry_features(*, link_positions_world, link_quaternions_xyzw_world,
                            collision_bound_centers_local, collision_bound_radii,
                            branches_world, parent_branch_index, policy_yaw_degrees):
    """Return exactly ten finite scalars, failing on missing/invalid geometry.

    Link arrays are exactly (3,3), (3,4), (3,3), (3,), in LINK_ORDER.
    ``branches_world`` is a nonempty sequence of frozen physical branch mappings
    with start/end (3,), radius_start/radius_end. Parent index selects one known
    branch in that same sequence. All poses and wood share world metres. Palm
    origin (row 0) anchors endpoints; clearance uses rotated local bound centers,
    never link origins. Quaternion norms must be unit within 1e-6.

    Order: parent start xyz /1m, end xyz /1m in positive policy yaw frame;
    max parent endpoint radius /.1m; nearest wood clearance for three bounds
    /.1m clipped to [-1,1]. No neighbor-fruit geometry is included.
    """
    positions = _rows(link_positions_world, 3, "link positions")
    rotations = _rows(link_quaternions_xyzw_world, 4, "link quaternions")
    centers = _rows(collision_bound_centers_local, 3, "local bound centers")
    radii = _vector(collision_bound_radii, 3, "bound radii")
    if any(len(rows) != 3 for rows in (positions, rotations, centers)) or any(r < 0 for r in radii):
        raise ValueError("Expected three link poses and nonnegative bound radii")
    if any(abs(sum(x*x for x in q)-1.) > 1e-6 for q in rotations):
        raise ValueError("Native link quaternions must be unit xyzw")
    try:
        yaw = float(policy_yaw_degrees)
        branches = tuple(branches_world)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid yaw or branches") from exc
    if not math.isfinite(yaw) or not branches:
        raise ValueError("Finite yaw and nonempty frozen wood required")
    if type(parent_branch_index) is not int or not 0 <= parent_branch_index < len(branches):
        raise ValueError("Invalid parent branch index")
    capsules = []
    for branch in branches:
        try:
            a, b = (_vector(branch[key], 3, key) for key in ("start", "end"))
            rs = _vector((branch["radius_start"], branch["radius_end"]), 2, "wood radii")
        except (KeyError, TypeError) as exc:
            raise ValueError("Missing frozen branch geometry") from exc
        if min(rs) < 0 or not 0 < math.dist(a, b) < math.inf:
            raise ValueError("Wood requires nonnegative radii and nonzero length")
        capsules.append((a, b, max(rs)))
    a, b, radius = capsules[parent_branch_index]
    angle = math.radians(yaw)
    c, s = math.cos(angle), math.sin(angle)
    features = []
    for endpoint in (a, b):
        x, y, z = (v-p for v, p in zip(endpoint, positions[0]))
        features.extend((c*x-s*y, s*x+c*y, z))
    features.append(radius/.1)
    for pose, quaternion, local_center, bound_radius in zip(positions, rotations, centers, radii):
        center = tuple(p+v for p, v in zip(pose, _rotate(local_center, quaternion)))
        if not all(math.isfinite(v) for v in center):
            raise ValueError("Nonfinite transformed bound center")
        gaps = tuple(_distance(center, a, b)-r-bound_radius for a, b, r in capsules)
        if not all(math.isfinite(v) for v in gaps):
            raise ValueError("Nonfinite clearance arithmetic")
        gap = min(gaps)
        features.append(max(-1., min(1., gap/.1)))
    if not all(math.isfinite(x) for x in features):
        raise ValueError("Geometry arithmetic produced nonfinite features")
    return tuple(features)

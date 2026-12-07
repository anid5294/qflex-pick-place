"""SDK-free full-inventory/mounted-basket enclosure screen; never admission."""
import itertools
import math
from ..dense_initial_layout import box_distance, segment_box_distance
from ..mounted_basket_verifier import rotate
from ..orchard_mounted_basket import build_basket_plan


def screen_mounted_inventory(spec, basket_pose, inventory, branches, *, margin_m=.005):
    """Check all fruit, stems and wood against the five actual basket shapes.

    Pose must be measured or explicitly prospective; caller retains provenance.
    AABB/capsule warnings are conservative, not proof of mesh intersection.
    No pose search, mutation, physics, runtime imports or eligibility promotion.
    """
    if not math.isfinite(margin_m) or margin_m < 0:
        raise ValueError('Nonnegative finite clearance required')
    position = basket_pose['position_w_m']; quat = basket_pose['orientation_xyzw']
    if (len(position) != 3 or len(quat) != 4 or
        not all(math.isfinite(x) for x in [*position, *quat]) or
        abs(sum(x*x for x in quat)-1) > 1e-5):
        raise ValueError('Finite rigid basket pose required')
    plan = build_basket_plan(spec)
    if plan is None or not inventory or not branches:
        raise ValueError('Enabled mount, complete inventory and branches required')
    ids = [r['target_id'] for r in inventory]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate fruit identity')
    inverse = [-quat[0], -quat[1], -quat[2], quat[3]]
    def local(p):
        return rotate(inverse, [x-y for x,y in zip(p,position)])
    def bounds(points):
        return ([min(p[i] for p in points) for i in range(3)],
                [max(p[i] for p in points) for i in range(3)])
    rows = []
    for shape in plan['shapes']:
        c = shape['position_b_m']; h = [v/2 for v in shape['size_m']]
        low, high = [v-d for v,d in zip(c,h)], [v+d for v,d in zip(c,h)]
        for item in inventory:
            fruit = item['fruit']; center = fruit['center']; half = fruit['half_extents']
            if len(center)!=3 or len(half)!=3 or not all(math.isfinite(v) for v in [*center,*half]) or min(half)<=0:
                raise ValueError('Finite physical fruit geometry required')
            corners = [local(p) for p in itertools.product(*[(v-d,v+d) for v,d in zip(center,half)])]
            distance = box_distance(bounds(corners),(low,high))
            rows.append(dict(kind='fruit', identity=item['target_id'], shape=shape['path'], gap_lower_bound_m=distance))
            anchor = fruit['anchor']; bottom = [anchor[0],anchor[1],anchor[2]-fruit['stem_length']]
            distance = segment_box_distance(local(anchor),local(bottom),low,high)-.003
            rows.append(dict(kind='stem',identity=item['target_id'],shape=shape['path'],gap_lower_bound_m=distance))
        for branch in branches:
            distance = segment_box_distance(local(branch['start']),local(branch['end']),low,high)-max(branch['radius_start'],branch['radius_end'])
            rows.append(dict(kind='wood',identity=str(branch['id']),shape=shape['path'],gap_lower_bound_m=distance))
    warnings = [r for r in rows if r['gap_lower_bound_m'] < margin_m]
    return dict(schema='full_inventory_mounted_enclosure_screen_v1', fruit_count=len(inventory),
                checked_pairs=len(rows), minimum_clearance_m=margin_m, warnings=warnings,
                enclosure_clear=not warnings, native_validated=False, training_eligible=False,
                scope='Conservative boxes/capsules; warnings need physical inspection, clearance is not reach or native admission')

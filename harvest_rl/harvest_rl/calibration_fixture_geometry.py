"""Rigid reorientation of an isolated native capped branch, never task geometry.

The two ordered rings must be the native 16-sided straight prism. No mesh points,
scales, collision materials or probe dynamics are changed. Returned matrix uses
USD/Gf row-vector convention and maps source-world coordinates into the cell.
"""
import math


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def _unit(a):
    length = math.sqrt(_dot(a, a))
    if length < 1e-8:
        raise ValueError('Degenerate branch geometry')
    return tuple(x/length for x in a)


def upright_cap_plan(points_world, cell):
    """Place ring0's existing flat cap upward over the original cell center.

    Fail closed for different topology, nonplanar caps, tapered/skewed rings or
    invalid coordinates. This helper is intentionally specific to native B7.
    """
    points = [tuple(p) for p in points_world]
    if (len(points) != 32 or len(cell) != 3 or any(len(p) != 3 for p in points)
            or not all(math.isfinite(x) for p in [*points, cell] for x in p)):
        raise ValueError('Expected finite native two-ring 16-sided geometry')
    rings = points[:16], points[16:]
    centers = [tuple(sum(p[k] for p in ring)/16 for k in range(3)) for ring in rings]
    z = _unit(_sub(centers[0], centers[1]))
    radial = _sub(points[0], centers[0])
    x = _unit(tuple(radial[k]-_dot(radial, z)*z[k] for k in range(3)))
    y = (z[1]*x[2]-z[2]*x[1], z[2]*x[0]-z[0]*x[2], z[0]*x[1]-z[1]*x[0])
    radii = [math.sqrt(_dot(_sub(p, c), _sub(p, c))) for ring, c in zip(rings, centers) for p in ring]
    radius = sum(radii)/32
    if (radius < .001 or max(abs(r-radius) for r in radii) > 2e-6
            or max(abs(_dot(_sub(p, c), z)) for ring, c in zip(rings, centers) for p in ring) > 2e-6
            or max(math.dist(_sub(a, centers[0]), _sub(b, centers[1])) for a, b in zip(*rings)) > 2e-6):
        raise ValueError('Native branch rings are not congruent planar caps')
    center = tuple((a+b)/2 for a, b in zip(*centers))
    axes = (x, y, z)
    matrix = [[axis[k] for axis in axes]+[0.] for k in range(3)]
    matrix.append([cell[k]-_dot(center, axes[k]) for k in range(3)]+[1.])
    target = [tuple(_dot(_sub(p, center), axis)+cell[k] for k, axis in enumerate(axes)) for p in points]
    return dict(schema='native_branch_upright_cap_v1', matrix_row_major=matrix,
                source_ring_centers=centers, source_axis=z, radius_m=radius,
                length_m=math.dist(*centers), top_cap_center=(cell[0], cell[1], cell[2]+math.dist(*centers)/2),
                transformed_points=target, fixture_only=True)

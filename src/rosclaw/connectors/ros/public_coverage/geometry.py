"""Continuous circular footprint checks on public occupancy/costmap cells.

Cells represent closed squares, rather than point obstacles at their centers.
The segment test checks the full swept disk, without gaps between samples.
"""

import math

import numpy as np
from scipy import ndimage

PLANNING_RADIUS = 0.20
TRACKING_MARGIN = 0.01


class CircleSpace:
    def __init__(self, free, resolution, origin, radius):
        self.free = np.asarray(free, dtype=bool)
        self.resolution = float(resolution)
        self.origin = np.asarray(origin, dtype=float)
        self.radius = float(radius)
        self._singleton_offsets: tuple[int, np.ndarray] | None = None
        if (
            self.free.ndim != 2
            or min(self.free.shape) == 0
            or not math.isfinite(self.resolution)
            or self.resolution <= 0
            or not math.isfinite(self.radius)
            or self.radius < 0
            or self.origin.shape != (2,)
            or not np.isfinite(self.origin).all()
        ):
            raise ValueError("Invalid public footprint geometry")

    def safe_centers(self):
        n = math.ceil(self.radius / self.resolution + 0.5)
        yy, xx = np.mgrid[-n : n + 1, -n : n + 1]
        dx = np.maximum(np.abs(xx) * self.resolution - self.resolution / 2, 0)
        dy = np.maximum(np.abs(yy) * self.resolution - self.resolution / 2, 0)
        kernel = dx * dx + dy * dy <= self.radius**2 + 1e-14
        return ~ndimage.binary_dilation(~self.free, structure=kernel, border_value=1)

    def safe_points(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        height, width = self.free.shape
        relative = points - self.origin
        result = (
            np.isfinite(points).all(axis=1)
            & (relative > self.radius).all(axis=1)
            & (
                relative
                < [
                    width * self.resolution - self.radius,
                    height * self.resolution - self.radius,
                ]
            ).all(axis=1)
        )
        # An empty regional query (outside the observation window), or a
        # wholly invalid batch, cannot become safe by checking more cells.
        if not result.any():
            return result
        # Dense map projection only: far-free points have a rigorous lower
        # bound from the blocked-cell-centre EDT. Keep all close/contact
        # points on the original closed-square test. Never cache mutable grids.
        if (
            len(points) >= 4096
            and self.resolution >= 0.001
            and max(
                float(np.max(np.abs(self.origin))),
                float(np.max(np.abs(points[np.isfinite(points)]))),
            )
            <= 10000
        ):
            indices = np.flatnonzero(result)
            chosen = points[indices]
            cell = np.floor((chosen - self.origin) / self.resolution).astype(int)
            inside = (cell >= 0).all(axis=1) & (cell < [width, height]).all(axis=1)
            edt_full, nearest = ndimage.distance_transform_edt(
                np.pad(self.free, 1), return_indices=True
            )
            edt = edt_full[1:-1, 1:-1]
            centre = self.origin + (cell + 0.5) * self.resolution
            offset = np.linalg.norm(chosen - centre, axis=1)
            lower = np.full(len(indices), -np.inf)
            lower[inside] = (
                edt[cell[inside, 1], cell[inside, 0]] * self.resolution
                - offset[inside]
                - self.resolution * math.sqrt(2) / 2
            )
            # r_eff retains the existing squared-distance contact tolerance.
            far = lower > math.sqrt(self.radius**2 + 1e-14) + 1e-9
            # A particular actual blocked cell also supplies an exact unsafe
            # certificate. This is the unchanged closed-square predicate;
            # nearest-centre choice need not find every intersecting cell.
            hit = np.zeros(len(indices), dtype=bool)
            valid_cells = cell[inside]
            obstacle = nearest[:, valid_cells[:, 1] + 1, valid_cells[:, 0] + 1].T[:, ::-1] - 1
            obstacle_center = self.origin + (obstacle + 0.5) * self.resolution
            delta = np.maximum(np.abs(obstacle_center - chosen[inside]) - self.resolution / 2, 0)
            hit[inside] = np.sum(delta * delta, axis=1) <= self.radius**2 + 1e-14
            if np.any(hit & far):
                raise AssertionError("Conflicting exact public geometry certificates")
            result[indices[hit]] = False
            pending = indices[~far & ~hit]
            if not len(pending):
                return result
            # Small independent batches use the unchanged exact code below;
            # no recursion flags or mutable geometry cache are introduced.
            for start in range(0, len(pending), 4095):
                selected = pending[start : start + 4095]
                result[selected] = self.safe_points(points[selected])
            return result
        # Only finite rows reach integer conversion.
        finite = np.isfinite(points).all(axis=1)
        cells = np.zeros(points.shape, dtype=int)
        cells[finite] = np.floor(relative[finite] / self.resolution).astype(int)
        n = math.ceil(self.radius / self.resolution) + 1
        if len(points) == 1:
            # The exact same neighbor cells and closed-square predicate as
            # the batch loop, evaluated in one array instead of n*n arrays.
            if self._singleton_offsets is None or self._singleton_offsets[0] != n:
                yy, xx = np.mgrid[-n : n + 1, -n : n + 1]
                offsets = np.column_stack([xx.ravel(), yy.ravel()])
                offsets.setflags(write=False)
                self._singleton_offsets = (n, offsets)
            indices = cells[0] + self._singleton_offsets[1]
            inside = (
                (indices[:, 0] >= 0)
                & (indices[:, 0] < width)
                & (indices[:, 1] >= 0)
                & (indices[:, 1] < height)
            )
            blocked = np.ones(len(indices), dtype=bool)
            blocked[inside] = ~self.free[indices[inside, 1], indices[inside, 0]]
            # Free cells cannot intersect an obstacle. Filter before the
            # exact closed-square arithmetic; retain outside cells as blocked.
            # This reads the current mask on every query and caches no verdict.
            centers = self.origin + (indices[blocked] + 0.5) * self.resolution
            delta = np.maximum(np.abs(centers - points[0]) - self.resolution / 2, 0)
            result[0] = not np.any(np.sum(delta * delta, axis=1) <= self.radius**2 + 1e-14)
            return result
        for dy in range(-n, n + 1):
            for dx in range(-n, n + 1):
                indices = cells + [dx, dy]
                inside = (
                    (indices[:, 0] >= 0)
                    & (indices[:, 0] < width)
                    & (indices[:, 1] >= 0)
                    & (indices[:, 1] < height)
                )
                blocked = np.ones(len(points), dtype=bool)
                blocked[inside] = ~self.free[indices[inside, 1], indices[inside, 0]]
                centers = self.origin + (indices + 0.5) * self.resolution
                delta = np.maximum(np.abs(centers - points) - self.resolution / 2, 0)
                result &= ~(blocked & (np.sum(delta * delta, axis=1) <= self.radius**2 + 1e-14))
        return result

    def safe_point(self, point):
        point = np.asarray(point, dtype=float)
        if point.shape != (2,):
            return False
        # Use one closed-cell predicate for scalar and batch callers. A
        # radius-bounded slice misses a blocked cell tangent at its lower edge.
        return bool(self.safe_points([point])[0])

    def safe_segment(self, start, finish):
        start, finish = np.asarray(start, dtype=float), np.asarray(finish, dtype=float)
        if start.shape != (2,) or finish.shape != (2,):
            return False
        x, y = float(start[0]), float(start[1])
        u, v = float(finish[0]), float(finish[1])
        if not all(map(math.isfinite, (x, y, u, v))):
            return False
        ox, oy = float(self.origin[0]), float(self.origin[1])
        xmin, xmax = min(x, u) - ox, max(x, u) - ox
        ymin, ymax = min(y, v) - oy, max(y, v) - oy
        height, width = self.free.shape
        step = self.resolution
        if (
            min(xmin, ymin) <= self.radius
            or xmax >= width * step - self.radius
            or ymax >= height * step - self.radius
        ):
            return False

        # The capsule is contained in the endpoint box expanded by the
        # contact radius. Pad outwards on both sides before taking floors
        # so even a lower grid-line tangency includes the preceding cell.
        # Restrict this shortcut to metric maps where the 1 nm padding
        # dominates rounding. Read the current mask for every query.
        reach = math.hypot(self.radius, 1e-7)
        pad = reach + 1e-9
        if (
            step >= 0.001
            and max(width, height) * step <= 20000
            and max(abs(ox), abs(oy), abs(x), abs(y), abs(u), abs(v)) <= 10000
            and min(xmin, ymin) > pad
            and xmax < width * step - pad
            and ymax < height * step - pad
        ):
            left, right = math.floor((xmin - pad) / step), math.floor((xmax + pad) / step)
            bottom, top = math.floor((ymin - pad) / step), math.floor((ymax + pad) / step)
            if self.free[bottom : top + 1, left : right + 1].all():
                return True

        # Enumerate closed cells on both sides of a bounding grid line. A
        # lower cell whose upper edge is tangent must not disappear from the
        # slice. Include the existing squared-distance tolerance in this
        # broad phase; the exact capsule predicate below remains unchanged.
        lower = np.maximum(
            0,
            np.floor((np.minimum(start, finish) - reach - self.origin) / self.resolution).astype(
                int
            )
            - 1,
        )
        upper = np.minimum(
            self.free.shape[::-1],
            np.floor((np.maximum(start, finish) + reach - self.origin) / self.resolution).astype(
                int
            )
            + 2,
        )
        cells = np.argwhere(~self.free[lower[1] : upper[1], lower[0] : upper[0]])
        if not self.safe_point(start) or not self.safe_point(finish):
            return False
        if not len(cells):
            return True
        low = self.origin + (cells[:, ::-1] + lower) * self.resolution
        high = low + self.resolution
        direction = finish - start
        length2 = float(direction @ direction)
        if length2 == 0:
            return True  # endpoint checks already passed
        # A segment intersects a rectangle when its two slab intervals overlap.
        enter = np.zeros(len(cells))
        leave = np.ones(len(cells))
        possible = np.ones(len(cells), dtype=bool)
        for axis in range(2):
            if direction[axis] == 0:
                possible &= (start[axis] >= low[:, axis]) & (start[axis] <= high[:, axis])
            else:
                a = (low[:, axis] - start[axis]) / direction[axis]
                b = (high[:, axis] - start[axis]) / direction[axis]
                enter = np.maximum(enter, np.minimum(a, b))
                leave = np.minimum(leave, np.maximum(a, b))
        if (possible & (enter <= leave)).any():
            return False
        # For disjoint convex segment/rectangle, the minimum is achieved by
        # a segment endpoint against a rectangle or a corner against the segment.
        distances = []
        for point in [start, finish]:
            delta = np.maximum(np.maximum(low - point, point - high), 0)
            distances.append(np.sum(delta * delta, axis=1))
        for xhigh, yhigh in [
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ]:
            corner = np.column_stack(
                [high[:, 0] if xhigh else low[:, 0], high[:, 1] if yhigh else low[:, 1]]
            )
            fraction = np.clip(((corner - start) @ direction) / length2, 0, 1)
            delta = corner - (start + fraction[:, None] * direction)
            distances.append(np.sum(delta * delta, axis=1))
        return bool((np.minimum.reduce(distances) > self.radius**2 + 1e-14).all())


class RegionalCircleConstraint:
    """Additional observed-window constraint, always paired with a global space.

    Unobserved cells *inside* this local message remain blocked. Outside its
    finite extent there is no additional constraint: the global occupancy and
    global costmap still authorize every part of the path. Checks use exact
    closed cell squares and preserve rigid frame registration.
    """

    def __init__(self, free, resolution, origin, radius, map_from_local):
        registration = np.asarray(map_from_local, dtype=float)
        if registration.shape != (3,) or not np.isfinite(registration).all():
            raise ValueError("Explicit finite local-to-map registration required")
        self.translation = registration[:2]
        yaw = registration[2]
        self.rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        original = CircleSpace(free, resolution, origin, radius)
        self.low = original.origin - radius
        self.high = original.origin + np.array(original.free.shape[::-1]) * resolution + radius
        padding = math.ceil(2 * radius / resolution) + 3
        self.space = CircleSpace(
            np.pad(original.free, padding, constant_values=True),
            resolution,
            original.origin - padding * resolution,
            radius,
        )

    def local(self, points):
        return (np.asarray(points, dtype=float) - self.translation) @ self.rotation

    def safe_points(self, points):
        local = self.local(np.asarray(points, dtype=float).reshape(-1, 2))
        finite = np.isfinite(local).all(axis=1)
        inside = finite & (local >= self.low).all(axis=1) & (local <= self.high).all(axis=1)
        result = finite.copy()
        result[inside] = self.space.safe_points(local[inside])
        return result

    def safe_point(self, point):
        point = np.asarray(point, dtype=float)
        return bool(point.shape == (2,) and self.safe_points([point])[0])

    def safe_segment(self, start, finish):
        points = np.asarray([start, finish], dtype=float)
        if points.shape != (2, 2) or not np.isfinite(points).all():
            return False
        start, finish = self.local(points)
        direction = finish - start
        enter, leave = 0.0, 1.0
        for axis in range(2):
            if abs(direction[axis]) < 1e-15:
                if start[axis] < self.low[axis] or start[axis] > self.high[axis]:
                    return True  # No intersection with this observation window.
            else:
                bounds = sorted(
                    [
                        (self.low[axis] - start[axis]) / direction[axis],
                        (self.high[axis] - start[axis]) / direction[axis],
                    ]
                )
                enter, leave = max(enter, bounds[0]), min(leave, bounds[1])
                if enter > leave:
                    return True
        return self.space.safe_segment(start + enter * direction, start + leave * direction)


class FootprintPathSpace:
    """Continuous footprint checks without constructing room/frontier rasters.

    The planning and physical spaces are explicit immutable input bindings.
    Time, source identity and actuation authority remain with the caller.
    Grid uses these identical predicates; live path monitors need no room graph.
    """

    def __init__(self, *, planning_spaces, physical_spaces):
        self.planning_spaces = tuple(space for space in planning_spaces if space is not None)
        self.physical_spaces = tuple(space for space in physical_spaces if space is not None)
        if not self.planning_spaces or not self.physical_spaces:
            raise ValueError("Both planning and physical footprint spaces required")

    def safe_segment(self, start, finish):
        """Check the exact swept disk and native blocked center-cell squares."""
        return all(space.safe_segment(start, finish) for space in self.planning_spaces)

    def safe_pose(self, xy):
        return all(space.safe_point(xy) for space in self.planning_spaces)

    def physical_pose_safe(self, xy):
        return all(space.safe_point(xy) for space in self.physical_spaces)

    def motion_path_safe(self, points, max_connector=0.10):
        """Admit a short physical-safe prefix back into the planning margin.

        Actual tracking may consume the 1 cm planning margin. The prefix must
        still contain the entire native 20 cm footprint, reach a margin-safe
        waypoint within 10 cm, and leave the remainder fully margin-safe.
        Virtual center costs cannot replace this physical footprint check.
        """
        if not len(points) or not self.physical_pose_safe(points[0]):
            return False
        if self.safe_pose(points[0]):
            return self.safe_path(points)
        length = 0.0
        for index, (start, finish) in enumerate(zip(points, points[1:], strict=False), 1):
            length += float(np.linalg.norm(np.asarray(finish) - start))
            if length > max_connector + 1e-12:
                return False
            if not all(space.safe_segment(start, finish) for space in self.physical_spaces):
                return False
            if self.safe_pose(finish):
                return self.safe_path(points[index:])
        return False

    def safe_path(self, points):
        return (
            bool(len(points))
            and self.safe_pose(points[0])
            and all(self.safe_segment(a, b) for a, b in zip(points, points[1:], strict=False))
        )

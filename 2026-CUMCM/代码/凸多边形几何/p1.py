
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

Point = tuple[float, float]
HalfPlane = tuple[float, float, float]
BASE_DIR = Path(__file__).resolve().parent
@dataclass(frozen=True)
class Circle:
    center: Point
    radius: float
    support: tuple[Point, ...] = ()

class GeometryValidationError(RuntimeError):
    pass

def cross(a: Point, b: Point) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _sub(a: Point, b: Point) -> Point:
    return a[0] - b[0], a[1] - b[1]


def _finite_point(p: Sequence[float]) -> Point:
    if len(p) != 2 or not all(math.isfinite(float(v)) for v in p):
        raise ValueError(f"非法二维点：{p}")
    return float(p[0]), float(p[1])


def wedge_halfplanes(x: float, y: float, bearing_deg: float, delta_deg: float = 1.0) -> list[HalfPlane]:
    if not all(math.isfinite(v) for v in (x, y, bearing_deg, delta_deg)):
        raise ValueError("观测值必须为有限实数")
    if not 0.0 < delta_deg < 90.0:
        raise ValueError("本实现要求 0 < delta_deg < 90")
    lo, hi = math.radians(bearing_deg - delta_deg), math.radians(bearing_deg + delta_deg)
    ulo, uhi = (math.cos(lo), math.sin(lo)), (math.cos(hi), math.sin(hi))
    return [
        (ulo[1], -ulo[0], ulo[1] * x - ulo[0] * y),
        (-uhi[1], uhi[0], -uhi[1] * x + uhi[0] * y),
    ]


def observations_to_halfplanes(observations: Iterable[Sequence[float]], delta_deg: float = 1.0) -> list[HalfPlane]:
    constraints: list[HalfPlane] = []
    for i, obs in enumerate(observations):
        if len(obs) != 3:
            raise ValueError(f"第 {i} 条观测应为 [x_m,y_m,bearing_deg]")
        constraints.extend(wedge_halfplanes(float(obs[0]), float(obs[1]), float(obs[2]), delta_deg))
    if not constraints:
        raise ValueError("至少需要一条观测")
    return constraints

def normalize_halfplanes(constraints: Iterable[Sequence[float]]) -> list[HalfPlane]:
    result = []
    for i, h in enumerate(constraints):
        if len(h) != 3 or not all(math.isfinite(float(v)) for v in h):
            raise ValueError(f"第 {i} 个半平面非法：{h}")
        a, b, c = map(float, h)
        norm = math.hypot(a, b)
        if norm == 0:
            if c < 0:
                return [(0.0, 0.0, -1.0)]
            continue  # 恒成立约束
        result.append((a / norm, b / norm, c / norm))
    return result

def satisfies(p: Point, constraints: Sequence[HalfPlane], tol: float = 1e-7) -> bool:
    return all(a * p[0] + b * p[1] <= c + tol for a, b, c in constraints)

def _update_interval(coef: float, rhs: float, lo: float, hi: float, tol: float) -> tuple[float, float, bool]:
    if abs(coef) <= tol:
        return lo, hi, rhs >= -tol
    bound = rhs / coef
    if coef > 0:
        hi = min(hi, bound)
    else:
        lo = max(lo, bound)
    return lo, hi, lo <= hi + tol

def feasible_point(constraints: Sequence[HalfPlane], tol: float = 1e-10) -> Point | None:
    lower: list[tuple[float, float]] = []
    upper: list[tuple[float, float]] = []
    x_lo, x_hi = -math.inf, math.inf
    for a, b, c in constraints:
        if abs(a) <= tol and abs(b) <= tol:
            if c < -tol:
                return None
            continue
        if abs(b) <= tol:
            x_lo, x_hi, ok = _update_interval(a, c, x_lo, x_hi, tol)
            if not ok:
                return None
        else:
            line = (-a / b, c / b)
            (upper if b > 0 else lower).append(line)
    for ml, ql in lower:
        for mu, qu in upper:
            x_lo, x_hi, ok = _update_interval(ml - mu, qu - ql, x_lo, x_hi, tol)
            if not ok:
                return None
    if x_lo > x_hi + tol:
        return None
    if math.isfinite(x_lo) and math.isfinite(x_hi):
        x = (x_lo + x_hi) / 2
    elif math.isfinite(x_lo):
        x = max(0.0, x_lo)
    elif math.isfinite(x_hi):
        x = min(0.0, x_hi)
    else:
        x = 0.0
    yl = max((m * x + q for m, q in lower), default=-math.inf)
    yu = min((m * x + q for m, q in upper), default=math.inf)
    if yl > yu + 100 * tol:
        return None
    if math.isfinite(yl) and math.isfinite(yu):
        y = (yl + yu) / 2
    elif math.isfinite(yl):
        y = max(0.0, yl)
    elif math.isfinite(yu):
        y = min(0.0, yu)
    else:
        y = 0.0
    p = (x, y)
    return p if satisfies(p, constraints, 1000 * tol) else None

def recession_direction_exists(constraints: Sequence[HalfPlane], tol: float = 1e-12) -> bool:
    angles: list[float] = []
    for a, b, _ in constraints:
        if abs(a) + abs(b) <= tol:
            continue
        phi = math.atan2(b, a)
        angles.extend(((phi + math.pi / 2) % (2 * math.pi), (phi - math.pi / 2) % (2 * math.pi)))
    if not angles:
        return True
    ordered = sorted(set(angles))
    candidates = ordered[:]
    for u, v in zip(ordered, ordered[1:] + [ordered[0] + 2 * math.pi]):
        candidates.append(((u + v) / 2) % (2 * math.pi))
    return any(all(a * math.cos(t) + b * math.sin(t) <= tol for a, b, _ in constraints) for t in candidates)

def convex_hull(points: Iterable[Point], tol: float = 1e-8) -> list[Point]:
    ordered = sorted(_finite_point(p) for p in points)
    unique: list[Point] = []
    for p in ordered:
        if not unique or math.dist(p, unique[-1]) > tol:
            unique.append(p)
    if len(unique) <= 1:
        return unique

    def turn(o: Point, a: Point, b: Point) -> float:
        return cross(_sub(a, o), _sub(b, o))

    def nearly_non_left(o: Point, a: Point, b: Point) -> bool:
        local_scale = max(1.0, math.dist(o, a), math.dist(o, b))
        return turn(o, a, b) <= tol * local_scale

    lower: list[Point] = []
    for p in unique:
        while len(lower) >= 2 and nearly_non_left(lower[-2], lower[-1], p):
            lower.pop()
        lower.append(p)
    upper: list[Point] = []
    for p in reversed(unique):
        while len(upper) >= 2 and nearly_non_left(upper[-2], upper[-1], p):
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]

def intersect_halfplanes(constraints: Iterable[Sequence[float]], tol: float = 1e-7) -> dict:
    hs = normalize_halfplanes(constraints)
    feasible = feasible_point(hs, tol * 1e-3)
    if feasible is None:
        return {"status": "empty", "dimension": -1, "vertices": [], "feasible_point": None,
                "constraints": hs, "candidate_intersections": 0,
                "boundary_pairs_tested": 0, "feasible_intersection_count": 0}

    candidates: list[Point] = []
    attempted = 0
    for i, (a1, b1, c1) in enumerate(hs):
        for a2, b2, c2 in hs[i + 1:]:
            det = a1 * b2 - a2 * b1
            if abs(det) <= 1e-12:
                continue
            attempted += 1
            p = ((c1 * b2 - c2 * b1) / det, (a1 * c2 - a2 * c1) / det)
            if satisfies(p, hs, tol):
                candidates.append(p)
    hull = convex_hull(candidates, tol)
    if recession_direction_exists(hs):
        return {"status": "unbounded", "dimension": None, "vertices": hull,
                "feasible_point": feasible, "constraints": hs, "candidate_intersections": attempted,
                "boundary_pairs_tested": attempted,
                "feasible_intersection_count": len(candidates)}
    if not hull:
        return {"status": "numerical_failure", "dimension": None, "vertices": [],
                "feasible_point": feasible, "constraints": hs, "candidate_intersections": attempted,
                "boundary_pairs_tested": attempted,
                "feasible_intersection_count": len(candidates)}
    dimension = 0 if len(hull) == 1 else (1 if len(hull) == 2 else 2)
    status = {0: "point", 1: "segment", 2: "polygon"}[dimension]
    return {"status": status, "dimension": dimension, "vertices": hull,
            "feasible_point": feasible, "constraints": hs, "candidate_intersections": attempted,
            "boundary_pairs_tested": attempted,
            "feasible_intersection_count": len(candidates)}


def polygon_area(vertices: Sequence[Point]) -> float:
    if len(vertices) < 3:
        return 0.0
    return abs(sum(cross(vertices[i], vertices[(i + 1) % len(vertices)]) for i in range(len(vertices))) / 2)

def rotating_calipers_diameter(vertices: Sequence[Point], tol: float = 1e-12) -> tuple[float, tuple[int, int]]:
    n = len(vertices)
    if n == 0:
        raise ValueError("空点集没有直径")
    if n == 1:
        return 0.0, (0, 0)
    if n == 2:
        return math.dist(vertices[0], vertices[1]), (0, 1)
    best_d2, best_pair, j = -1.0, (0, 1), 1

    def area2(i: int, ni: int, k: int) -> float:
        return abs(cross(_sub(vertices[ni], vertices[i]), _sub(vertices[k], vertices[i])))

    def consider(i: int, k: int) -> None:
        nonlocal best_d2, best_pair
        d2 = (vertices[i][0] - vertices[k][0]) ** 2 + (vertices[i][1] - vertices[k][1]) ** 2
        if d2 > best_d2:
            best_d2, best_pair = d2, (i, k)

    for i in range(n):
        ni = (i + 1) % n
        while area2(i, ni, (j + 1) % n) > area2(i, ni, j) + tol:
            j = (j + 1) % n
        consider(i, j)
        consider(ni, j)
        if abs(area2(i, ni, (j + 1) % n) - area2(i, ni, j)) <= tol:
            consider(i, (j + 1) % n)
            consider(ni, (j + 1) % n)
    return math.sqrt(best_d2), best_pair


def brute_force_diameter(vertices: Sequence[Point]) -> tuple[float, tuple[int, int]]:
    if not vertices:
        raise ValueError("空点集没有直径")
    best = (0.0, (0, 0))
    for i in range(len(vertices)):
        for j in range(i + 1, len(vertices)):
            d = math.dist(vertices[i], vertices[j])
            if d > best[0]:
                best = d, (i, j)
    return best


def _circle_one(p: Point) -> Circle:
    return Circle(p, 0.0, (p,))


def _circle_two(a: Point, b: Point) -> Circle:
    center = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    return Circle(center, math.dist(a, b) / 2, (a, b))


def _contains(circle: Circle | None, p: Point, tol: float) -> bool:
    if circle is None:
        return False
    return math.dist(circle.center, p) <= circle.radius + tol * max(1.0, circle.radius)


def _circumcircle_three(a: Point, b: Point, c: Point, tol: float = 1e-12) -> Circle | None:
    bx, by = b[0] - a[0], b[1] - a[1]
    cx, cy = c[0] - a[0], c[1] - a[1]
    determinant = 2.0 * (bx * cy - by * cx)
    scale2 = max(1.0, bx * bx + by * by, cx * cx + cy * cy)
    if abs(determinant) <= tol * scale2:
        return None
    b2, c2 = bx * bx + by * by, cx * cx + cy * cy
    ux = a[0] + (b2 * cy - by * c2) / determinant
    uy = a[1] + (bx * c2 - b2 * cx) / determinant
    center = (ux, uy)
    return Circle(center, math.dist(center, a), (a, b, c))


def _circle_three(a: Point, b: Point, c: Point, tol: float = 1e-12) -> Circle:
    points = (a, b, c)
    pair_circles = [_circle_two(a, b), _circle_two(a, c), _circle_two(b, c)]
    valid_pairs = [circle for circle in pair_circles if all(_contains(circle, p, tol) for p in points)]
    if valid_pairs:
        return min(valid_pairs, key=lambda circle: circle.radius)
    circumcircle = _circumcircle_three(a, b, c, tol)
    if circumcircle is None:
        return max(pair_circles, key=lambda circle: circle.radius)
    return circumcircle


def _minimum_circle_with_two_boundary_points(
    points: Sequence[Point], p: Point, q: Point, tol: float
) -> Circle:
    diameter_circle = _circle_two(p, q)
    left: Circle | None = None
    right: Circle | None = None
    pq = _sub(q, p)
    pq_length = math.hypot(*pq)

    for r in points:
        if _contains(diameter_circle, r, tol):
            continue
        pr = _sub(r, p)
        side = cross(pq, pr)
        side_tolerance = tol * max(1.0, pq_length * math.hypot(*pr))
        if abs(side) <= side_tolerance:
            continue
        candidate = _circumcircle_three(p, q, r, tol)
        if candidate is None:
            continue
        center_side = cross(pq, _sub(candidate.center, p))
        if side > 0:
            if left is None or center_side > cross(pq, _sub(left.center, p)):
                left = candidate
        elif right is None or center_side < cross(pq, _sub(right.center, p)):
            right = candidate

    if left is None and right is None:
        return diameter_circle
    if left is None:
        assert right is not None
        return right
    if right is None:
        return left
    return left if left.radius <= right.radius else right


def _minimum_circle_with_one_boundary_point(points: Sequence[Point], p: Point, tol: float) -> Circle:
    circle = _circle_one(p)
    for i, q in enumerate(points):
        if _contains(circle, q, tol):
            continue
        if circle.radius <= tol:
            circle = _circle_two(p, q)
        else:
            circle = _minimum_circle_with_two_boundary_points(points[: i + 1], p, q, tol)
    return circle


def minimum_enclosing_circle(
    points: Iterable[Sequence[float]], seed: int = 2026, tol: float = 1e-10
) -> Circle:
    pts = [_finite_point(p) for p in points]
    if not pts:
        raise ValueError("空点集没有最小覆盖圆")
    random.Random(seed).shuffle(pts)
    circle: Circle | None = None
    for i, p in enumerate(pts):
        if _contains(circle, p, tol):
            continue
        circle = _minimum_circle_with_one_boundary_point(pts[: i + 1], p, tol)
    assert circle is not None
    violating = [p for p in pts if not _contains(circle, p, 10.0 * tol)]
    if violating:
        max_excess = max(math.dist(circle.center, p) - circle.radius for p in violating)
        raise GeometryValidationError(
            f"最小覆盖圆未包含全部点：{len(violating)} 个点超界，最大超界 {max_excess:.12g} m"
        )
    return circle


def brute_force_minimum_enclosing_circle(
    points: Iterable[Sequence[float]], tol: float = 1e-10
) -> Circle:
    pts = [_finite_point(p) for p in points]
    if not pts:
        raise ValueError("空点集没有最小覆盖圆")
    best: Circle | None = None

    def consider(candidate: Circle | None) -> None:
        nonlocal best
        if candidate is None or (best is not None and candidate.radius >= best.radius):
            return
        if all(_contains(candidate, p, tol) for p in pts):
            best = candidate

    for p in pts:
        consider(_circle_one(p))
    for i, p in enumerate(pts):
        for q in pts[i + 1 :]:
            consider(_circle_two(p, q))
    for i, p in enumerate(pts):
        for j, q in enumerate(pts[i + 1 :], start=i + 1):
            for r in pts[j + 1 :]:
                consider(_circumcircle_three(p, q, r))
    if best is None:
        raise GeometryValidationError("穷举最小覆盖圆失败；输入可能处于异常数值尺度")
    return best


def enclosing_circle_of_components(components: Iterable[Iterable[Sequence[float]]], seed: int = 2026) -> Circle:
    points = [p for component in components for p in component]
    return minimum_enclosing_circle(points, seed=seed)


def fixed_diameter_circle_test(vertices: Sequence[Point], pair: tuple[int, int], diameter: float,
                               tol: float = 1e-9) -> dict:
    a, b = vertices[pair[0]], vertices[pair[1]]
    center = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    radius = diameter / 2
    max_distance = max(math.dist(center, p) for p in vertices)
    dot_max = max((p[0] - a[0]) * (p[0] - b[0]) + (p[1] - a[1]) * (p[1] - b[1]) for p in vertices)
    return {"center_m": center, "radius_m": radius, "max_vertex_distance_m": max_distance,
            "max_thales_dot_m2": dot_max, "covers": max_distance <= radius + tol * max(1.0, diameter)}


def validate_geometry_solution(
    vertices: Sequence[Point],
    constraints: Sequence[HalfPlane],
    diameter: float,
    mec: Circle,
    farthest_pair_circle: dict,
    absolute_tolerance_m: float,
    relative_tolerance: float,
) -> dict:
    scale_m = max(1.0, diameter, 2.0 * mec.radius)
    distance_tolerance_m = max(absolute_tolerance_m, relative_tolerance * scale_m)
    coverage_tolerance_m = max(64.0 * math.ulp(scale_m), relative_tolerance * scale_m)
    max_constraint_violation_m = max(
        0.0,
        max(
            (a * x + b * y - c for x, y in vertices for a, b, c in constraints),
            default=0.0,
        ),
    )
    max_circle_excess_m = max(
        0.0,
        max((math.dist(mec.center, p) - mec.radius for p in vertices), default=0.0),
    )
    lower_gap_m = diameter - 2.0 * mec.radius
    upper_gap_m = 2.0 * mec.radius - 2.0 * diameter / math.sqrt(3.0)
    covers_by_pair = bool(farthest_pair_circle["covers"])
    mec_gap_m = 2.0 * mec.radius - diameter
    covers_by_mec = covers_by_pair if abs(mec_gap_m) <= coverage_tolerance_m else mec_gap_m < 0.0

    failures: list[str] = []
    if max_constraint_violation_m > absolute_tolerance_m:
        failures.append(f"顶点违反半平面约束 {max_constraint_violation_m:.12g} m")
    if max_circle_excess_m > distance_tolerance_m:
        failures.append(f"最小覆盖圆漏出顶点 {max_circle_excess_m:.12g} m")
    if lower_gap_m > distance_tolerance_m:
        failures.append(f"违反 D<=2R，下界差 {lower_gap_m:.12g} m")
    if upper_gap_m > distance_tolerance_m:
        failures.append(f"违反 Jung 上界，上界差 {upper_gap_m:.12g} m")
    if covers_by_mec != covers_by_pair:
        failures.append("最小覆盖圆判据与最远点直径圆包含检验不一致")
    if failures:
        raise GeometryValidationError("；".join(failures))

    return {
        "passed": True,
        "distance_tolerance_m": distance_tolerance_m,
        "coverage_tolerance_m": coverage_tolerance_m,
        "max_constraint_violation_m": max_constraint_violation_m,
        "max_mec_vertex_excess_m": max_circle_excess_m,
        "jung_lower_gap_m": lower_gap_m,
        "jung_upper_gap_m": upper_gap_m,
        "coverage_tests_consistent": True,
    }


def solve_observations(observations: Iterable[Sequence[float]], delta_deg: float = 1.0,
                       tolerance_m: float = 1e-7, relative_tolerance: float = 1e-9,
                       welzl_seed: int = 2026, verify_diameter: bool = False,
                       verify_mec: bool = False) -> dict:
    if tolerance_m <= 0 or not math.isfinite(tolerance_m):
        raise ValueError("tolerance_m 必须为正的有限数")
    if relative_tolerance <= 0 or not math.isfinite(relative_tolerance):
        raise ValueError("relative_tolerance 必须为正的有限数")
    observations = [tuple(map(float, obs)) for obs in observations]
    hs = observations_to_halfplanes(observations, delta_deg)
    region = intersect_halfplanes(hs, tolerance_m)
    result = {"status": region["status"], "dimension": region["dimension"],
              "observation_count": len(observations), "halfplane_count": len(hs),
              "delta_deg": delta_deg, "vertices": region["vertices"],
              "candidate_intersections": region["candidate_intersections"],
              "boundary_pairs_tested": region["boundary_pairs_tested"],
              "feasible_intersection_count": region["feasible_intersection_count"]}
    if region["status"] in {"empty", "unbounded", "numerical_failure"}:
        result["diagnostic"] = {
            "empty": "观测约束不相容",
            "unbounded": "当前检测布局不能形成有限定位区域",
            "numerical_failure": "输入尺度或数值容差导致极点恢复失败",
        }[region["status"]]
        return result

    vertices = region["vertices"]
    diameter, pair = rotating_calipers_diameter(vertices)
    mec = minimum_enclosing_circle(vertices, seed=welzl_seed)
    mec_verification = {"enabled": verify_mec, "method": "support_circle_enumeration"}
    if verify_mec:
        exact_mec = brute_force_minimum_enclosing_circle(vertices)
        radius_difference = abs(mec.radius - exact_mec.radius)
        verification_tolerance_m = max(
            tolerance_m,
            relative_tolerance * max(1.0, mec.radius, exact_mec.radius),
        )
        mec_verification.update({
            "enumerated_center_m": exact_mec.center,
            "enumerated_radius_m": exact_mec.radius,
            "absolute_radius_difference_m": radius_difference,
            "passed": radius_difference <= verification_tolerance_m,
        })
        if not mec_verification["passed"]:
            raise GeometryValidationError(
                f"Welzl 与穷举 MEC 半径相差 {radius_difference:.12g} m"
            )
    if diameter == 0:
        eta = 1.0 if mec.radius <= tolerance_m else None
    else:
        eta = 2 * mec.radius / diameter
    coverage_scale_m = max(1.0, diameter, 2.0 * mec.radius)
    coverage_tolerance_m = max(
        64.0 * math.ulp(coverage_scale_m),
        relative_tolerance * coverage_scale_m,
    )
    diameter_verification = {"enabled": verify_diameter, "method": "all_vertex_pairs_O(h^2)"}
    if verify_diameter:
        brute_d, brute_pair = brute_force_diameter(vertices)
        diameter_verification.update({
            "bruteforce_diameter_m": brute_d,
            "bruteforce_vertex_indices": brute_pair,
            "absolute_difference_m": abs(diameter - brute_d),
            "passed": abs(diameter - brute_d) <= max(
                tolerance_m,
                relative_tolerance * max(1.0, diameter),
            ),
        })
        if not diameter_verification["passed"]:
            raise GeometryValidationError(
                f"旋转卡壳与穷举直径相差 {abs(diameter - brute_d):.12g} m"
            )
    pair_circle = fixed_diameter_circle_test(
        vertices,
        pair,
        diameter,
        tol=coverage_tolerance_m / max(1.0, diameter),
    )
    covers_by_existence = bool(pair_circle["covers"])
    validation = validate_geometry_solution(
        vertices,
        region["constraints"],
        diameter,
        mec,
        pair_circle,
        tolerance_m,
        relative_tolerance,
    )
    mec_data = asdict(mec)
    mec_data["algorithm"] = "welzl_randomized_incremental"
    result.update({
        "area_m2": polygon_area(vertices),
        "diameter_m": diameter,
        "diameter_vertex_indices": pair,
        "diameter_endpoints_m": [vertices[pair[0]], vertices[pair[1]]],
        "diameter_verification": diameter_verification,
        "minimum_enclosing_circle": mec_data,
        "minimum_enclosing_circle_verification": mec_verification,
        "minimum_enclosing_diameter_ratio_eta": eta,
        "required_diameter_increase_m": max(0.0, 2 * mec.radius - diameter),
        "required_diameter_increase_percent": None if eta is None else max(0.0, (eta - 1) * 100),
        "exists_covering_circle_with_diameter_D": covers_by_existence,
        "selected_farthest_pair_circle": pair_circle,
        "geometry_validation": validation,
        "max_constraint_violation": validation["max_constraint_violation_m"],
    })
    return result


def localization_polygon_pairwise(observations, delta_deg=1.0, tol=1e-7):
    region = intersect_halfplanes(observations_to_halfplanes(observations, delta_deg), tol)
    legacy = "bounded" if region["status"] in {"point", "segment", "polygon"} else region["status"]
    return legacy, region["vertices"], region["constraints"]


def _clip_polygon(poly: list[Point], constraint: HalfPlane, tol: float = 1e-7) -> list[Point]:
    a, b, c = constraint
    out: list[Point] = []
    for p, q in zip(poly, poly[1:] + poly[:1]):
        fp, fq = a * p[0] + b * p[1] - c, a * q[0] + b * q[1] - c
        pin, qin = fp <= tol, fq <= tol
        if pin:
            out.append(p)
        if pin != qin:
            t = fp / (fp - fq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return convex_hull(out, tol)


def localization_polygon(observations, delta_deg=1.0):
    hs = observations_to_halfplanes(observations, delta_deg)
    scale = max([1.0] + [abs(float(v)) for obs in observations for v in obs[:2]])
    bound = max(10000.0, 100.0 * scale)
    poly = [(-bound, -bound), (bound, -bound), (bound, bound), (-bound, bound)]
    for h in hs:
        poly = _clip_polygon(poly, h)
    if not poly:
        return "empty", [], hs
    if recession_direction_exists(hs):
        return "unbounded", poly, hs
    return "bounded", poly, hs


def polygon_diameter(vertices):
    return rotating_calipers_diameter(vertices)


def _load_input(path: Path) -> tuple[list, float | None]:
    if not path.is_file():
        raise FileNotFoundError(f"输入文件不存在：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data, None
    if isinstance(data, dict) and "observations" in data:
        return data["observations"], data.get("delta_deg")
    if isinstance(data, dict) and "measurements" in data:
        observations = []
        for i, item in enumerate(data["measurements"]):
            if not isinstance(item, dict):
                raise ValueError(f"第 {i} 条 measurement 应为对象")
            try:
                observations.append([item["x"], item["y"], item["bearing_deg"]])
            except KeyError as exc:
                raise ValueError(
                    f"第 {i} 条 measurement 缺少字段 {exc.args[0]}"
                ) from exc
        return observations, data.get("error_deg", data.get("delta_deg"))
    raise ValueError(
        "JSON 应为观测列表，或包含 observations/measurements 字段的对象"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="B 题问题 1 完整几何求解")
    parser.add_argument("--input", required=True, help="JSON 测试数据")
    parser.add_argument("--delta", type=float, default=None, help="覆盖输入文件中的 delta_deg")
    parser.add_argument("--output-dir", default=str(BASE_DIR / "results"))
    parser.add_argument("--welzl-seed", type=int, default=2026)
    parser.add_argument("--absolute-tolerance-m", type=float, default=1e-7,
                        help="半平面、点包含和退化判断的绝对容差，默认 1e-7 m")
    parser.add_argument("--relative-tolerance", type=float, default=1e-9,
                        help="2Rmin 与 D 比较时的相对容差，默认 1e-9")
    parser.add_argument("--verify-diameter", action="store_true",
                        help="额外运行 O(h^2) 顶点对枚举复核；正式批量计算默认关闭")
    parser.add_argument("--verify-mec", action="store_true",
                        help="额外枚举 1/2/3 点支撑圆复核最小覆盖圆；适合小规模最终核验")
    args = parser.parse_args()
    try:
        input_path = Path(args.input).expanduser().resolve()
        observations, file_delta = _load_input(input_path)
        delta = args.delta if args.delta is not None else (file_delta if file_delta is not None else 1.0)
        result = solve_observations(
            observations,
            delta_deg=delta,
            tolerance_m=args.absolute_tolerance_m,
            relative_tolerance=args.relative_tolerance,
            welzl_seed=args.welzl_seed,
            verify_diameter=args.verify_diameter,
            verify_mec=args.verify_mec,
        )
        result["provenance"] = {
            "input_path": str(input_path),
            "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
            "solver_path": str(Path(__file__).resolve()),
            "solver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "observations": observations,
            "welzl_seed": args.welzl_seed,
            "absolute_tolerance_m": args.absolute_tolerance_m,
            "relative_tolerance": args.relative_tolerance,
            "command": subprocess.list2cmdline([sys.executable, *sys.argv]),
        }
        out = Path(args.output_dir).expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        stem = input_path.stem
        result_path = out / f"{stem}_结果.json"
        vertices_path = out / f"{stem}_顶点.csv"
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        with vertices_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["vertex_id", "x_m", "y_m"])
            for i, (x, y) in enumerate(result.get("vertices", [])):
                writer.writerow([i, f"{x:.12g}", f"{y:.12g}"])
    except (OSError, TypeError, ValueError, GeometryValidationError) as exc:
        parser.exit(2, f"求解失败：{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

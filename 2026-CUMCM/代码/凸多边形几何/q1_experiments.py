
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle as CirclePatch
from matplotlib.patches import Polygon, Rectangle, Wedge


ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
UTILS_DIR = ROOT / "utils"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures" / "q1"
for directory in (str(CODE_DIR), str(UTILS_DIR)):
    if directory not in sys.path:
        sys.path.insert(0, directory)

import p1  
from plot_style import (  
    PALETTE,
    add_panel_labels,
    apply_publication_style,
    export_figure,
    publication_subplots,
)


RANDOM_SEED = 2026
ABS_TOL_M = 1e-7
REL_TOL = 1e-9
BASELINE_PATH = DATA_DIR / "q1_pentagon_covered.json"
COUNTEREXAMPLE_PATH = DATA_DIR / "q1_hexagon_counterexample.json"
SENSITIVITY_BASELINE_PATH = DATA_DIR / "q1_baseline.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_case(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    observations = [tuple(map(float, row)) for row in payload["observations"]]
    return {
        **payload,
        "observations": observations,
        "path": str(path.resolve()),
        "sha256": sha256(path),
    }


def solve_case(case: dict, *, seed: int = RANDOM_SEED) -> dict:
    return p1.solve_observations(
        case["observations"],
        delta_deg=float(case.get("delta_deg", 1.0)),
        tolerance_m=ABS_TOL_M,
        relative_tolerance=REL_TOL,
        welzl_seed=seed,
        verify_diameter=True,
        verify_mec=True,
    )


def polygon_xy(result: dict) -> np.ndarray:
    return np.asarray(result["vertices"], dtype=float)


def bounds_with_margin(points: np.ndarray, fraction: float = 0.25) -> tuple[tuple[float, float], tuple[float, float]]:
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    span = np.maximum(hi - lo, 1.0)
    return (
        (float(lo[0] - fraction * span[0]), float(hi[0] + fraction * span[0])),
        (float(lo[1] - fraction * span[1]), float(hi[1] + fraction * span[1])),
    )


def add_region(ax, result: dict, *, alpha: float = 0.34, label: str = "定位区域") -> None:
    vertices = polygon_xy(result)
    ax.add_patch(
        Polygon(
            vertices,
            closed=True,
            facecolor=PALETTE["sky"],
            edgecolor=PALETTE["primary"],
            linewidth=1.4,
            alpha=alpha,
            label=label,
            zorder=3,
        )
    )
    ax.scatter(vertices[:, 0], vertices[:, 1], s=18, color=PALETTE["primary"], zorder=5)


def add_observation_rays(ax, observations: list[tuple[float, float, float]], delta_deg: float,
                         length: float, *, show_center: bool = True) -> None:
    for index, (x, y, bearing) in enumerate(observations, start=1):
        color = PALETTE["primary"] if index == 1 else PALETTE["secondary"]
        ax.add_patch(
            Wedge(
                (x, y),
                length,
                bearing - delta_deg,
                bearing + delta_deg,
                facecolor=color,
                edgecolor="none",
                alpha=0.12,
                zorder=0,
            )
        )
        for angle in (bearing - delta_deg, bearing + delta_deg):
            radians = math.radians(angle)
            ax.plot(
                [x, x + length * math.cos(radians)],
                [y, y + length * math.sin(radians)],
                color=color,
                linewidth=0.75,
                alpha=0.75,
                zorder=1,
            )
        if show_center:
            radians = math.radians(bearing)
            ax.plot(
                [x, x + length * math.cos(radians)],
                [y, y + length * math.sin(radians)],
                color=color,
                linewidth=0.9,
                linestyle="--",
                zorder=2,
            )
        ax.scatter([x], [y], marker="^", s=38, color=color, zorder=6)
        ax.annotate(f"$S_{index}$", (x, y), xytext=(4, 5), textcoords="offset points")


def draw_constraint_lines(ax, observations: list[tuple[float, float, float]], delta_deg: float,
                          xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    constraints = p1.observations_to_halfplanes(observations, delta_deg)
    colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["positive"]]
    xs = np.linspace(*xlim, 200)
    ys = np.linspace(*ylim, 200)
    for index, (a, b, c) in enumerate(constraints):
        color = colors[(index // 2) % len(colors)]
        if abs(b) >= abs(a):
            line_y = (c - a * xs) / b
            mask = (line_y >= ylim[0]) & (line_y <= ylim[1])
            ax.plot(xs[mask], line_y[mask], color=color, linewidth=0.9,
                    linestyle="-" if index % 2 == 0 else "--")
        else:
            line_x = (c - b * ys) / a
            mask = (line_x >= xlim[0]) & (line_x <= xlim[1])
            ax.plot(line_x[mask], ys[mask], color=color, linewidth=0.9,
                    linestyle="-" if index % 2 == 0 else "--")


def add_circle_results(ax, result: dict, *, counterexample: bool) -> None:
    direct = result["selected_farthest_pair_circle"]
    mec = result["minimum_enclosing_circle"]
    ax.add_patch(
        CirclePatch(
            direct["center_m"],
            direct["radius_m"],
            facecolor=PALETTE["secondary"],
            edgecolor=PALETTE["contrast"],
            linewidth=2.0 if counterexample else 1.5,
            linestyle="--",
            alpha=0.13,
            label="直径圆",
            zorder=1,
        )
    )
    ax.add_patch(
        CirclePatch(
            mec["center"],
            mec["radius"],
            facecolor="none",
            edgecolor=PALETTE["positive"],
            linewidth=1.5,
            linestyle=":" if not counterexample else "-.",
            label="最小覆盖圆",
            zorder=2,
        )
    )
    endpoints = np.asarray(result["diameter_endpoints_m"], dtype=float)
    ax.plot(endpoints[:, 0], endpoints[:, 1], color=PALETTE["accent"], linewidth=1.8,
            label="最远点对", zorder=6)
    ax.scatter([direct["center_m"][0]], [direct["center_m"][1]], marker="+", s=45,
               color=PALETTE["contrast"], zorder=7)


def export(fig, stem: str, registry: list[dict], *, category: str, claim: str) -> None:
    paths = export_figure(
        fig,
        FIGURES_DIR / stem,
        dpi=300,
        grayscale_preview=True,
        strict_layout=True,
        strict_design=True,
    )
    registry.append({"stem": stem, "category": category, "claim": claim, "files": paths})
    plt.close(fig)


def make_raw_figures(baseline: dict, baseline_result: dict, counterexample: dict,
                     counter_result: dict, registry: list[dict]) -> None:
    fig, ax = publication_subplots(width="report", aspect=0.58)
    add_observation_rays(ax, baseline["observations"], baseline["delta_deg"], 1350)
    add_region(ax, baseline_result)
    source = baseline["reference_source_m"]
    ax.scatter([source[0]], [source[1]], marker="*", s=75, color=PALETTE["dark"],
               label="参考源位置", zorder=7)
    stations = np.asarray([(x, y) for x, y, _ in baseline["observations"]], dtype=float)
    all_points = np.vstack((stations, polygon_xy(baseline_result), np.asarray([source], dtype=float)))
    xlim, ylim = bounds_with_margin(all_points, 0.08)
    ax.set(xlabel="$x$ / m", ylabel="$y$ / m", xlim=xlim, ylim=ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper right", ncols=2)
    export(fig, "raw_q1_baseline_measurements", registry, category="raw",
           claim="四组 ±1° 示向扇形在参考源附近形成五边形交集。")

    fig, ax = publication_subplots(width="report", aspect=0.60)
    add_observation_rays(ax, counterexample["observations"], counterexample["delta_deg"], 1200)
    vertices = polygon_xy(counter_result)
    target_center = vertices.mean(axis=0)
    ax.add_patch(Rectangle((target_center[0] - 32, target_center[1] - 32), 64, 64,
                           fill=False, edgecolor=PALETTE["contrast"], linewidth=1.2))
    ax.annotate("局部区域", target_center, xytext=(55, 42), textcoords="offset points",
                arrowprops={"arrowstyle": "->", "color": PALETTE["contrast"]},
                color=PALETTE["contrast"])
    inset = ax.inset_axes([0.60, 0.09, 0.35, 0.34])
    add_region(inset, counter_result, alpha=0.45)
    local_xlim, local_ylim = bounds_with_margin(vertices, 0.22)
    inset.set(xlim=local_xlim, ylim=local_ylim)
    inset.set_aspect("equal", adjustable="box")
    inset.set_xticks([])
    inset.set_yticks([])
    stations = np.asarray([(x, y) for x, y, _ in counterexample["observations"]], dtype=float)
    all_points = np.vstack((stations, vertices))
    xlim, ylim = bounds_with_margin(all_points, 0.08)
    ax.set(xlabel="$x$ / m", ylabel="$y$ / m", xlim=xlim, ylim=ylim)
    ax.set_aspect("equal", adjustable="box")
    export(fig, "raw_q1_counterexample_measurements", registry, category="raw",
           claim="三组题设允许的示向扇形可构造直径圆失效的六边形定位区域。")

    fig, axes = publication_subplots(1, 3, width="report", aspect=0.34, squeeze=False)
    for ax, gamma in zip(axes.ravel(), (30, 90, 150)):
        stations = np.asarray([
            (-1.0, 0.0),
            (-math.cos(math.radians(gamma)), -math.sin(math.radians(gamma))),
        ])
        ax.plot([stations[0, 0], 0], [stations[0, 1], 0], color=PALETTE["primary"],
                linestyle="--", linewidth=1.0)
        ax.plot([stations[1, 0], 0], [stations[1, 1], 0], color=PALETTE["secondary"],
                linestyle="--", linewidth=1.0)
        ax.scatter(stations[:, 0], stations[:, 1], marker="^", s=34,
                   color=[PALETTE["primary"], PALETTE["secondary"]])
        ax.scatter([0], [0], marker="*", s=58, color=PALETTE["dark"])
        ax.set_title(rf"$\gamma={gamma}^\circ$")
        ax.set(xlim=(-1.18, 1.18), ylim=(-1.18, 1.18))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
    export(fig, "raw_q1_angle_sweep_design", registry, category="raw",
           claim="固定站源距离，仅改变两条视线的交会角进行单因素扫描。")


def make_process_figures(baseline: dict, baseline_result: dict, counterexample: dict,
                         counter_result: dict, validation_rows: list[dict],
                         registry: list[dict]) -> None:
    for stem, case, result, claim in (
        ("process_q1_baseline_intersection", baseline, baseline_result,
         "八条边界直线求交并筛选得到五个可行顶点。"),
        ("process_q1_counterexample_intersection", counterexample, counter_result,
         "六条观测边界均成为有效边，交集形成六边形。"),
    ):
        vertices = polygon_xy(result)
        xlim, ylim = bounds_with_margin(vertices, 0.58)
        fig, ax = publication_subplots(width="report", aspect=0.64)
        draw_constraint_lines(ax, case["observations"], case["delta_deg"], xlim, ylim)
        add_region(ax, result, alpha=0.40)
        for index, (x, y) in enumerate(vertices):
            ax.annotate(rf"$V_{index}$", (x, y), xytext=(4, 4), textcoords="offset points")
        ax.set(xlabel="$x$ / m", ylabel="$y$ / m", xlim=xlim, ylim=ylim)
        ax.set_aspect("equal", adjustable="box")
        export(fig, stem, registry, category="process", claim=claim)

    diameter_calipers = np.asarray([row["diameter_calipers_m"] for row in validation_rows])
    diameter_brute = np.asarray([row["diameter_bruteforce_m"] for row in validation_rows])
    radius_welzl = np.asarray([row["radius_welzl_m"] for row in validation_rows])
    radius_enum = np.asarray([row["radius_enumeration_m"] for row in validation_rows])
    fig, axes = publication_subplots(1, 2, width="report", aspect=0.48, squeeze=False)
    ax1, ax2 = axes.ravel()
    ax1.scatter(diameter_brute, diameter_calipers, s=11, alpha=0.58,
                color=PALETTE["primary"], edgecolors="none")
    dmax = max(float(diameter_brute.max()), float(diameter_calipers.max()))
    ax1.plot([0, dmax], [0, dmax], color=PALETTE["dark"], linestyle="--", linewidth=0.9)
    ax1.set(xlabel="穷举直径 / m", ylabel="卡壳直径 / m", title="直径交叉校验")
    ax2.scatter(radius_enum, radius_welzl, s=11, alpha=0.58,
                color=PALETTE["positive"], edgecolors="none")
    rmax = max(float(radius_enum.max()), float(radius_welzl.max()))
    ax2.plot([0, rmax], [0, rmax], color=PALETTE["dark"], linestyle="--", linewidth=0.9)
    ax2.set(xlabel="枚举半径 / m", ylabel="Welzl 半径 / m", title="覆盖圆交叉校验")
    add_panel_labels(axes.ravel())
    export(fig, "process_q1_algorithm_crosscheck", registry, category="process",
           claim="240 组随机构型上，两组独立算法均落在恒等线上。")


def make_result_figures(baseline_result: dict, counter_result: dict,
                        angle_rows: list[dict], error_rows: list[dict],
                        registry: list[dict]) -> None:

    fig, ax = publication_subplots(width="single", aspect=0.95)
    add_region(ax, baseline_result, alpha=0.42)
    add_circle_results(ax, baseline_result, counterexample=False)
    vertices = polygon_xy(baseline_result)
    xlim, ylim = bounds_with_margin(vertices, 0.34)
    ax.set(xlabel="$x$ / m", ylabel="$y$ / m", xlim=xlim, ylim=ylim,
           title="覆盖成立")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", fontsize=7, framealpha=0.92)
    baseline_direct = baseline_result["selected_farthest_pair_circle"]
    ax.text(0.98, 0.03,
            rf"$D={baseline_result['diameter_m']:.4f}$ m" + "\n"
            + rf"$R_{{\max}}={baseline_direct['max_vertex_distance_m']:.4f}$ m" + "\n覆盖：是",
            transform=ax.transAxes, ha="right", va="bottom")
    export(fig, "result_q1_baseline_coverage", registry, category="result",
           claim="五边形算例可由所选最远点对的直径圆完全覆盖。")

    fig, ax = publication_subplots(width="single", aspect=0.95)
    add_region(ax, counter_result, alpha=0.42)
    add_circle_results(ax, counter_result, counterexample=True)
    vertices = polygon_xy(counter_result)
    direct = counter_result["selected_farthest_pair_circle"]
    center = np.asarray(direct["center_m"], dtype=float)
    distances = np.linalg.norm(vertices - center, axis=1)
    missed_index = int(np.argmax(distances))
    missed = vertices[missed_index]
    outside = vertices[distances > direct["radius_m"] + ABS_TOL_M]
    direction = (missed - center) / distances[missed_index]
    boundary = center + direct["radius_m"] * direction
    gap = distances[missed_index] - direct["radius_m"]

    ax.plot([boundary[0], missed[0]], [boundary[1], missed[1]],
            color=PALETTE["contrast"], linewidth=4.0, solid_capstyle="round",
            label=rf"超出段 $\Delta={gap:.2f}$ m", zorder=8)
    ax.scatter(outside[:, 0], outside[:, 1], marker="X", s=105,
               facecolors=PALETTE["contrast"], edgecolors="white", linewidths=1.1,
               zorder=9)
    ax.scatter([boundary[0]], [boundary[1]], marker="o", s=30,
               facecolors="white", edgecolors=PALETTE["contrast"], linewidths=1.3,
               zorder=9)
    ax.annotate(rf"超出圆周 $\Delta={gap:.2f}$ m", missed,
                xytext=(-6, 17), textcoords="offset points", ha="right",
                color=PALETTE["contrast"], fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": PALETTE["contrast"],
                            "linewidth": 1.3})
    xlim, ylim = bounds_with_margin(vertices, 0.34)
    ax.set(xlabel="$x$ / m", ylabel="$y$ / m", xlim=xlim, ylim=ylim,
           title="覆盖失效：顶点越界")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", fontsize=7, framealpha=0.92)
    counter_mec = counter_result["minimum_enclosing_circle"]
    ax.text(0.98, 0.03,
            rf"判据失败：$R_{{\max}}={direct['max_vertex_distance_m']:.2f}$ m"
            + "\n" + rf"$>D/2={direct['radius_m']:.2f}$ m",
            transform=ax.transAxes, ha="right", va="bottom",
            color=PALETTE["contrast"], fontweight="bold",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white",
                  "edgecolor": PALETTE["contrast"], "alpha": 0.94})
    export(fig, "result_q1_counterexample_noncoverage", registry, category="result",
           claim="六边形存在直径圆外顶点，直接否定普遍覆盖命题。")

    gamma = np.asarray([row["gamma_deg"] for row in angle_rows])
    angle_diameter = np.asarray([row["diameter_m"] for row in angle_rows])
    delta = np.asarray([row["delta_deg"] for row in error_rows])
    error_diameter = np.asarray([row["diameter_m"] for row in error_rows])
    fig, axes = publication_subplots(1, 2, width="report", aspect=0.48, squeeze=False)
    ax1, ax2 = axes.ravel()
    ax1.plot(gamma, angle_diameter, color=PALETTE["primary"], linewidth=1.5)
    ax1.axvline(90, color=PALETTE["neutral"], linestyle="--", linewidth=0.9)
    ax1.set(xlabel=r"交会角 $\gamma$ / (°)", ylabel="定位直径 $D$ / m", title="交会角敏感性")
    ax2.plot(delta, error_diameter, color=PALETTE["secondary"], linewidth=1.5)
    baseline_at_one = min(error_rows, key=lambda row: abs(row["delta_deg"] - 1.0))["diameter_m"]
    ax2.scatter([1.0], [baseline_at_one], s=28, color=PALETTE["contrast"], zorder=3)
    ax2.annotate("题设误差", (1.0, baseline_at_one), xytext=(7, 5),
                 textcoords="offset points", color=PALETTE["contrast"])
    ax2.set(xlabel=r"角误差界 $\delta$ / (°)", ylabel="定位直径 $D$ / m", title="误差界敏感性")
    add_panel_labels(axes.ravel())
    export(fig, "result_q1_sensitivity", registry, category="result",
           claim="直角交会附近不确定性最小，且误差界增大会系统性放大定位直径。")


def generate_angle_sweep() -> list[dict]:
    rows = []
    for gamma in np.linspace(10.0, 170.0, 81):
        angle = math.radians(float(gamma))
        observations = [
            (-1000.0, 0.0, 0.0),
            (-1000.0 * math.cos(angle), -1000.0 * math.sin(angle), float(gamma)),
        ]
        result = p1.solve_observations(observations, delta_deg=1.0, welzl_seed=RANDOM_SEED)
        rows.append({
            "gamma_deg": float(gamma),
            "diameter_m": result["diameter_m"],
            "area_m2": result["area_m2"],
            "eta": result["minimum_enclosing_diameter_ratio_eta"],
            "covers": result["selected_farthest_pair_circle"]["covers"],
        })
    return rows


def generate_error_sweep(baseline: dict) -> list[dict]:
    rows = []
    for delta in np.linspace(0.25, 3.0, 23):
        result = p1.solve_observations(
            baseline["observations"], delta_deg=float(delta), welzl_seed=RANDOM_SEED
        )
        rows.append({
            "delta_deg": float(delta),
            "diameter_m": result["diameter_m"],
            "area_m2": result["area_m2"],
            "eta": result["minimum_enclosing_diameter_ratio_eta"],
            "covers": result["selected_farthest_pair_circle"]["covers"],
        })
    return rows


def generate_validation_samples(sample_count: int = 240) -> list[dict]:
    rng = random.Random(RANDOM_SEED)
    rows = []
    for sample_id in range(sample_count):
        station_count = 3 + sample_id % 4
        phase = rng.uniform(0.0, 360.0)
        delta = rng.uniform(0.25, 2.0)
        observations = []
        for index in range(station_count):
            detector_angle = phase + index * 360.0 / station_count + rng.uniform(-8.0, 8.0)
            radius = rng.uniform(650.0, 1350.0)
            radians = math.radians(detector_angle)
            x, y = radius * math.cos(radians), radius * math.sin(radians)
            bearing = (detector_angle + 180.0) % 360.0
            observations.append((x, y, bearing))
        result = p1.solve_observations(
            observations,
            delta_deg=delta,
            welzl_seed=RANDOM_SEED + sample_id,
            verify_diameter=True,
            verify_mec=True,
        )
        diameter_check = result["diameter_verification"]
        mec_check = result["minimum_enclosing_circle_verification"]
        rows.append({
            "sample_id": sample_id,
            "station_count": station_count,
            "delta_deg": delta,
            "vertex_count": len(result["vertices"]),
            "diameter_calipers_m": result["diameter_m"],
            "diameter_bruteforce_m": diameter_check["bruteforce_diameter_m"],
            "diameter_abs_error_m": diameter_check["absolute_difference_m"],
            "radius_welzl_m": result["minimum_enclosing_circle"]["radius"],
            "radius_enumeration_m": mec_check["enumerated_radius_m"],
            "radius_abs_error_m": mec_check["absolute_radius_difference_m"],
            "eta": result["minimum_enclosing_diameter_ratio_eta"],
            "geometry_passed": result["geometry_validation"]["passed"],
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"不能写入空结果表：{path}")
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def case_row(name: str, result: dict) -> dict:
    direct = result["selected_farthest_pair_circle"]
    return {
        "case": name,
        "status": result["status"],
        "vertex_count": len(result["vertices"]),
        "area_m2": result["area_m2"],
        "diameter_m": result["diameter_m"],
        "diameter_radius_m": direct["radius_m"],
        "max_vertex_distance_m": direct["max_vertex_distance_m"],
        "minimum_enclosing_radius_m": result["minimum_enclosing_circle"]["radius"],
        "eta": result["minimum_enclosing_diameter_ratio_eta"],
        "diameter_circle_covers": direct["covers"],
    }


def main() -> None:
    started = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    apply_publication_style(language="zh", width="report")

    baseline = read_case(BASELINE_PATH)
    counterexample = read_case(COUNTEREXAMPLE_PATH)
    sensitivity_baseline = read_case(SENSITIVITY_BASELINE_PATH)
    baseline_result = solve_case(baseline)
    counter_result = solve_case(counterexample)

    if baseline_result["selected_farthest_pair_circle"]["covers"] is not True:
        raise RuntimeError("基准算例应由直径圆覆盖")
    if counter_result["selected_farthest_pair_circle"]["covers"] is not False:
        raise RuntimeError("反例必须存在直径圆外顶点")

    angle_rows = generate_angle_sweep()
    error_rows = generate_error_sweep(sensitivity_baseline)
    validation_rows = generate_validation_samples()
    if not all(row["geometry_passed"] for row in validation_rows):
        raise RuntimeError("随机构型中存在未通过后验校验的样本")

    case_rows = [
        case_row("pentagon_cover", baseline_result),
        case_row("hexagon_noncoverage", counter_result),
    ]
    write_csv(RESULTS_DIR / "q1_case_summary.csv", case_rows)
    write_csv(RESULTS_DIR / "q1_angle_sensitivity.csv", angle_rows)
    write_csv(RESULTS_DIR / "q1_error_sensitivity.csv", error_rows)
    write_csv(RESULTS_DIR / "q1_algorithm_validation.csv", validation_rows)

    figure_registry: list[dict] = []
    make_raw_figures(baseline, baseline_result, counterexample, counter_result, figure_registry)
    make_process_figures(
        baseline, baseline_result, counterexample, counter_result, validation_rows, figure_registry
    )
    make_result_figures(baseline_result, counter_result, angle_rows, error_rows, figure_registry)

    max_diameter_error = max(row["diameter_abs_error_m"] for row in validation_rows)
    max_radius_error = max(row["radius_abs_error_m"] for row in validation_rows)
    max_eta = max(row["eta"] for row in validation_rows)
    min_angle_row = min(angle_rows, key=lambda row: row["diameter_m"])
    summary = {
        "schema_version": 1,
        "experiment": "CUMCM 2026 B problem 1 numerical validation",
        "inputs": {
            "baseline": {"path": baseline["path"], "sha256": baseline["sha256"]},
            "counterexample": {
                "path": counterexample["path"],
                "sha256": counterexample["sha256"],
            },
            "sensitivity_baseline": {
                "path": sensitivity_baseline["path"],
                "sha256": sensitivity_baseline["sha256"],
            },
        },
        "parameters": {
            "random_seed": RANDOM_SEED,
            "absolute_tolerance_m": ABS_TOL_M,
            "relative_tolerance": REL_TOL,
            "random_validation_samples": len(validation_rows),
            "angle_sweep": {"min_deg": 10.0, "max_deg": 170.0, "count": len(angle_rows)},
            "error_sweep": {"min_deg": 0.25, "max_deg": 3.0, "count": len(error_rows)},
        },
        "case_results": case_rows,
        "sensitivity": {
            "minimum_angle_sweep_diameter_m": min_angle_row["diameter_m"],
            "minimum_at_gamma_deg": min_angle_row["gamma_deg"],
            "baseline_diameter_at_delta_1_deg_m": min(
                error_rows, key=lambda row: abs(row["delta_deg"] - 1.0)
            )["diameter_m"],
        },
        "validation": {
            "sample_count": len(validation_rows),
            "max_diameter_crosscheck_error_m": max_diameter_error,
            "max_radius_crosscheck_error_m": max_radius_error,
            "max_eta": max_eta,
            "jung_upper_bound": 2.0 / math.sqrt(3.0),
            "all_geometry_checks_passed": True,
        },
        "figures": figure_registry,
        "runtime_seconds": time.perf_counter() - started,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "provenance": {
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256(Path(__file__)),
            "solver": str(Path(p1.__file__).resolve()),
            "solver_sha256": sha256(Path(p1.__file__)),
            "command": "python code/q1_experiments.py",
        },
    }
    (RESULTS_DIR / "q1_experiment_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

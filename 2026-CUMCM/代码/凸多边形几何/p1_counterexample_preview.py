
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle as CirclePatch
from matplotlib.patches import Polygon

import p1


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "q1_triangle_counterexample.json"
OUTPUT = ROOT / "build" / "p1-counterexample-smoke"


def main() -> None:
    payload = json.loads(INPUT.read_text(encoding="utf-8"))
    result = p1.solve_observations(
        payload["observations"],
        delta_deg=payload["delta_deg"],
        verify_diameter=True,
        verify_mec=True,
    )
    if result["status"] != "polygon":
        raise RuntimeError(f"预期 polygon，实际为 {result['status']}")
    if result["selected_farthest_pair_circle"]["covers"]:
        raise RuntimeError("预期直径圆不能覆盖反例")
    if not result["geometry_validation"]["passed"]:
        raise RuntimeError("几何后验校验未通过")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    vertices = result["vertices"]
    circle = result["selected_farthest_pair_circle"]
    center = circle["center_m"]
    radius = circle["radius_m"]
    farthest = max(
        vertices,
        key=lambda point: math.hypot(point[0] - center[0], point[1] - center[1]),
    )

    fig, ax = plt.subplots(figsize=(5.0, 4.2), layout="constrained")
    ax.add_patch(Polygon(vertices, closed=True, facecolor="#56B4E9", alpha=0.35,
                         edgecolor="#0072B2", linewidth=1.6))
    ax.add_patch(CirclePatch(center, radius, fill=False, edgecolor="#D55E00",
                             linestyle="--", linewidth=1.6))
    ax.scatter(*zip(*vertices), color="#0072B2", s=24, zorder=3)
    ax.scatter([farthest[0]], [farthest[1]], color="#D55E00", marker="x", s=60,
               linewidths=2, zorder=4)
    ax.annotate("outside vertex", xy=farthest, xytext=(12, 4),
                textcoords="offset points", color="#D55E00")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Counterexample: diameter disk misses one polygon vertex")
    ax.spines[["top", "right"]].set_visible(False)
    preview_path = OUTPUT / "counterexample_preview.png"
    fig.savefig(preview_path, dpi=180)
    plt.close(fig)

    summary = {
        "input": str(INPUT),
        "status": result["status"],
        "diameter_m": result["diameter_m"],
        "diameter_circle_radius_m": radius,
        "max_vertex_distance_m": circle["max_vertex_distance_m"],
        "minimum_enclosing_radius_m": result["minimum_enclosing_circle"]["radius"],
        "eta": result["minimum_enclosing_diameter_ratio_eta"],
        "covers": circle["covers"],
        "geometry_validation": result["geometry_validation"],
        "preview": str(preview_path),
    }
    (OUTPUT / "counterexample_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

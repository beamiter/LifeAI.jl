#!/usr/bin/env python3
"""Draw the matched G1 rollout errors from the paired JSON report."""
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "benchmark_results" / "g1_mujoco_rollout"


def draw(report):
    rows = [r for r in report["cases"] if r["window"] == 32 and r["stride"] == 1]
    if [r["step"] for r in rows] != [1, 4, 8, 16, 32] or len({r["windows"] for r in rows}) != 1:
        raise ValueError("expected five horizons with matched origins")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="806" viewBox="0 0 1220 806" '
           'role="img" aria-labelledby="title desc">',
           '<title id="title">G1 forecast errors over 32 control steps</title>',
           '<desc id="desc">Lower values indicate smaller errors. Training with rollout states reduces '
           'long-horizon errors. Recorded actions alone predict foot contact and force more accurately.</desc>',
           '<rect width="1220" height="806" fill="#ffffff"/>']
    ink, muted, grid = "#172E45", "#516679", "#D6E1E8"
    colors = {"before": "#596787", "after": "#00776C", "recorded_actions": "#A45110"}

    def text(x, y, value, size=15, color=muted, bold=False, anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{color}" '
                   f'font-family="DejaVu Sans" font-size="{size}" font-weight="{weight}">{escape(str(value))}</text>')

    def line(points, color=grid, width=1, dashed=False):
        data = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        dash = ' stroke-dasharray="7 5"' if dashed else ""
        svg.append(f'<polyline points="{data}" fill="none" stroke="{color}" stroke-linejoin="round" '
                   f'stroke-width="{width}"{dash}/>')

    def marker(x, y, key):
        c = colors[key]
        if key == "before":
            svg.append(f'<rect x="{x-4:.2f}" y="{y-4:.2f}" width="8" height="8" fill="white" stroke="{c}" stroke-width="2.5"/>')
        elif key == "after":
            svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.6" fill="{c}"/>')
        else:
            svg.append(f'<path d="M{x:.2f} {y-5:.2f} l5 5 -5 5 -5 -5 Z" fill="{c}"/>')

    text(42, 47, "G1 walking forecasts", 31, ink, True)
    text(42, 80, f'{rows[0]["windows"]} overlapping windows from {report["test_episodes"]} held-out episodes. '
         "Lower values are better.", 17)
    for x, key, label in ((44,"before","Original"),(245,"after","Trained with rollout states"),
                          (610,"recorded_actions","Recorded actions only")):
        line([(x,117),(x+40,117)],colors[key],3,key=="recorded_actions")
        marker(x+20,117,key)
        text(x+53,123,label,17,ink)
    line([(42,145),(1178,145)])
    specs = [
        ("root_position_m", "Pelvis position RMS error (mm)", 50, 1000, 1),
        ("joint_rad", "Joint angle RMS error (rad)", 0.2, 1, 3),
        ("brier", "Foot contact Brier score", 0.25, 1, 3),
        ("force_mae_n", "Vertical force MAE (N)", 100, 1, 1),
    ]
    for i, (field, label, ymax, scale, digits) in enumerate(specs):
        x0, y0 = 101 + 575*(i%2), 212 + 283*(i//2)
        width, height = 408, 175
        text(x0-54, y0-26, label, 20, ink, True)
        for fraction in (0, 0.5, 1):
            y = y0+height*(1-fraction)
            line([(x0,y),(x0+width,y)])
            text(x0-12, y+5, f"{ymax*fraction:g}", anchor="end")
        xs = [x0+width*r["duration_s"]/rows[-1]["duration_s"] for r in rows]
        for x, r in zip(xs, rows):
            ms = round(r["duration_s"]*1000)
            text(x,y0+height+24, str(ms) + (" ms" if r is rows[-1] else ""),14,anchor="middle")
        for key, color in colors.items():
            if field not in rows[0][key]:
                continue
            values = [r[key][field]*scale for r in rows]
            if not all(0 <= value <= ymax for value in values):
                raise ValueError(f"axis limit exceeded for {field}")
            points = [(x,y0+height*(1-v/ymax)) for x,v in zip(xs,values)]
            line(points,color,3.2,key=="recorded_actions")
            for x, y in points:
                marker(x,y,key)
            text(xs[-1]+14,points[-1][1]+6,f"{values[-1]:.{digits}f}",17,color,True)
    line([(42,727),(1178,727)])
    text(42,760,"Each forecast uses the recorded action sequence. The action-only control estimates contact and force.",16)
    text(42,784,"Rolling windows overlap. The two held-out seeds cover flat ground, steps and a drop.",15)
    return "\n".join([*svg, "</svg>", ""])


if __name__ == "__main__":
    data = json.loads((ROOT / "tgi-contact-motion.json").read_bytes())
    (ROOT / "tgi-contact-motion.svg").write_text(draw(data))

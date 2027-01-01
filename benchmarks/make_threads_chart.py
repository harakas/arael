# Generates the threads bar chart committed as charts/v<version>/threads-light.svg
# / threads-dark.svg and embedded in the top-level README.md and src/lib.rs.
#
# Two panels side by side -- landmark SLAM at 1200 poses and bundle adjustment on
# Ladybug-372, both on an AMD Ryzen 9 7950X3D with an NVIDIA GeForce RTX 4090 --
# each a group of bars per system: one complete iteration at 1, 2, 4 and 8
# threads, light to dark, and a fifth bar, the GPU with 8 host threads
# (arael's GPU route; Ceres's CUDA_SPARSE factorization). cuNLS runs on the GPU
# only and has that bar alone. The number after the darkest bar and after the GPU
# bar is its speedup over one thread. The Benchmarks text of README.md and src/lib.rs
# quotes the speedups at 8 threads and on the GPU: update it with the data.
# Update the data after re-running the benchmarks (the commands are with each
# panel), then run:
#
#   python3 make_threads_chart.py
#
# Pure stdlib, no dependencies.

THREADS = [1, 2, 4, 8]

# Per panel: (title, [(label, [full_iter_ms at each of THREADS], kind, gpu_ms)])
# full-iter is one complete iteration: the second iteration of the full
# solve, timed inside it, the median over the rounds (benchmarks/README.md).
# An empty list is a system that runs on the GPU only.
# kind: "arael" the blue ramp, "other" the neutral ramp. gpu_ms: the full
# iteration on the GPU with 8 host threads, None for a system without one.
#
# Every run: ROUNDS=12 BENCH_NO_MEM=1 BENCH_THREADS=n CERES_BUILD=build-cuda,
# pinned to n cores (the harness default) with idle library threads asleep.
# The GPU runs add ARAEL_GPU=cuda and --features gpu-cuda at BENCH_THREADS=8,
# with Ceres's cuda row and cuNLS's (benchmarks/README.md, "Ceres with CUDA" and
# "cuNLS").
#
# The data: 2027-01-01, arael 0.11.2-dev (baf8b324), rustc 1.99.1 with the
# repository's flags, Ceres master bda17cf3 (unreleased) with SuiteSparse
# 7.6.1, OpenBLAS 0.3.26 and cuDSS 1.0.0, cuNLS 0.4.5 (43bb332), CUDA 12.9; one
# run of each. full-iter's standard error is at most 0.6% in every cell but two
# of the bundle adjustment: arael f32 at 8 threads (0.9%) and Ceres at 2 (1.6%).
PANELS = [
    # benchmarks/slam: SLAM_TRAJECTORY=eight SLAM_POSES=1200
    # BENCH_SYSTEMS='arael LM f64$,arael LM f32$,ceres sparse_cholesky$', on the
    # GPU 'arael LM f64$,arael LM f32$,ceres sparse_cholesky cuda$,cunls f32 schur cuda$'.
    # Ceres is sparse_cholesky, its best validated configuration on this scene;
    # cuNLS is schur, its faster one on both problems.
    ("Landmark SLAM -- 1200 poses, 21.6k params", [
        ("arael (f64)", [262.31, 147.05, 86.24, 58.91], "arael", 17.26),
        ("arael (f32)", [193.60, 106.27, 60.59, 41.02], "arael", 4.47),
        ("Ceres (LM)", [958.53, 651.43, 491.21, 406.73], "other", 78.98),
        ("cuNLS (f32)", [], "other", 6.90),
    ]),
    # benchmarks/bal: BAL_ONLY=372
    # BENCH_SYSTEMS='arael LM f64 schur$,arael LM f32 schur$,ceres sparse_schur$',
    # on the GPU 'arael LM f64 schur$,arael LM f32 schur$,ceres sparse_schur cuda$,cunls f32 schur cuda$'.
    # arael is its Schur route, Ceres sparse_schur; the iterative rows are
    # inexact and have no full iteration to plot.
    ("Bundle adjustment -- Ladybug-372, 146k params", [
        ("arael (f64)", [172.10, 99.06, 62.97, 44.07], "arael", 8.00),
        ("arael (f32)", [116.61, 66.20, 40.77, 27.92], "arael", 2.42),
        ("Ceres (LM)", [254.76, 158.19, 91.98, 60.91], "other", 92.76),
        ("cuNLS (f32)", [], "other", 2.86),
    ]),
]

# Axis per panel, in PANELS order: (x_max, tick).
AXES = [(1000.0, 250.0), (300.0, 100.0)]

TITLE = "Threads and GPU: time per iteration"
SUBTITLE = ("SLAM and bundle adjustment on an AMD Ryzen 9 7950X3D and an "
            "NVIDIA RTX 4090; lower is better.")
FOOT = [
    ("Bars from faint to full colour: 1, 2, 4, 8 threads. The orange bar is "
     "the GPU, with 8 threads on the host."),
    ("The number after the 8-thread bar and after the GPU bar is the speedup "
     "over one thread."),
    ("One complete iteration: the second of each solve, the median over 12 "
     "rounds; n threads run on n cores."),
    ("Ceres: master bda17cf3 (unreleased). On the GPU it factors with cuDSS "
     "and does the rest on the host."),
    ("cuNLS: NVIDIA's solver, 0.4.5. It runs on the GPU only, in f32, so it "
     "has no thread bars."),
    ("Time excludes setup -- assembly, ordering and symbolic factorization -- "
     "which every system pays once, in its first iteration."),
    ("Every bar reaches its problem's common optimum, cross-validated "
     "against Ceres."),
]

# The ramp: the system's fill blended toward the surface, one step per thread
# count, lightest for one thread. Blended to explicit colours rather than drawn
# with opacity, so every renderer shows the same ramp.
ALPHA = [0.35, 0.55, 0.75, 1.0]


def blend(fill, surface, alpha):
    """`fill` over `surface` at `alpha`, as a hex colour."""
    f = [int(fill[i:i + 2], 16) for i in (1, 3, 5)]
    s = [int(surface[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a * alpha + b * (1 - alpha)):02x}"
                         for a, b in zip(f, s))

THEMES = {
    "light": {
        "surface": "#fcfcfb", "border": "#e1e0d9", "grid": "#e1e0d9",
        "ink": "#0b0b0b", "secondary": "#5f5e58", "muted": "#85847c",
        "arael": "#2a78d6", "other": "#8f8e86", "gpu": "#f47230",
    },
    "dark": {
        "surface": "#1a1a19", "border": "#2c2c2a", "grid": "#2c2c2a",
        "ink": "#ffffff", "secondary": "#c0bfb8", "muted": "#908f88",
        "arael": "#3987e5", "other": "#77766f", "gpu": "#e76624",
    },
}

FONT = ("ui-sans-serif, system-ui, -apple-system, 'Segoe UI', "
        "Helvetica, Arial, sans-serif")

W = 880
MARGIN = 18
COL_GAP = 8
PANEL_W = (W - 2 * MARGIN - COL_GAP) // 2   # 418
LABEL_W = 84    # row labels, right-aligned; the longest ("arael (f64)") is 62
VALUE_W = 72    # room after a bar for "74.9 ms  3.6x"
PLOT_W = PANEL_W - LABEL_W - VALUE_W
BAR_H = 9
BAR_PITCH = 11
GROUP_GAP = 12
PANEL_TITLE_H = 20
AXIS_H = 20
HEADER_H = 58
MIN_BAR_W = 2.0     # a bar too short to see is drawn this wide


def group_h(row):
    """Height of a system's group: a bar per thread count, one more for a GPU."""
    return (len(row[1]) + (row[3] is not None)) * BAR_PITCH


def plot_h(rows):
    return sum(group_h(r) for r in rows) + (len(rows) - 1) * GROUP_GAP


PLOT_H = max(plot_h(rows) for _, rows in PANELS)
PANEL_H = PANEL_TITLE_H + PLOT_H + AXIS_H


def bar_path(x0, y, w, h, r):
    """Bar with the data end rounded, baseline end flat."""
    w = max(w, MIN_BAR_W)
    r = min(r, w / 2)
    return (f"M{x0},{y} L{x0 + w - r:.2f},{y} Q{x0 + w:.2f},{y} {x0 + w:.2f},{y + r} "
            f"L{x0 + w:.2f},{y + h - r} Q{x0 + w:.2f},{y + h} {x0 + w - r:.2f},{y + h} "
            f"L{x0},{y + h} Z")


def ms(v):
    """A bar's value: whole milliseconds, one decimal below ten."""
    return f"{v:.1f}" if v < 9.95 else f"{v:.0f}"


def render_panel(s, c, px, py, title, axis, rows):
    x_max, tick = axis
    plot_x = px + LABEL_W
    plot_top = py + PANEL_TITLE_H
    s.append(f'<text x="{px}" y="{py + 12}" font-size="12.5" '
             f'font-weight="600" fill="{c["ink"]}">{title}</text>')
    # gridlines + ticks
    t, ticks = 0.0, []
    while t <= x_max + 1e-9:
        ticks.append(t)
        t += tick
    for t in ticks:
        x = plot_x + t / x_max * PLOT_W
        s.append(f'<line x1="{x:.1f}" y1="{plot_top}" x2="{x:.1f}" '
                 f'y2="{plot_top + PLOT_H + 3}" stroke="{c["grid"]}" '
                 f'stroke-width="1"/>')
        label = f"{t:.0f} ms" if t == ticks[-1] else f"{t:.0f}"
        s.append(f'<text x="{x:.1f}" y="{plot_top + PLOT_H + 15}" '
                 f'font-size="10" text-anchor="middle" '
                 f'fill="{c["muted"]}">{label}</text>')
    gy = plot_top
    for row in rows:
        label, values, kind, gpu = row
        is_arael = kind == "arael"
        ty = gy + group_h(row) / 2 + 4
        weight = ' font-weight="600"' if is_arael else ""
        name_ink = c["ink"] if is_arael else c["secondary"]
        s.append(f'<text x="{plot_x - 8}" y="{ty:.1f}" font-size="11.5" '
                 f'text-anchor="end"{weight} fill="{name_ink}">{label}</text>')
        fill = c["arael"] if is_arael else c["other"]
        # the thread bars on the system's ramp, then the GPU bar in its own hue
        bars = [(v, blend(fill, c["surface"], a), i == len(values) - 1)
                for i, (v, a) in enumerate(zip(values, ALPHA))]
        if gpu is not None:
            bars.append((gpu, c["gpu"], True))
        for i, (v, colour, speedup) in enumerate(bars):
            y = gy + i * BAR_PITCH + (BAR_PITCH - BAR_H) / 2
            w = max(v / x_max * PLOT_W, MIN_BAR_W)
            s.append(f'<path d="{bar_path(plot_x, y, w, BAR_H, 3)}" '
                     f'fill="{colour}"/>')
            value = ms(v)
            if speedup and values:
                value += f", {values[0] / v:.1f}x"
            vy = y + BAR_H / 2 + 3.2
            s.append(f'<text x="{plot_x + w + 6:.1f}" y="{vy:.1f}" '
                     f'font-size="9.5"{weight} fill="{c["ink"]}">{value}</text>')
        gy += group_h(row) + GROUP_GAP


def legend(s, c):
    """Top right: the ramp's four swatches labelled with their thread count,
    then the GPU's."""
    x = W - MARGIN
    s.append(f'<text x="{x}" y="48" font-size="10.5" text-anchor="end" '
             f'fill="{c["secondary"]}">GPU</text>')
    x -= 29
    s.append(f'<rect x="{x - 10}" y="40" width="10" height="9" rx="2" '
             f'fill="{c["gpu"]}"/>')
    x -= 24
    for n, a in reversed(list(zip(THREADS, ALPHA))):
        s.append(f'<text x="{x}" y="48" font-size="10.5" text-anchor="end" '
                 f'fill="{c["secondary"]}">{n}</text>')
        x -= 14
        s.append(f'<rect x="{x - 10}" y="40" width="10" height="9" rx="2" '
                 f'fill="{blend(c["arael"], c["surface"], a)}"/>')
        x -= 16
    s.append(f'<text x="{x}" y="48" font-size="10.5" text-anchor="end" '
             f'fill="{c["secondary"]}">threads:</text>')


def arael_version():
    """Read the workspace version, so the stamp cannot drift from the code."""
    import os, re
    here = os.path.dirname(os.path.abspath(__file__))
    root = here
    for _ in range(4):
        manifest = os.path.join(root, "Cargo.toml")
        if os.path.exists(manifest):
            with open(manifest) as f:
                text = f.read()
            if 'name = "arael"' in text:
                m = re.search(r'^version = "([^"]+)"', text, re.M)
                if m:
                    # A dev tree's chart is for the release it is heading to.
                    return m.group(1).removesuffix("-dev")
        root = os.path.dirname(root)
    raise SystemExit("cannot find the arael version in any parent Cargo.toml")


def render(theme):
    c = THEMES[theme]
    foot_y = HEADER_H + PANEL_H + 18
    height = foot_y + len(FOOT) * 14 + 10

    s = []
    s.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" '
             f'height="{height}" viewBox="0 0 {W} {height}" '
             f'font-family="{FONT}">')
    s.append(f'<rect x="0.5" y="0.5" width="{W - 1}" height="{height - 1}" '
             f'rx="8" fill="{c["surface"]}" stroke="{c["border"]}"/>')
    s.append(f'<text x="{MARGIN}" y="30" font-size="15" font-weight="600" '
             f'fill="{c["ink"]}">{TITLE}</text>')
    s.append(f'<text x="{W - MARGIN}" y="30" font-size="11.5" text-anchor="end" '
             f'fill="{c["muted"]}">arael {arael_version()}</text>')
    s.append(f'<text x="{MARGIN}" y="48" font-size="11.5" '
             f'fill="{c["secondary"]}">{SUBTITLE}</text>')
    legend(s, c)

    for k, (title, rows) in enumerate(PANELS):
        px = MARGIN + k * (PANEL_W + COL_GAP)
        render_panel(s, c, px, HEADER_H, title, AXES[k], rows)

    for i, line in enumerate(FOOT):
        s.append(f'<text x="{MARGIN}" y="{foot_y + i * 14}" font-size="10.5" '
                 f'fill="{c["muted"]}">{line}</text>')
    s.append("</svg>")
    return "\n".join(s) + "\n"


def main():
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "charts", f"v{arael_version()}")
    os.makedirs(out, exist_ok=True)
    for theme in THEMES:
        path = os.path.join(out, f"threads-{theme}.svg")
        with open(path, "w") as f:
            f.write(render(theme))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

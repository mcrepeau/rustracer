#!/usr/bin/env python3
"""report_to_toml.py — turn an IGI/GIA grading-report PDF into a renderable
rustracer scene TOML with a [[gems]] block.

Usage:
    py report_to_toml.py REPORT.pdf [-o out.toml] [--material PRESET] [--cut CUT]
                                [--gap-mm 0.0] [--no-chart] [--lights] [--lifestyle] [--no-caustics] [--no-animation]

    py report_to_toml.py LG625469749.pdf            # writes scenes/LG625469749.toml

Standard library only: PDF text is pulled from FlateDecode content streams
with zlib + regex (works for IGI electronic-copy reports; GIA layouts are
matched best-effort). Fields that fail to parse are reported as warnings and
omitted from the TOML, so the output always loads.

Field mapping:
    Report number/date, Description  -> [[gems]] report + material preset
    Shape and Cutting Style          -> cut preset (see CUT_MAP)
    Measurements L x W x D mm        -> measurements_mm (ranges are averaged)
    Carat Weight                     -> carat
    Color Grade                      -> color_grade
    Proportions diagram (both layouts: 'crown% table% pavilion% culet depth% PROPORTIONS'
                                     and 'crown% pavilion% culet depth% table%')
                                     -> crown_pct / table_pct / pavilion_pct / depth_pct
    Girdle descriptor (single or range) -> girdle_pct (range -> midpoint)
    Girdle condition '(Faceted)'/'(Polished)'/'(Bruted)' -> girdle_finish
"""

import argparse
import math
import os
import re
import sys
import zlib

# ── PDF text extraction (stdlib only) ────────────────────────────────────────

def extract_pdf_text(path):
    data = open(path, "rb").read()
    chunks = []
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.S):
        try:
            d = zlib.decompress(m.group(1))
        except Exception:
            continue  # not a Flate stream (images, fonts, ...)
        # Text-show operators, in stream order; TJ arrays may interleave kerning.
        for op in re.finditer(rb"\[(.*?)\]\s*TJ|\(((?:[^()\\]|\\.)*)\)\s*Tj", d, re.S):
            if op.group(1) is not None:
                chunks.extend(re.findall(rb"\(((?:[^()\\]|\\.)*)\)", op.group(1)))
            else:
                chunks.append(op.group(2))
    text = b" ".join(chunks).decode("latin-1")
    return text.replace("\\(", "(").replace("\\)", ")")

# ── Report parsing ───────────────────────────────────────────────────────────

CUT_MAP = [
    ("OVAL", "brilliant"), ("ROUND", "brilliant"), ("BRILLIANT", "brilliant"),
    ("MODIFIED", "brilliant"),
    ("PRINCESS", "princess"),
    ("EMERALD", "step"),
    ("CUSHION", "cushion"),
    ("MARQUISE", "marquise"),
    ("PEAR", "pear"),
    ("RADIANT", "radiant"),
    ("ASSCHER", "asscher"),
    ("BAGUETTE", "baguette"),
    ("TRILLION", "trillion"), ("TRIANGLE", "trillion"),
    ("HEART", None),  # non-convex: not supported by the analytic shapes
]

MATERIAL_MAP = [
    ("SAPPHIRE", "sapphire"), ("RUBY", "ruby"), ("EMERALD", "emerald"),
    ("DIAMOND", "diamond"),
]

def cut_from_style(style, warnings):
    s = style.upper()
    for key, cut in CUT_MAP:
        if key in s:
            if cut is None:
                warnings.append("cut '%s' (heart) is non-convex and not supported "
                                "by the analytic shapes; falling back to 'brilliant'" % style)
                return "brilliant"
            return cut
    warnings.append("unknown cutting style '%s'; falling back to 'brilliant'" % style)
    return "brilliant"

def material_from_description(desc, warnings):
    d = desc.upper()
    for key, mat in MATERIAL_MAP:
        if key in d:
            return mat
    warnings.append("unknown description '%s'; defaulting material to 'diamond'" % desc)
    return "diamond"

# GIA-style girdle descriptor -> band thickness as % of the girdle diameter
GIRDLE_TO_PCT = {
    "Extremely Thin": 0.5, "Very Thin": 1.0, "Thin": 1.75, "Medium": 3.0,
    "Slightly Thick": 4.0, "Thick": 5.0, "Very Thick": 6.5, "Extremely Thick": 8.0,
}

def parse_measurements(text, warnings):

    m = re.search(r"Measurements\s+([\d.]+(?:\s*-\s*[\d.]+)?)\s*X\s*([\d.]+)\s*X\s*([\d.]+)\s*MM", text)
    if m:
        first = m.group(1)
        if "-" in first:  # "8.99 - 9.03 X 6.42 X 3.97 MM" -> average the range
            lo, hi = first.split("-")
            l = (float(lo) + float(hi)) / 2.0
        else:
            l = float(first)
        return [l, float(m.group(2)), float(m.group(3))]
    m = re.search(r"Measurements\s+([\d.]+(?:\s*-\s*[\d.]+)?)\s*X\s*([\d.]+)\s*MM", text)
    if m:  # round stone: "5.26 - 5.31 X 3.24 MM" = diameter range x depth
        first = m.group(1)
        if "-" in first:
            lo, hi = first.split("-")
            l = (float(lo) + float(hi)) / 2.0
        else:
            l = float(first)
        return [l, l, float(m.group(2))]
    warnings.append("no Measurements line found; size will come from carat only")
    return None

def parse_report(text):
    warnings = []
    f = {}
    m = re.search(r"(?:IGI Report (?:Number|No)|GIA Report (?:Number|No\.?))\s+([A-Z0-9]+)", text)
    f["report"] = m.group(1) if m else "unknown"
    if not m:
        warnings.append("no report number found")
    m = re.search(r"Description\s+(.+?)\s+Shape and Cutting Style", text, re.S)
    f["description"] = re.sub(r"\s+", " ", m.group(1)).strip() if m else "unknown"
    m = re.search(r"Shape and Cutting Style\s+(.+?)\s+Measurements", text, re.S)
    f["style"] = re.sub(r"\s+", " ", m.group(1)).strip() if m else "unknown"
    if not m:
        warnings.append("no Shape and Cutting Style found")
    m = re.search(r"Carat Weight\s+([\d.]+)\s*CARAT", text, re.I)
    f["carat"] = float(m.group(1)) if m else None
    if not m:
        warnings.append("no Carat Weight found")
    m = re.search(r"Color Grade\s+([D-Z])\b", text)
    f["color_grade"] = m.group(1) if m else "D"
    if not m:
        warnings.append("no Color Grade found; defaulting to D")
    m = re.search(r"Clarity Grade\s+([A-Z]{1,3}\s?\d?)", text)
    f["clarity"] = re.sub(r"\s+", "", m.group(1)) if m else "unknown"
    m = re.search(r"(\d{1,3}(?:\.\d+)?)%\s*(\d{1,3}(?:\.\d+)?)%\s*(\d{1,3}(?:\.\d+)?)%\s*"
                  r"([A-Za-z]+)\s*(\d{1,3}(?:\.\d+)?)%\s*PROPORTIONS", text)
    # proportions diagram order: crown%  table%  pavilion%  culet  depth%
    if m:
        f["crown_pct"], f["table_pct"], f["pavilion_pct"] = float(m.group(1)), float(m.group(2)), float(m.group(3))
        f["culet"], f["depth_pct"] = m.group(4), float(m.group(5))
    else:
        # Alternate layout (newer IGI electronic copies): crown% pavilion% culet depth% table%,
        # no PROPORTIONS keyword; the culet word anchors the match.
        m = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%\s*(\d{1,3}(?:\.\d+)?)\s*%\s*"
                      r"(Pointed|Very Small|Small|Medium|Slightly Large|Large|Very Large|Extremely Large)\s*"
                      r"(\d{1,3}(?:\.\d+)?)\s*%\s*(\d{1,3}(?:\.\d+)?)\s*%", text)
        if m:
            f["crown_pct"], f["pavilion_pct"] = float(m.group(1)), float(m.group(2))
            f["culet"], f["depth_pct"], f["table_pct"] = m.group(3), float(m.group(4)), float(m.group(5))
    if not m:
        warnings.append("no proportions diagram found; cut angles will use defaults")
        f["crown_pct"] = f["table_pct"] = f["pavilion_pct"] = f["depth_pct"] = None
    gw = "(Extremely Thin|Very Thin|Thin|Medium|Slightly Thick|Thick|Very Thick|Extremely Thick)"
    gm = re.search(gw + r"(?:\s*(?:To|to|-)\s*(" + gw + r"))?", text)
    f["girdle"] = gm.group(0) if gm else None
    if gm:
        lo = GIRDLE_TO_PCT[gm.group(1)]
        hi = GIRDLE_TO_PCT[gm.group(2)] if gm.group(2) else lo
        f["girdle_pct_val"] = (lo + hi) / 2.0   # ranges like "Slightly Thick To Thick" -> midpoint
    else:
        f["girdle_pct_val"] = None
    fm = re.search(r"\(\s*(Faceted|Polished|Bruted)\s*\)", text, re.I)
    f["girdle_finish"] = fm.group(1).lower() if fm else None
    m = re.search(r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s*\d{4}", text)
    f["date"] = m.group(0) if m else "unknown date"
    f["measurements_mm"] = parse_measurements(text, warnings)
    return f, warnings

# ── TOML emission ────────────────────────────────────────────────────────────

def render_toml(f, args):
    warnings = []
    cut = args.cut or cut_from_style(f["style"], warnings)
    material = args.material or material_from_description(f["description"], warnings)

    meas = f["measurements_mm"]
    if meas:
        l_mm, w_mm, d_mm = meas
    elif f["carat"]:
        l_mm = w_mm = (f["carat"] / 0.00355) ** (1.0 / 3.0)
        d_mm = None
    else:
        raise SystemExit("error: neither measurements nor carat weight found in the report")

    # Normalize so the stone's length is exactly 1 scene unit: all distances derive
    # from it, and the renderer's absolute t_min = 0.001 becomes 0.1% of the stone
    # (at mm->m scale a 9 mm stone is 0.009 units, so the epsilon is ~11% of it).
    scale = 1.0 / l_mm

    # "oval" only matters for brilliant cuts (smooth-ellipse girdle); step cuts
    # are rectangular by design, so L != W there is not an oval.
    oval = cut == "brilliant" and l_mm / w_mm > 1.05
    # pavilion height in mm = W * pavilion_pct/100 (see build_gem angle conversion)
    pav_mm = w_mm * (f["pavilion_pct"] or 41.0) / 100.0
    size = l_mm * scale                            # stone length in scene units (= 1)
    chart_width = args.chart_width if args.chart_width is not None else 180.0 / l_mm  # true 18 cm card
    # Optional grey-chart card under the stone: the OBJ is in centimetres
    # (18 cm wide, 0.4 cm tall); scale it so the card is --chart-width stone
    # lengths wide. Its top becomes the new "floor" the culet tip rests on.
    card_top = 0.0
    chart_scale = 0.0
    if args.chart:
        chart_scale = (chart_width * size) / 18.0   # OBJ units are cm
        card_top = 0.4 * chart_scale                     # OBJ y max = 0.4 cm
    girdle_mm = (f.get("girdle_pct_val") or 2.0) / 100.0 * w_mm   # girdle band thickness, mm
    crown_mm0 = w_mm * (f["crown_pct"] or 34.0) / 100.0          # crown height, mm
    # Support height (girdle centre -> contact point) for the chosen rest pose, mm.
    import math
    pav_ang = math.atan2(pav_mm, 0.5 * w_mm)          # pavilion angle from the report proportions
    support_mm = {"culet": pav_mm + 0.5 * girdle_mm,
                  "table": crown_mm0 + 0.5 * girdle_mm,
                  "pavilion": 0.5 * w_mm * math.sin(pav_ang) + 0.5 * girdle_mm * math.cos(pav_ang),
                  "girdle": 0.5 * w_mm}[args.rest_on]
    # gem centre y: rest_on adds the support height to center.y, so center.y
    # carries only the surface height (chart top) plus the air gap.
    cy = (support_mm + args.gap_mm) * scale + card_top
    dist = max(3.2 * size, 0.012)                  # still used for --lights scaling
    # Fixed default camera: look_at = stone centre, look_from = look_at + a fixed
    # offset, so framing is identical for every stone whatever the card height.
    crown_mm = w_mm * (f["crown_pct"] or 34.0) / 100.0
    # Aim at the stone's *visual* centre, not the girdle plane: the pavilion is deeper
    # than the crown and perspective lifts the crown, so aiming at the girdle leaves the
    # gem high in frame. Empirical correction for this camera: cy - (pav-crown)/6.
    la = (0.0, cy - (pav_mm - crown_mm) * scale / 6.0, 0.0)  # gem dead-centre in frame
    lf = (la[0] + 2.5840, la[1] + 2.1961, la[2] - 4.5380)   # look_from = la + fixed offset
    focus = math.dist(lf, la)                      # focus_dist = |look_from - look_at|

    # Staging: stone rests centered on the grey chart card (unless --no-chart) on a
    # pbr disk floor (radius 30), lit by the 8k lightbox HDR env map alone (--env to change);
    # --lights adds geometric softbox quads on top.
    bg_lines = ['type = "env_map"', 'path = "%s"' % args.env,
                'rotate_y = 270.0  # yaw the env map so its key light sits overhead: compact shadow + caustic under the culet']
    if not args.bg_env:
        if args.lifestyle:
            bg_lines.append('visible = { type = "gradient", top = [0.045, 0.052, 0.075], bottom = [0.006, 0.007, 0.012] }  # dark sweep; env map still lights')
        elif args.grey:
            bg_lines.append('visible = { type = "gradient", top = [0.32, 0.32, 0.32], bottom = [0.22, 0.22, 0.22] }  # mid-grey seamless sweep; env map still lights')
        else:
            bg_lines.append('visible = { type = "gradient", top = [1.0, 1.0, 1.0], bottom = [0.8, 0.8, 0.8] }  # white seamless sweep; env map still lights')
    staging = "lightbox studio HDR env map lights the scene; pbr disk floor (Blue Nile style)"
    if args.lifestyle:
        staging = ("dark hand-held-photo staging: dark sweep + dark matte floor + two warm skin-tone "
                   "bounce cards; render with --optics strong --exposure 1.15")
    lights_block = None
    if args.lights:
        s, d = size, dist

        def norm3(v):
            l = (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) ** 0.5
            return (v[0] / l, v[1] / l, v[2] / l)

        def quad(comment, center, normal, w, h, color):
            # light quad centred at `center`, facing `normal` (quads emit along u x v);
            # corner/u/v derive from an orthonormal basis in the panel plane
            nx, ny, nz = normal
            if abs(nz) > 0.999:
                ex = (1.0, 0.0, 0.0)
            else:
                ex = norm3((-ny, nx, 0.0))
            ey = (ny * ex[2] - nz * ex[1], nz * ex[0] - nx * ex[2], nx * ex[1] - ny * ex[0])
            cx, cyy, cz = center
            ox = cx - 0.5 * w * ex[0] - 0.5 * h * ey[0]
            oy = cyy - 0.5 * w * ex[1] - 0.5 * h * ey[1]
            oz = cz - 0.5 * w * ex[2] - 0.5 * h * ey[2]
            return [
                "[[lights]]   # " + comment,
                "corner = [%.5g, %.5g, %.5g]" % (ox, oy, oz),
                "u      = [%.5g, %.5g, %.5g]" % (w * ex[0], w * ex[1], w * ex[2]),
                "v      = [%.5g, %.5g, %.5g]" % (h * ey[0], h * ey[1], h * ey[2]),
                "color  = [%.5g, %.5g, %.5g]" % color,
                "",
            ]

        stone = (0.0, cy, 0.0)
        _lb = []  # quad list is cheap to build; emitted only with --lights
        # key overhead softbox, high enough to stay out of frame; lights the crown
        _lb += quad("key overhead softbox, high enough to stay out of frame; lights the crown",
                             (0.0, cy + 4.0 * d, 0.0), (0.0, -1.0, 0.0), 3.0 * s, 3.0 * s, (5.0, 5.0, 5.0))
        # left/right softboxes: OVERHEAD and angled down at the stone, so they stay above
        # the camera top ray at every turntable angle (never in frame) while still raking
        # crisp streaks across the crown facets
        lc = (-1.8 * s, cy + 1.8 * d, -0.6 * s)
        _lb += quad("left softbox: overhead, angled at the stone (cool streaks)",
                             lc, norm3((stone[0] - lc[0], stone[1] - lc[1], stone[2] - lc[2])),
                             1.7 * s, 1.7 * s, (4.0, 4.2, 4.6))
        rc = (1.8 * s, cy + 1.8 * d, -0.6 * s)
        _lb += quad("right softbox: overhead, angled at the stone (warm streaks)",
                             rc, norm3((stone[0] - rc[0], stone[1] - rc[1], stone[2] - rc[2])),
                             1.7 * s, 1.7 * s, (4.6, 4.2, 4.0))
        # front fill: horizontal strip high above the camera side, out of frame at any
        # orbit angle; lifts the crown facing the default camera
        _lb += quad("front fill: high strip above the camera side, out of frame at any orbit angle",
                             (0.0, cy + 3.2 * d, -3.2 * s), (0.0, -1.0, 0.0), 4.0 * s, 1.2 * s, (2.0, 2.0, 2.0))
        lights_block = _lb[:-1]  # drop trailing ""

    if args.lifestyle:
        # Two warm skin-tone bounce cards (verified on LG702531654): one upper-left for a
        # soft warm pool on the floor, one low front-right just outside the frame so its
        # reflection lands in the pavilion facets. Coordinates scale with the stone size.
        s = size
        warm = [
            "[[lights]]   # warm bounce card upper-left (skin tone): soft warm pool on the floor",
            "corner = [%.5g, %.5g, %.5g]" % (-0.2 * s, cy + 2.9325, -1.2 * s),
            "u      = [%.5g, %.5g, %.5g]" % (-3.0 * s, 0.0, 0.0),
            "v      = [%.5g, %.5g, %.5g]" % (0.0, -2.8 * s, -1.4 * s),
            "color  = [4.0, 2.4, 1.3]",
            "",
            "[[lights]]   # warm bounce card low front-right, just outside the frame; reflection lands in the pavilion",
            "corner = [%.5g, %.5g, %.5g]" % (2.4 * s, cy - 0.6675, -3.2 * s),
            "u      = [%.5g, %.5g, %.5g]" % (2.0 * s, 0.2 * s, 0.6 * s),
            "v      = [%.5g, %.5g, %.5g]" % (0.0, 1.6 * s, 0.8 * s),
            "color  = [5.0, 3.0, 1.6]",
            "",
        ]
        lights_block = (lights_block or []) + warm[:-1]  # drop trailing ""

    def esc(t):
        return t.replace("\\", "\\\\").replace('"', '\\"')

    lines = []
    lines.append("# Scene generated by report_to_toml.py from %s" % os.path.basename(args.pdf))
    lines.append("# IGI report %s (%s): %s, %s," % (f["report"], f["date"], f["description"], f["style"]))
    if f["carat"]:
        desc = "%.6g ct, color %s, clarity %s" % (f["carat"], f["color_grade"], f["clarity"])
        if d_mm:
            desc += ", %.6g x %.6g x %.6g mm" % (l_mm, w_mm, d_mm)
        else:
            desc += ", %.6g mm diameter" % l_mm
        lines.append("# " + desc)
    if f["table_pct"] is not None:
        lines.append("# table %.6g%%, crown %.6g%% / pavilion %.6g%%, depth %.6g%%, culet %s, girdle %s"
                     % (f["table_pct"], f["crown_pct"], f["pavilion_pct"], f["depth_pct"], f["culet"], f.get("girdle") or "n/a"))
    lines.append("#")
    if args.chart:
        lines.append("# Staging: stone rests centered on a grey chart card (%.6g stone lengths wide); " % chart_width + staging + ";")
        lines.append("#          (needs the local greyChart OBJ+TIFF in scenes/assets; regenerate with --no-chart to skip)")
    else:
        lines.append("# Staging: stone rests on the floor (culet tip + %.6g mm gap); " % args.gap_mm + staging + ";")
    lines.append("# Lighting: %s only" % args.env + (" plus [[lights]] softbox quads (--lights)" if args.lights else "") + ";")
    lines.append("# caustics on. Interactive view:  cargo run --release -- --scene scenes/" + os.path.basename(args.output))
    lines.append("# Render still:     --render --preset final --width 480 --height 300 --output out.png")
    if args.lifestyle:
        lines.append("# Lifestyle still:  --render --preset final --optics strong --exposure 1.15 --frames 1 --width 960 --height 600 --output lifestyle.png")
    lines.append("# Render turntable: --render --preset final --width 1280 --height 720 --output frames")
    lines.append("#                   (the [animation.orbit] block at the bottom frames the stone automatically)")
    lines.append("# Gem-spin still series:  py spin_stills.py <this file>   (one crisp still per --spin <deg>, no blur)")
    lines.append("")
    lines.append('name = "%s %s"' % (f["report"], f["style"]))
    lines.append("")
    lines.append("[camera]")
    lines.append("look_from  = [%.4f, %.4f, %.4f]" % lf)
    lines.append("look_at    = [%.4f, %.4f, %.4f]" % la)
    lines.append("vfov       = 20.0")
    lines.append("aperture   = 0.000")
    lines.append("focus_dist = %.5g" % focus)
    lines.append("move_speed = %.5g" % (focus / 28.0))
    lines.append("")
    lines.append("[background]")
    lines.extend(bg_lines)
    lines.append("")
    lines.append("[[objects]]")
    lines.append('shape    = { type = "disk", center = [0, 0, 0], normal = [0, 1, 0], radius = 30 }')
    # Floor disk: mid-grey under the chart card, near-white without it so the stone's
    # shadow reads against a seamless white sweep.
    if args.lifestyle:
        # dark matte surface: at the default camera pitch the frame is all floor,
        # so the floor material sets the mood of the shot
        floor_albedo, floor_rough = '[0.025, 0.027, 0.035]', 0.85
    else:
        if args.grey:
            floor_albedo = '[0.17, 0.16, 0.155]'
            floor_rough = 0.6
        else:
            floor_albedo = '[0.9, 0.9, 0.9]' if not args.chart else '[0.5, 0.48, 0.46]'
            floor_rough = 0.5
    lines.append('material = { type = "pbr", albedo = %s, roughness = %.6g, metallic = 0.0 }' % (floor_albedo, floor_rough))
    lines.append("")
    if args.chart:
        lines.append("[[objects]]")
        lines.append('# grey chart card the stone rests on (OBJ in cm: %s)' % args.chart_obj)
        lines.append('shape    = { type = "mesh", path = "%s" }' % args.chart_obj)
        lines.append('material = { type = "textured_pbr", albedo_path = "%s", roughness = 0.9, metallic = 0.0 }' % args.chart_tex)
        lines.append("scale    = %.6g              # card 18 cm wide -> %.6g stone lengths" % (chart_scale, chart_width))
        lines.append("translate = [0.0, 0.0, -0.4]  # card shifted back 0.4; bottom on the floor, top at y = %.6g" % card_top)
        lines.append("")
    if lights_block:
        lines.extend(lights_block)
        lines.append("")
    lines.append("")
    lines.append("[[gems]]")
    lines.append('report          = "%s"' % esc('%s (IGI %s, %s)' % (f["report"], f["date"], f["description"])))
    if f["carat"]:
        lines.append("carat           = %.6g" % f["carat"])
    if meas:
        note = "   # L x W x depth, mm" + (" -> oval" if oval else "")
        lines.append("measurements_mm = [%.6g, %.6g, %.6g]%s" % (l_mm, w_mm, d_mm, note))
    if f["table_pct"] is not None:
        lines.append("table_pct       = %.6g" % f["table_pct"])
        lines.append("crown_pct       = %.6g                 # %% of minor axis" % f["crown_pct"])
        lines.append("pavilion_pct    = %.6g" % f["pavilion_pct"])
        lines.append("depth_pct       = %.6g" % f["depth_pct"])
    gp = f.get("girdle_pct_val") or 2.0
    lines.append("girdle_pct       = %.6g                 # girdle band, %% of diameter (report: %s)" % (gp, f.get("girdle") or "n/a"))
    if f.get("girdle_finish"):
        lines.append('girdle_finish     = "%s"              # girdle condition from the report (brilliant cuts)' % f["girdle_finish"])
    if oval and cut == "brilliant":
        lines.append("girdle_facets   = 64      # smooth oval outline (16 would show polygon edges)")
    lines.append('color_grade     = "%s"' % f["color_grade"])
    lines.append('cut             = "%s"' % cut)
    lines.append('material        = "%s"' % material)
    lines.append("polish          = 0.02                 # per-facet micro-tilt, radians (polish marks; 0 = optical-perfect)")
    surface_y = card_top + args.gap_mm * scale if args.chart else args.gap_mm * scale
    if args.chart:
        lines.append("center          = [0.0, %.5g, 0.0]   # resting surface: chart top y=%.6g + %.6g mm gap" % (surface_y, card_top, args.gap_mm))
    else:
        lines.append("center          = [0.0, %.5g, 0.0]   # resting surface y=0 + %.6g mm gap" % (surface_y, args.gap_mm))
    lines.append('rest_on         = "%s"              # deterministic rest pose; center.y = surface + support height from the cut' % args.rest_on)
    lines.append("scale_mm        = %.6g               # mm -> scene units (stone length = 1)" % scale)
    lines.append("")
    if not args.no_caustics:
        lines.append("[caustics]")
        lines.append("enabled       = true")
        lines.append("gather_radius = %.5g" % (0.03 * w_mm * scale))
        lines.append("num_photons   = 8000000")
        lines.append("")

    if not args.no_animation:
        # Auto-framed 360-degree orbit matching the still camera: radius, height and
        # start_angle derive from look_from (orbit angle 0 = +Z), look_at is the same
        # point, so frame 0 of the turntable is exactly the still shot and the framing
        # is identical for every stone (stone length = 1 scene unit, vfov = 20 deg).
        orb_r = math.hypot(lf[0], lf[2])
        orb_a = math.degrees(math.atan2(lf[0], lf[2]))
        lines.append("# --- Animation: 360-degree orbit matching the still camera (frame 0 = still shot) ---")
        lines.append("[animation]")
        lines.append("fps      = 24")
        lines.append("duration = 4.0   # 96 frames")
        lines.append("")
        lines.append("[animation.orbit]")
        lines.append("center      = [0.0, 0.0, 0.0]    # orbit axis (XZ only; Y comes from `height`)")
        lines.append("radius      = %.5g              # horizontal distance of look_from" % orb_r)
        lines.append("height      = %.5g              # look_from y" % lf[1])
        lines.append("look_at     = [%.4f, %.4f, %.4f]  # same as the still camera" % la)
        lines.append("start_angle = %.5g              # orbit angle of look_from" % orb_a)
        lines.append("end_angle   = %.5g              # full 360-degree orbit" % (orb_a + 360.0))
        lines.append("vfov        = 20.0")
        lines.append("focus_dist  = %.5g" % focus)
        lines.append("")
    return "\n".join(lines), warnings, dict(cut=cut, material=material, oval=oval)

# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="IGI/GIA report PDF -> rustracer [[gems]] scene TOML")
    ap.add_argument("pdf")
    ap.add_argument("-o", "--output", default=None, help="output .toml (default: scenes/<report>.toml next to this script)")
    ap.add_argument("--material", default=None, help="override material preset (diamond|sapphire|ruby|emerald)")
    ap.add_argument("--cut", default=None, help="override cut preset (brilliant|step|princess|...)")
    ap.add_argument("--gap-mm", type=float, default=0.0, help="air gap under the stone, mm (default 0.0: contact, real shadow)")
    ap.add_argument("--rest-on", choices=["culet", "table", "pavilion", "girdle"], default="culet",
                    help="resting pose emitted as rest_on (default culet: tip in contact)")
    ap.add_argument("--grey", action="store_true",
                    help="mid-grey seamless sweep + mid-grey floor: the stone reads against a neutral grey, not white (between default white and --lifestyle dark)")
    ap.add_argument("--no-chart", dest="chart", action="store_false",
                    help="no grey chart card under the stone (default: card on, stone resting centered on it)")
    ap.add_argument("--lights", action="store_true",
                    help="add geometric [[lights]] softbox quads on top of env-map lighting (default: env map only)")
    ap.add_argument("--chart-width", type=float, default=None,
                    help="chart card width in stone lengths (default: 180/L_mm = true 18 cm card scale)")
    ap.add_argument("--chart-obj", default="assets/greyChart_OBJ.obj", help="grey chart OBJ path (cm units)")
    ap.add_argument("--chart-tex", default="assets/greyChart_default_default_COL_sRGB.tiff",
                    help="grey chart albedo TIFF (sRGB, decoded to linear at sample time)")
    ap.add_argument("--env", default="assets/studio_small_09_8k.hdr",
                    help="env map path relative to scenes/ (default: assets/studio_small_09_8k.hdr, 8k lightbox; .hdr or .exr)")
    ap.add_argument("--bg-env", action="store_true",
                    help="keep the env map visible as the background (default: white seamless solid backdrop, env map lights only)")
    ap.add_argument("--lifestyle", action="store_true",
                    help="dark hand-held-photo staging: dark gradient backdrop, dark matte floor (implies --no-chart), "
                         "two warm skin-tone bounce cards; pair with --optics strong --exposure 1.15")
    ap.add_argument("--no-caustics", action="store_true")
    ap.add_argument("--no-animation", action="store_true",
                    help="do not emit the [animation] / [animation.orbit] turntable block")
    args = ap.parse_args()
    if args.lifestyle:
        args.chart = False  # the phone-photo look has no grey chart card under the stone

    if not os.path.exists(args.pdf):
        raise SystemExit("error: %s not found" % args.pdf)
    text = extract_pdf_text(args.pdf)
    if len(text) < 200:
        raise SystemExit("error: could not extract text from %s "
                         "(got %d chars; scanned/image-only PDF?)" % (args.pdf, len(text)))
    f, warnings = parse_report(text)
    if args.output is None:
        scenes_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scenes")
        args.output = os.path.join(scenes_dir, os.path.splitext(os.path.basename(args.pdf))[0] + ".toml")
    toml, warnings2, info = render_toml(f, args)
    warnings += warnings2

    with open(args.output, "w", encoding="utf-8") as fh:  # platform line endings (CRLF on Windows)
        fh.write(toml)

    print("report   : %s (%s)" % (f["report"], f["date"]))
    print("stone    : %s / %s  ->  cut = %s, material = %s" % (f["description"], f["style"], info["cut"], info["material"]))
    if f["carat"]:
        print("weight   : %.6g ct" % f["carat"])
    if f["measurements_mm"]:
        print("measured : %s mm%s" % (f["measurements_mm"], " (oval)" if info["oval"] else ""))
    if f["table_pct"] is not None:
        print("props    : table %.6g%%  crown %.6g%%  pavilion %.6g%%  depth %.6g%%  culet %s"
              % (f["table_pct"], f["crown_pct"], f["pavilion_pct"], f["depth_pct"], f["culet"]))
    print("grades   : color %s, clarity %s" % (f["color_grade"], f["clarity"]))
    for w in warnings:
        print("warning  : %s" % w, file=sys.stderr)
    print("wrote    : %s" % args.output)

if __name__ == "__main__":
    main()

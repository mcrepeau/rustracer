"""Read the English GIA round-brilliant facsimile layout."""

import base64
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import subprocess


# Label rectangles in the reference 685 x 448 diagram. Scale to the size
# of the embedded diagram, keeping the dimension lines outside each crop.
DIAGRAM_LABELS = {
    "star_pct": (128, 11, 201, 46),
    "table_pct": (367, 5, 439, 41),
    "crown_pct": (449, 60, 550, 94),
    "crown_angle": (589, 54, 672, 87),
    "depth_pct": (398, 128, 498, 159),
    "pavilion_pct": (448, 173, 550, 203),
    "pavilion_angle": (590, 159, 675, 191),
    "girdle": (3, 64, 122, 229),
    "lower_half_pct": (218, 295, 291, 324),
    "culet": (400, 336, 485, 368),
}

NUMBER = r"\d+(?:\.\d+)?"


def report_fields(text):
    if not re.search(r"^GIA (?:NATURAL )?DIAMOND GRADING REPORT\s*$", text, re.M | re.I):
        raise ValueError("expected an English GIA Natural Diamond Grading Report")

    def field(label, pattern):
        match = re.search(r"^" + label + r"[ .:\t]+" + pattern + r"[ \t]*$", text, re.M | re.I)
        if not match:
            raise ValueError(f"could not read GIA field '{label}'")
        return match.groups()

    report, = field(r"GIA Report (?:Number|No\.?)", r"(\d{7,12})")
    style, = field("Shape and Cutting Style", r"([^\n]+?)")
    if style.casefold() != "round brilliant":
        raise ValueError(f"GIA cutting style '{style}' is outside the supported round-brilliant layout")
    dimensions = rf"({NUMBER})\s*[-\u2013\u2014]\s*({NUMBER})\s*[x\u00d7]\s*({NUMBER})\s*mm"
    low, high, depth = map(float, field("Measurements", dimensions))
    if not 0 < depth < low <= high:
        raise ValueError("invalid GIA round-brilliant measurements")
    diameter = (low + high) / 2
    carat, = field("Carat Weight", rf"({NUMBER})\s*carats?")
    color, = field("Color Grade", r"([D-Z])")
    clarity, = field("Clarity Grade", r"(FL|IF|(?:VVS|VS|SI|I)\s*[1-3])")
    date = re.search(r"^[A-Za-z]+ \d{1,2}, \d{4}$", text, re.M)
    if float(carat) <= 0:
        raise ValueError("GIA carat weight must be positive")
    return {
        "lab": "GIA", "report": report, "description": "NATURAL DIAMOND",
        "style": style.upper(), "carat": float(carat), "color_grade": color.upper(),
        "clarity": "".join(clarity.upper().split()),
        "date": date.group() if date else "unknown date",
        "diameter_range_mm": (low, high), "measurements_mm": [diameter, diameter, depth],
    }


def diagram_fields(labels, measurements):
    def percent(text):
        # Windows OCR sometimes reads the percent sign as 0/0.
        match = re.fullmatch(rf"({NUMBER})\s*(?:%|0\s*/\s*0)", text.strip())
        return float(match[1]) if match else None

    def angle(text):
        # The degree sign can come back as a trailing zero after the decimal.
        match = re.fullmatch(r"(\d{2}\.\d)(?:\s*[\u00b0o0])?", text.strip().lstrip("'"))
        return float(match[1]) if match else None

    girdle = re.fullmatch(r"(.+?)\s*\((faceted|polished|bruted)\)\s*(.*)", labels["girdle"], re.I)
    fields = {key: percent(labels[key]) for key in ("table_pct", "crown_pct", "pavilion_pct", "depth_pct")}
    fields.update({key: angle(labels[key]) for key in ("crown_angle", "pavilion_angle")})
    fields["girdle_pct_val"] = percent(girdle[3]) if girdle else None
    bounds = {
        "table_pct": (30, 85), "crown_pct": (3, 30), "pavilion_pct": (25, 65),
        "depth_pct": (40, 85), "crown_angle": (10, 65), "pavilion_angle": (25, 55),
        "girdle_pct_val": (0, 15),
    }
    for key, (low, high) in bounds.items():
        if fields[key] is None or not low <= fields[key] <= high:
            raise ValueError(f"could not read a plausible GIA {key} from the proportions diagram")

    diameter, _, depth_mm = measurements
    crown = (100 - fields["table_pct"]) / 2 * math.tan(math.radians(fields["crown_angle"]))
    pavilion = 50 * math.tan(math.radians(fields["pavilion_angle"]))
    if (abs(fields["depth_pct"] - 100 * depth_mm / diameter) > 0.7
            or abs(fields["crown_pct"] - crown) > 1.5
            or abs(fields["pavilion_pct"] - pavilion) > 1.5
            or abs(fields["depth_pct"] - crown - pavilion - fields["girdle_pct_val"]) > 3):
        raise ValueError("GIA proportions are inconsistent with the measurements or facet angles")

    culet = " ".join(labels["culet"].casefold().split())
    if culet not in {"none", "very small", "small", "medium", "slightly large", "large", "very large"}:
        raise ValueError("could not read the GIA culet grade from the proportions diagram")
    fields.update(girdle=girdle[1].strip(), girdle_finish=girdle[2].lower(), culet=culet)
    for key in ("star_pct", "lower_half_pct"):
        value = percent(labels[key])
        if value is not None and 0 < value < 100:
            fields[key] = value
    return fields


def read_labels(diagram):
    from PIL import Image, ImageOps

    diagram = diagram.convert("L").resize((685, 448), Image.Resampling.LANCZOS)
    images = {}
    for key, box in DIAGRAM_LABELS.items():
        crop = diagram.crop(box)
        scale = 0.75 if key == "culet" else 0.5
        crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        ImageOps.expand(crop, border=(24, 22, 24, 22), fill=255).save(buffer, format="PNG")
        images[key] = base64.b64encode(buffer.getvalue()).decode("ascii")

    script = Path(__file__).with_name("gia_ocr.ps1").read_text(encoding="utf-8")
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            input=json.dumps(images), encoding="utf-8", capture_output=True, check=True, timeout=30,
        )
    except subprocess.CalledProcessError as exc:
        details = (exc.stderr or exc.stdout).strip().splitlines()
        details = details[0] if details else f"exit code {exc.returncode}"
        raise ValueError(f"Windows OCR could not read the GIA diagram ({details})") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"could not run Windows OCR for the GIA diagram ({exc})") from exc
    return json.loads(result.stdout)


def parse_pdf(path):
    if os.name != "nt":
        raise ValueError("GIA facsimile import currently requires Windows with English OCR installed")
    try:
        import pdfplumber
    except ModuleNotFoundError as exc:
        raise ValueError("install the GIA PDF dependency with 'py -m pip install pdfplumber'") from exc

    with pdfplumber.open(path) as pdf:
        page = pdf.pages[0]
        width, height = page.width, page.height
        panel = page.crop((0, height * 0.11, width / 3, height)).filter(
            lambda obj: obj["object_type"] == "char" and obj["size"] >= 5
        )
        fields = report_fields(panel.extract_text())
        diagrams = [img for img in page.images
                    if width / 3 < img["x0"] < img["x1"] < width * 2 / 3
                    and height * 0.16 < img["top"] < img["bottom"] < height * 0.48
                    and 1.42 < img["width"] / img["height"] < 1.64]
        if len(diagrams) != 1:
            raise ValueError("could not locate the proportions image in the GIA facsimile")
        # Read the embedded image at native resolution, independent of where the
        # PDF puts it on the page. This layout embeds its diagram as a JPEG.
        from PIL import Image

        try:
            with Image.open(BytesIO(diagrams[0]["stream"].get_data())) as diagram:
                labels = read_labels(diagram)
        except OSError as exc:
            raise ValueError("could not decode the embedded GIA proportions image") from exc

    fields.update(diagram_fields(labels, fields["measurements_mm"]))
    warnings = []
    if fields["culet"] != "none":
        warnings.append("the renderer models a pointed culet; the reported culet grade is stored as metadata")
    return fields, warnings

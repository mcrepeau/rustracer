# Roadmap

Features planned but not yet implemented. Each entry has enough context to
pick up cold: goal, scope, where to touch, design decisions already made, and
acceptance criteria.

## 1. GIA report parser (report_to_toml.py)

**Goal.** `report_to_toml.py` currently parses IGI report PDFs only. Add GIA
grading-report support so GIA PDFs produce the same `[[gems]]` scene TOML.

**Current state.** `report_to_toml.py` extracts fields from the PDF text with
IGI-oriented keyword/regex profiles (proportions diagram order
`crown% table% pavilion% culet depth% PROPORTIONS`, measurements line,
"LABORATORY GROWN"/"NATURAL" origin, etc.), then emits a scene with
`center`/`rest_on`, `[caustics]`, optional chart card / lights / animation.

**Scope / design.**
- Add a lab-detection step: read the PDF header/text, detect "GIA" vs "IGI"
  (e.g. "GIA" logo text / report number format), select the extraction
  profile accordingly. Keep one code path for scene emission.
- GIA layout differences to handle: proportions often given as a diagram
  with `table% crown% pavilion% depth%` in varying order plus crown/pavilion
  *angles*; "Cut: Excellent" grade (map to table/crown/pavilion targets if
  proportions absent); laser inscription line; "Measurements" line format
  `x.xx x x.xx mm`; carat line. Reuse the existing mm/ct fallback logic.
- GIA reports for non-round cuts (oval, cushion, princess...) should map to
  the existing `cut` presets (`brilliant`, `step`, `princess`, ...) via a
  shape keyword ("ROUND BRILLIANT", "OVAL", "CUSHION", ...).
- CLI: no new required flags; `--lab {auto,igi,gia}` optional override
  (default auto).

**Files.** `report_to_toml.py` only (field profiles + detection). No renderer
changes. Test PDFs: add one small GIA sample PDF under `examples/` if
available/licensable, plus unit tests with synthetic text snippets (the
existing tests parse TOML strings; add parser-level tests feeding raw text).

**Acceptance.** `py report_to_toml.py examples/<gia>.pdf -o /tmp/g.toml`
produces a scene that loads (`rustracer --render --scene /tmp/g.toml ...`)
and the emitted proportions match the PDF within rounding; IGI output is
byte-identical to before for `examples/702531654.pdf`.

## 2. Ring mount / prongs for ring shots

**Goal.** Compose the stone in a jewelry setting (band + head + prongs) so
ring product shots are possible, with the stone seated correctly.

**Current state.** Scenes place a bare gem via `[[gems]]` with `rest_on`
(`culet`/`table`/`pavilion`/`girdle`) — deterministic contact on the y=0
plane, exact support from facet planes (`Diamond::support_below_center`).
Objects support `rotate`/`translate`/`scale` SRT; metals exist
(`SpectralMetal` gold/copper/silver).

**Scope / design.**
- New `[[mount]]` section in the scene TOML, e.g.:
  `band_radius`, `band_thickness` (torus or swept circle), `profile`
  (round/flat/comfort), `head = "4-prong"|"6-prong"|"bezel"`,
  `prong_radius`, metal material (`"gold"`/`"silver"`/`"platinum"`...).
- Implement as a procedural builder in `scene_file.rs` (new `src/mount.rs`):
  band as a torus (or `Cylinder` ring), prongs as small tapered cylinders
  whose tips bend over the girdle. Reuse existing shapes (`Cylinder`,
  `Sphere`, `Cone`) wrapped in `Rotate`/`Translate` — no new hittable needed.
- Seating: place the gem table-up in the head; the mount builder positions
  the gem at a computed height so the girdle sits at prong-tip level
  (extend the `rest_on` support-height idea to the mount, or compute from
  `crown_h`/`girdle` params directly). Prong tips visually overlap the
  girdle edge by ~0.1-0.2 mm.
- Interaction with `[[gems]]`: either the mount references the gem
  (`[[mount]] gem = 0`) and derives placement, or the gem keeps its own
  `center`/`rest_on` and the mount is placed relative to it. Prefer: mount
  owns placement when present.

**Files.** new `src/mount.rs`; `src/scene_file.rs` (parse `[[mount]]`, build
order: mount under gem); `src/main.rs` module decl; `report_to_toml.py`
optional `--ring` flag emitting a default mount. Tests: bounding-box /
ray-cast assertions that the stone does not intersect the band and prong
tips overlap the girdle.

**Acceptance.** A generated scene with `[[mount]]` renders a wearable-looking
ring (band + 4 prongs holding the stone); gem-to-mount contact is clean at
2048 spp; 0 warnings, tests pass; works with `rest_on`-style poses via the
mount's own seating math.

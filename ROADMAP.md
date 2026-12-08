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

## 3. Testing: statistical image-regression baselines (IMPLEMENTED)

Implemented in `tests/render_baseline.rs` + `tests/baselines/bench_64.toml`
+ a non-blocking CI job. Run:

    cargo test --release --test render_baseline -- --ignored

The test passes an explicit renderer config so local settings cannot change the
comparison. For an intended rendering change, set `RUSTRACER_UPDATE_BASELINES=1`
and run the same test. Commit the baseline separately.

```powershell
$env:RUSTRACER_UPDATE_BASELINES = "1"
try { cargo test --release --test render_baseline -- --ignored }
finally { Remove-Item Env:RUSTRACER_UPDATE_BASELINES }
```

```sh
RUSTRACER_UPDATE_BASELINES=1 cargo test --release --test render_baseline -- --ignored
```

Provisional tolerance bands (10% means / 30% p99) should be tightened after
one green run on each CI platform; cross-platform drift has not been
measured yet (the render is bit-deterministic per binary on one platform).

**Original design.** Unit tests can't catch rendering regressions (the dead photon map
and firefly-clamp issues shipped because nothing measured output). Add a
cheap, robust image-level guard to complement `render_qa.py` (which stays a
manual artifact-hunting/grading tool -- it needs scipy and human judgement).

**Scope / design.**
- An `#[ignore]`d cargo test renders a small fixed scene (e.g. `bench.toml`
  64x64, ~32 spp, fixed seeds; a few seconds) and asserts *statistics*, not
  pixels: mean luminance per region (floor / gem bbox / background), p50,
  p99, against baselines committed as JSON.
- Tolerances sized to measured cross-platform drift (run twice on each OS,
  band = 3x observed spread). Pixel-exact/PSNR thresholds are forbidden --
  they false-fail on every legitimate change.
- On failure the test prints old vs new per statistic and the rebaseline
  command; baseline updates must be an explicit, separate commit so a
  reviewer (or agent) decides "intended change" vs "regression" instead of
  reflexively fixing the test.
- CI: run it as its own workflow step (not blocking the unit-test job) so a
  red baseline does not send an automated harness down a rabbit hole.

## 4. Tech debt: split scene_file.rs and material.rs — IMPLEMENTED

**Status.** Done as a pure move (no behavior change), before the GIA
parser landed. 184 tests pass, 0 warnings on both check configs, and the
statistical image-regression baseline is unchanged.

`material.rs` became `src/material/` with a family per file:
`dielectric.rs` (SpectralDielectric), `metal.rs` (SpectralMetal),
`pbr.rs` (PbrMaterial), `lights.rs` (DiffuseLight/BlackbodyLight),
`volumetric.rs` (SSSMaterial/PearlMaterial) and `shared.rs`, the
pub(crate) optics toolkit (Fresnel/Schlick, Smith GGX terms, E/ss LUTs,
nacre) shared by metals and PBR. `mod.rs` re-exports everything so
`crate::material::...` paths are unchanged.

`scene_file.rs` became `src/scene_file/` with `config.rs` (serde types),
`gem_builder.rs` (gem presets/absorption/validation), `build.rs` (scene
assembly) and `mod.rs` (load/load_with + tests). Public API
(`scene_file::load`, `load_with`) is unchanged.

## 5. Infrastructure (deferred): large assets out of git

**Goal.** HDR environments (91 MiB and growing) move off-repo later.

**Scope.** Keep as-is for now; when it happens: S3 (or similar) hosting +
`pull_assets.py` that fetches on demand, keyed by a manifest with checksums;
CI caches the assets. Scene TOMLs keep working via the existing
`scenes/assets/` resolution order.

## 6. k-wavelength spectral bundles — IMPLEMENTED (opt-in), evaluated

**Status.** Implemented as `--spectral-bundles k` (1-8, default 1 = previous
behaviour exactly; also a `spectral_bundles` config/preset key). Design and
measurement in DESIGN.md ("k-wavelength spectral bundles"). Summary:

- Not Wilkie-style shared-geometry satellites: with RGB lights the CMF
  tint is the only per-wavelength colour signal, and averaging k tints per
  path erases fire. The implementation is a geometric split at the first
  dispersive refraction, satellites weighted by Fresnel transmittance
  ratios (unbiased; external reflection intentionally not split).
- Statistical tests pin k=1 vs k=4 mean equality (clear and dispersive gems);
  the image-regression baseline is unchanged at the default k=1.
- Decision-gate measurement (512^2 gem scene, 2 seeds, 2048spp reference):
  unbiased; ~24% faster at equal per-wavelength sample count; equal-time
  fire-fringe noise ~16% lower at preview spp (16-64), a wash at 256.
- Verdict: keep opt-in. Previews are OIDN-denoised and finals run high spp,
  so no preset change; revisit if a future noise profile shifts (e.g. a
  spectral HDRI with narrow light sources would restore the bundle's win).
- Photon tracing stays single-wavelength (independent per photon); the
  camera-path split does not touch the photon pass.

## 7. Experimental stochastic progressive photon mapping for caustics (deferred)

**Goal.** Reduce the fixed-radius smoothing bias in the caustic estimate while
retaining photon mapping's efficiency on gem-generated caustics.

**Prototype status.** On the local `codex/sppm-caustics` branch, an opt-in `--sppm-caustics` implementation now accumulates
source-specific photon flux at stochastic per-pixel visible points and shrinks
their gather radii over fixed camera passes. It retains path tracing and NEE for
the other transport. Fixed-radius mapping remains the default.

**Current limits.** SPPM suppresses path-traced caustic paths for all active
sources from the first pass to avoid overlap with accumulated photon flux. It
currently requires fixed spp, a still image, one wavelength per path, and all
active sources. Photon power clamping and source normalization remain separate
bias/energy questions, so SPPM should not be treated as fixing them.

**Evaluation.** Deterministic planar-mirror tests check SPPM against analytic
floor radiance. At one interior point, relative error fell from 9.2% at 1.05M
photons to 1.9% at 4.19M over 32 passes. A new 16x16 midpoint grid spans the
entire 4x4 receiver footprint and checks integrated outgoing power as well as
pointwise estimates. At 4.19M photons, expected power is 5.12; fixed-radius
estimates 5.103 (0.33% low) and SPPM 5.127 (0.13% high). Pointwise RMSE is
1.62% for fixed-radius and 2.56% for SPPM. This supports accurate integrated
energy in this idealized case, while showing SPPM's pointwise estimate is
noisier at the same budget. It does not establish image-integrator accuracy.

At 8M photons / 256 spp / 1080², three photon seeds produced a consistent
floor-crop change. SPPM's mean was 0.27%, 0.80%, and 0.32% below fixed-radius
for seeds 7, 8, and 9. Across seeds, normalized pixel RMSE in that crop was
7.19% for SPPM versus 7.68% for fixed-radius. Adjacent SPPM base seeds reuse
255 of 256 photon batches at shifted camera passes, so these values cannot
establish lower variance with independent seeds. SPPM's crop standard deviation,
p95, and p99 were consistently about 2.5%, 1.6%, and 2.3% higher. The renders
show more localized color structure with SPPM, though increased local contrast
can still read as noise. Two timing pairs were 40s and 40s for
fixed-radius, 36s and 35s for SPPM (about 11% faster); the third pair's time is
not yet recorded. The CLI reports fixed-map setup separately and includes it
in total render time. Keep fixed-radius as the default pending broader SPPM
validation.

The second-scene comparison used `scenes/LG625469749.toml` (oval brilliant,
environment-only), 800x500, 256 spp, unclamped photons, and the same camera seed
for paired photon seeds. At 8M photons over three seeds, SPPM's linear-PFM mean
was 2.2% lower in a broad floor crop and 7.1% lower in the caustic core. Raising
the budget to 32M for two seeds did not close that gap: the differences were
2.9% and 7.2%. Pixelwise photon-seed RMSE fell with the larger budget for both
methods, but remained slightly higher for SPPM (broad crop 4.02% to 2.06%,
fixed-radius 3.79% to 1.98%; caustic core 5.95% to 2.95%, fixed-radius 5.09%
to 2.71%). These comparisons share the same overlapping SPPM streams.
The mean gaps show a repeatable estimator
difference that is not explained by the 8M sampling noise alone; fixed-radius
is itself biased, so the difference does not identify which method is more
accurate. No reliable timing comparison was recorded for this scene. Keep
SPPM opt-in; use analytic tests for correctness and treat visual comparisons
as estimator comparisons, not ground truth.

At 8M / 256 spp / 512², both methods took 9s and SPPM's mean crop luminance was
0.43% lower with 1.95% higher spread. At 8M / 64 spp / 512², means remained
close across two seeds, but SPPM did not reduce per-pixel seed variation there.
Keep fixed-radius as the default pending wider validation.

# Design notes

Rationale for the rendering and pipeline decisions, so the "why" survives
outside git history. Each section states the decision, the reason (measured
where possible), and the rejected alternative.

## Integrator: path tracing + NEE + MIS + photon-map caustics

- Camera paths are path-traced with next-event estimation at every diffuse
  vertex. Direct-light strategies (area lights, BRDF sampling, sun cone, env
  luminance CDF) are combined with a power heuristic (beta = 2) whose
  denominator sums every strategy that could have sampled the direction, so
  the MIS weights partition unity.
- Caustics come from a photon map, injected only at diffuse surfaces after a
  specular chain (so there is no double counting with NEE). See below.
- **BDPT was implemented, measured, and removed** (PR #1): reflections
  looked exaggerated and non-physical on gem scenes, and A/B renders showed
  no benefit over PT+NEE+photon-map. VCM was rejected for the same reason —
  it is BDPT + merging, and the paths it adds (caustics) are already served
  by the photon map, while the paths that actually limit gem realism
  (pinpoint glints, spectral fire) are spp- and lighting-limited, not
  connection-strategy-limited.

## Spectral rendering

- One hero wavelength per path, sampled in [380, 700] nm. IOR via the Cauchy
  equation n(lambda) = B + C/lambda^2 (diamond: B = 2.395, C = 0.00585),
  so refraction bends per-wavelength: smooth dispersion and real "fire".
- The luminance-weighted CMF tint `spectral_fire_rgb(lambda)` is folded into
  throughput on the first *refracted* bounce only (external Fresnel
  reflection stays white — Fresnel is nearly achromatic and a reflected ray
  is not dispersed). Averaged over lambda the tint is white per-channel, so
  energy is conserved.
- `FIRE_DESAT` (env var, default 0.6 in `src/spectrum.rs`) desaturates
  spectral CMF spikes. History: without it, thin geometry biased renders
  lavender; the grey-environment probe showed the cast was neutral after the
  fix, so it stays mild rather than zero.

## k-wavelength spectral bundles (`--spectral-bundles k`, default 1)

Optional upgrade of the hero-wavelength scheme (ROADMAP item 6). A pure
Wilkie-style "shared geometric path" bundle is *wrong* for this renderer:
lights and the environment are RGB, so the only per-wavelength colour signal
is the CMF tint — averaging k shifted tints per path would drive every path
toward white and erase fire. Instead the renderer performs a **geometric
split at the first dispersive refraction**:

- The hero sub-path continues exactly as with k=1 (branch-sampled at its own
  wavelength, weight 1, tint already folded into attenuation).
- Each satellite (k-1 of them, at fixed shifted offsets tiling [380, 700] nm,
  `spectrum::shifted_lambdas`) re-derives the refracted direction at its own
  Cauchy IOR, carries its own `spectral_fire_rgb` tint, and is weighted
  `T(lambda_i) / T(lambda_h)` — the Fresnel transmittance ratio that
  importance-corrects the branch the hero chose. TIR at a satellite's
  wavelength skips it (its transmitted term is zero). The fan is averaged
  with 1/k.
- External Fresnel reflection is NOT split: paths that reflect keep the full
  k=1 estimator, which is what keeps the estimate unbiased (the reflected
  term R(lambda)·L_rf must not shrink by 1/k).
- Sub-paths carry `spectral_weighted = true`, so they cannot re-split:
  recursion depth is bounded at 1.

Measurement (512^2, gem scene, two seeds, vs a 2048spp k=1 reference):
unbiased (difference from reference fully explained by noise scale); ~24%
faster at equal per-wavelength sample count (shared camera/entry segments);
equal-time fire-fringe noise ~16% lower in the low-spp regime (16-64 spp),
a wash at 256 spp. Kept opt-in: the win is real but modest, previews are
OIDN-denoised anyway, and the photon pass remains single-wavelength.

## Photon-map caustics (`src/photon.rs`)

- Emission disk is sized to **caustic-caster bounds** (`Material::
  casts_caustics()` gates shapes; lists/BVH union, transforms forward), not
  to whole-scene bounds. Measured: a 30-unit floor disk in the bounds left
  the 702531654 map with 32 photons out of 2M; caster bounds give 84k.
- With an env map, each photon's direction is importance-sampled from the
  env luminance CDF with unbiased L/p power (`PhotonMap::build_env`). The
  earlier fixed-direction emitter landed *between* softboxes where the map
  reads ~0.02 vs a ~558 peak.
- Stored photon power is clamped to **32x the mean per-photon power**
  (estimated by a small deterministic E[L/p] pre-pass for env emission).
  Absolute clamps calibrated to the old scene-sized disk were ~1000x the
  mean and produced single-photon spectral firefly dots at high spp.
- Gather: Epanechnikov kd-tree with hemisphere filtering (opposite-normal
  photons rejected). The radius stays fixed because the photon map is built
  once; shrinking it without adding photons increases variance.
- Scene knobs: `[caustics] gather_radius / num_photons`. Measured best for
  the 0.23ct round brilliant at 512^2/256spp vs a 1000spp reference:
  radius 0.03, 8M photons.

## Fireflies and clamping

- The firefly clamp (8x running pixel mean, floor 5.0 linear) suppresses
  PT fireflies but also clips gem glints — a diamond's sparkle *is*
  fireflies. Final-quality presets therefore render with the clamp off and
  rely on spp + denoising instead.
- Known consequence: PT-caustic sparkles on the floor are expected at low
  spp; the photon map handles the smooth caustic pool, and residual white
  speckle at partial blend is a deliberate trade (see below).

## Tone mapping

- AgX is the default (gentle highlight rolloff). `--tonemapper aces` is used
  for gem finals: measured p0.5 44 -> 14 on the reference scene — deeper
  blacks and brighter glints, which reads as "brilliance".
- Exposure is a linear pre-tonemap multiplier (1.0 default; hand-held-style
  shots may use ~1.15 to taste).

## OIDN denoising

- Aux buffers: first-hit material albedo hint (`albedo_hint`) and geometric
  normal, from a jitter-free single-ray pass; background pixels carry the
  sky colour and a zero normal. OIDN runs in HDR mode with aux prefiltering
  at its default (`cleanAux` unset).
- **Rejected experiments** (all measured, see commits around deb79c6/9b20963):
  - Through-specular-chain aux: blurred facet edges — the aux replaced the
    gem's outer facets with the flat surface behind the glass.
  - Constant white albedo + cleanAux=true: no measurable gain (49 dB vs its
    predecessor) and slightly softer culet shadows at full blend.
  - Exit-direction "kaleidoscope" aux from a deterministic 550 nm greedy
    trace: elegant in principle, a wash in practice (~27.3 dB vs reference
    either way) — internal facet boundaries are already high-contrast.
- Blend tradeoff: `--denoise 0.8` preserves facet-edge sharpness and leaves
  honest speckle in smooth gradients; `1.0` maximally smooths but produces
  soft "photoshop" blotches in flat areas at low spp — inherent denoiser
  behaviour, not an aux bug (verified aux on/off).

## Gem geometry and placement

- Round brilliants are **analytic convex polyhedra** (`src/diamond.rs`):
  half-spaces for table/crown/pavilion/girdle-band planes, exact convex
  intersection, no mesh, no cracks. Step cuts (`src/step_cut.rs`) use the
  same approach from a girdle outline polygon.
- Facet normals are the geometric plane normals. The former `polish` option
  tilted only shading normals, which made intersection geometry and refraction
  disagree; it has been removed. A future polish model should use a rough
  dielectric scattering model while preserving the report-derived macro cut.
- `rest_on = "culet" | "table" | "pavilion" | "girdle"` places the stone on
  the surface plane deterministically (no physics): canonical tilt plus an
  exact support height — computed from the facet planes for brilliants
  (`Diamond::support_below_center`), analytically otherwise. `center.y`
  input means "resting surface + air gap". Note: the pavilion pose tilts by
  **+pavilion_angle** — pavilion facet normals point down-outward; 180
  minus the angle would rest on a crown facet (this exact bug shipped once).

## Pipeline

- `report_to_toml.py` (IGI today, GIA planned) ingests a grading report PDF
  and emits a complete scene TOML: gem from the reported proportions, chart
  card / lights / camera framing, `[caustics]`, `rest_on`, orbit animation.
- Presets (`presets/*.toml`) layer over CLI flags; precedence is defaults <
  renderer.toml/--config < --preset < CLI.
- `spin_stills.py` renders one crisp still per `--spin` degree (static gem
  yaw via `load_with`, no motion blur).
- `render_qa.py` is a manual artifact linter (black dots, fireflies, hue
  outliers) and grader — it needs scipy and human judgement, and complements
  (not replaces) the planned statistical regression baselines (ROADMAP.md).

## Testing philosophy

- Unit tests cover parsing, geometry, photon-map population and energy, and
  placement contact (ray-cast assertions). They run in <1s and gate CI.
- Rendering output has no regression guard yet — two real bugs (dead photon
  map, mis-calibrated power clamp) shipped because nothing measured images.
  The design for a false-negative-resistant statistical baseline test is in
  ROADMAP.md (item 3).
- `cargo check` must stay at **0 warnings** with and without
  `--features denoise`; the denoise feature (OIDN) is not built in CI.

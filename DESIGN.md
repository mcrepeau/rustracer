# Design notes

Rationale for the rendering and pipeline decisions, so the "why" survives
outside git history. Each section states the decision, the reason (measured
where possible), and the rejected alternative.

## Integrator: path tracing + NEE + MIS + photon-map caustics

- At a diffuse bounce, next-event estimation and the BSDF sample use the
  power heuristic (beta = 2). The two PDFs in the weight must describe
  strategies for the same light endpoint. A ray that hits a sampled area
  light uses the area and BSDF PDFs. A ray that escapes uses the sun or
  environment and BSDF PDFs. An analytic diffuse-floor regression covers a
  quad that both emits and blocks part of a constant environment.
- Caustics are estimated by a forward photon pass and merged at diffuse
  surfaces. Source-matched path suppression is used to reduce overlap with
  camera paths, but it is heuristic and does not make the combined estimator
  a proven unbiased partition of path space.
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

The current `final` preset uses two bundles. A later round brilliant test
at 512×512 held the weighted 8M photon map fixed and varied three camera
seeds. The mean pass times were 13.8 s for 400 spp with one wavelength,
13.0 s for 256 spp with two bundles, and 13.3 s for 196 spp with four bundles.
Compared with two bundles, four lowered raw gem-interior RGB error by 9%
and denoised error by 5% against the linear mean of two independent
1024-spp renders. Raw variation across camera seeds was 10% lower in the
colored facets, while it was 6% higher on the floor. At 1080×1080, one run
with four bundles took 57.8 s at 196 spp and 49.4 s at 169 spp. The
256-spp, two-bundle comparison took 50.0 s. These times include map
construction and exclude denoising. The `gem-final` preset uses the
169-spp, four-bundle settings and keeps the 90% denoise blend.

## Photon-map caustics (`src/photon.rs`)

- **Emission and normalization.** The photon disk is sized to caustic-caster
  bounds (`Material::casts_caustics()`; wrappers forward bounds), falling back
  to finite photon bounds when no caster is identified. Sun and environment
  launch planes are placed upstream of the finite scene bounds along each
  incoming direction. Moving the disk along that axis preserves its sampling
  footprint and lets photons encounter blockers outside the caster bounds.
  Infinite-plane proxies are excluded from the launch bounds.
  Physical-sun photons travel along the
  sun-disc center direction; their power uses the sun radiance integrated over
  the same finite disc solid angle used by direct lighting. This preserves
  integrated source power while approximating the disc's angular extent as a
  point for caustic geometry. Environment photons sample the environment's
  direction proposal and carry `L(direction) / pdf(direction)` power. All
  configured quad area lights also emit cosine-weighted photons, including
  when an environment or physical-sun source is active. Each quad emits from
  both faces, matching its radiance in camera hits and direct-light samples.
  Photon emission chooses a face with probability 1/2 and divides the total
  flux `2π × radiance × area` by the emitted count. A clear-interface test
  checks that one face's flux reaches the floor from either winding.
  The photon budget in
  `[caustics].num_photons` is shared evenly across active sources by default,
  with each map normalized by its own allocation. Environment sampling's
  proposal supports radiance reconstructed by the bilinear lookup, including energy
  blended across dark texels. Temperature-specified area lights use their
  average RGB emission for photon power; the photon pass does not yet sample
  their full blackbody spectrum per photon.
- **Deposits and gather.** Photons carry the scattered ray state across
  bounces, so the dispersive tint is applied only once along each path.
  A photon is stored at a diffuse surface only after
  at least one specular/transmissive bounce and when the material can receive
  caustics. A balanced kd-tree gathers deposits with an Epanechnikov kernel;
  the kernel is normalized for the renderer's irradiance-to-radiance
  convention, and opposite-hemisphere photon normals are rejected. The map is
  built once and its gather radius stays fixed across camera samples. For
  mixed materials, incident photon power is divided by the probability of
  choosing the diffuse lobe. Camera gathers use the sampled diffuse response,
  which already includes its own lobe probability compensation. The
  planar-mirror fixture checks incoming irradiance and outgoing diffuse
  radiance separately on a PBR floor.
- **Overlap handling is a heuristic.** The camera path tracer can encounter
  some of the same light paths represented by the map. At diffuse vertices,
  the renderer adds each source's map estimate and records support separately
  when that source's local gather returns positive energy. Following specular
  chains can then suppress only matching source contributions from the
  environment, a particular mapped quad, or the physical sun. The
  specular-sun NEE and its complementary path MIS weight are gated together.
  This addresses known double-counting routes, but the
  binary local-support test and finite stochastic map do not define an exact
  path-space partition: a missing deposit can disable a path-tracing fallback,
  and support near the gather boundary can change discontinuously. Treat the
  combined result as a practical biased estimator, not a proof of unbiasedness.
- **Controls.** Scene `[caustics]` exposes `enabled`, `num_photons`,
  `gather_radius`, and `weights`. More photons reduce sampling noise and can
  support a smaller radius, at greater build time and memory cost. A smaller radius preserves
  sharper spatial detail but is noisier/sparser at fixed photon count; a larger
  radius smooths noise while blurring the caustic and increasing bandwidth
  bias. Tune the pair together for the scene's world scale and target detail.
  `photon_clamp` in renderer config/presets (default on) or CLI
  `--no-photon-clamp` controls a separate max-channel storage clamp, capped at
  32 times the estimated mean per-photon peak power before the diffuse lobe
  probability correction. It reduces rare bright
  deposits but biases their energy downward; disabling it preserves those
  deposits with higher variance and possible bright speckles. The camera
  `--firefly` clamp is independent and does not control photon storage.
  `--no-photon-map` disables the map entirely, useful for diagnostic renders;
  it also removes the map's caustic contribution and overlap suppression.
- **Comparison status.** The `reference` preset is a raw, high-sample
  comparison mode: it disables camera firefly clamping, photon-power clamping,
  and denoising. It is still finite-sample path tracing plus a fixed-radius,
  finite-photon map, so it is not ground truth. Compare fixed-seed variants
  and inspect caustic energy, shape, and variance; do not interpret one noisy
  render as a correctness oracle. Tests cover the physical-sun radiance to
  irradiance conversion, environment proposal support at bilinear texel
  boundaries, and a mapped physical-sun path that must not also receive the
  specular-sun NEE contribution. They do not yet provide a broad rendered
  regression baseline (see ROADMAP.md).
- A prior scene-specific tuning comparison for a 0.23 ct round brilliant at
  512²/256 spp favored radius 0.03 and 8M photons against a 1000 spp image.
  Treat that as a starting point for that scene and setup, not a general
  optimum.
- **Spectral state and distant-source visibility checks.** In an unclamped
  probe, a zero-dispersion spectral sphere and a clear sphere with the same
  IOR agree within 1.8% per channel after the photon preserves its spectral
  tint flag. A finite ceiling outside the caster bounds reduces mapped
  irradiance to zero for both an overhead sun and a zenith-only HDRI.
  Paired 384², 64 spp renders with 8M photons and matched seeds reduced
  whole-frame mean mapped luminance from 0.01786 to 0.01047 on the round
  brilliant and from 0.06928 to 0.02642 on the oval. The earlier budget and
  radius studies below used the previous photon transport.
- **Map-only convergence check (2026-12-06).** On
  `scenes/env_area_caustic_validation_702531654.toml`, the irradiance probe
  sampled 5,014 visible floor points on a 0.01-unit grid over
  `[-0.35, 0.35]²` at `y = 0`, with a 0.03 gather radius, unclamped photons,
  and seeds 0 and 1. At 16M total photons (8M per source), mean floor luminance
  was 3.090/3.095 for the environment and 0.7567/0.7557 for area light 0;
  the seed-pair spatial correlations were 0.977 and 0.973. At 32M (16M per
  source), means were 3.092/3.095 and 0.7594/0.7785; correlations rose to
  0.990 and 0.983. Paired per-point luminance RMSE, as a fraction of the mean,
  fell from 10.7% to 7.2% for the environment and from 38.6% to 31.9% for the
  area light. Pooling both seeds, the 16M-to-32M mean changed by +0.03% for
  environment and +1.68% for area light. This supports stable broad means and
  improving spatial repeatability with more photons, while localized area-
  light detail remains substantially noisier. It is a convergence check of
  the raw map estimator, not physical ground-truth validation or proof that
  camera-path overlap handling is unbiased. Probe commands and CSV semantics
  are documented in README.md.
- **Mapped caustic image check.** On the round brilliant `702531654.toml`
  at spin 124°, camera seed 7, 640×640 and 128 spp, the linear
  `--caustic-pfm` output isolates a bright green floor spot at pixel
  (288, 593), measured from the top left. The environment map supplies
  virtually all the mapped RGB in that spot. With radius 0.03 and 8M
  unclamped photons, its local green excess disappears almost entirely
  when changing photon seed 0 to 104729 or 209759. Raising the budget to
  32M at seed 0 reduces the excess by 75%. At the same 8M budget, increasing
  the radius to 0.045 spreads the spot and lowers its peak, while the
  existing photon power clamp reduces the spot's excess by 88% and changes
  the mean caustic luminance just below the gem by about 0.5% for this seed.
  The broad caustic pattern persists across seeds. The isolated spot behaves
  like a rare, high-power deposit spread by the gather kernel.
- **Photon allocation by source.** Author scene-specific weights in
  `[caustics].weights`. The `--caustic-weights` flag replaces those weights for
  a single run, with `equal` selecting the default split. Weighted allocation
  preserves the total and assigns at least one photon to each active source.
  In the same round brilliant scene
  at 512×512 and 64 spp with photon power clamping, a three-seed pilot found
  that the environment dominated the absolute variation in the floor pass.
  On three fresh seeds, allocating about 4M of 8M photons to the environment
  and 1M to each softbox lowered the floor crop's RMS standard deviation
  across seeds by 31%, with a 0.5% change in mean mapped luminance. A split
  based on each source's pilot variation lowered it by 35%; 16M photons with
  an even split lowered it by 28%. The 4M split preserved mean softbox
  caustic luminance in that crop to within 1%, while increasing the softboxes'
  own variation by 18%. In one 1080×1080 pair using the final preset, the
  4M split reduced the isolated green spot's excess by 60% and took 50.0 s
  versus 44.3 s with an even split, including map construction and before
  denoising. Use the weighted split selectively for scenes where the
  environment dominates the visible caustic noise.

## Adaptive sampling

Adaptive renders use a digitally shifted 2D Sobol sequence for subpixel
positions. The first four samples cover the four quadrants, and the sequence
is independent of the sample cap and converged neighbours. Fixed-SPP renders
use the jittered grid. The convergence check uses per-channel variance and
requires `--min-samples` finite samples per pixel, with a minimum of four.
Rare glints can still evade a variance check when none have been sampled.
[Sobol sampler background](https://pbr-book.org/4ed/Sampling_and_Reconstruction/Sobol_Samplers)

In the half-lit pixel fixture, the previous adaptive sampler stopped at 128
spp with a mean of 0. The progressive sampler measured 1.0025 at 401 spp,
compared with the analytic mean of 1.0.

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
- In the 512×512 round brilliant comparison above, 90% OIDN reduced
  gem-interior RGB error from 16.68 to 11.15 levels on the 0–255 display
  scale. A 75% blend slightly improved the facet-edge error but left more
  variation on flat facets. Full blending smoothed the floor caustic edges
  further. The 90% setting balances those effects for the final preset.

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

- Unit tests cover parsing, geometry, photon-map population and energy (including
  a seeded planar-mirror caustic checked against analytic floor irradiance), and
  placement contact (ray-cast assertions). They run in <1s and gate CI.
- Rendering output has no regression guard yet — two real bugs (dead photon
  map, mis-calibrated power clamp) shipped because nothing measured images.
  The design for a false-negative-resistant statistical baseline test is in
  ROADMAP.md (item 3).
- `cargo check` must stay at **0 warnings** with and without
  `--features denoise`; the denoise feature (OIDN) is not built in CI.

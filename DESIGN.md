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
construction and exclude denoising. `gem-final` retains four spectral bundles
and a 169-spp fallback budget.

For denoised pinhole stills, `gem-final` assigns 289 spp to pixels whose
center rays first hit a dispersive surface and pads the mask by two pixels
for antialiasing at the silhouette. The rest of the frame gets 81 spp.
Both regions sample complete stratified pixel grids. The geometry-based
allocation is set before camera sampling. Explicit `--samples`, adaptive
sampling, animation, depth of field, raw output, and frames with no visible
dispersive geometry use the regular camera sampling path.

On the round brilliant studio scene, the new allocation and uniform 95% OIDN
reduced denoised gem-interior RGB variation across two camera seeds from
4.75 to 3.81 display levels at 1080×1080. Full render time including OIDN
rose from 43.6 to 47.0 s in the same optimized development build. In
three paired 512×512 trials, smooth-facet variation fell from 3.07 to
2.20 levels and both facet-edge contrast and colored-flash strength
were slightly closer to the 1024-spp comparisons.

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
  caustics. A balanced kd-tree gathers deposits with an Epanechnikov kernel
  normalized for the renderer's irradiance-to-radiance convention.
  Contiguous leaves of up to 32 photons reduce traversal while preserving
  the radius and normal tests and the hit count used for overlap weighting.
  In three paired 384², 64-spp round-brilliant trials, this cut wall time
  by 15% at 8M photons and 29% at 32M. The map is built once and its gather
  radius stays fixed across camera samples. For
  mixed materials, incident photon power is divided by the probability of
  choosing the diffuse lobe. Camera gathers use the sampled diffuse response,
  which already includes its own lobe probability compensation. The
  planar-mirror fixture checks incoming irradiance and outgoing diffuse
  radiance separately on a PBR floor.
- **Caustic overlap.** At each diffuse vertex, blend the map and the
  camera-traced caustic by source. The old rule added every mapped deposit
  and restored camera paths in empty gathers, raising the expected energy
  where deposits were sparse. The new support weight grows linearly to full
  weight over four deposits. Apply it to each photon's contribution after
  excluding that photon from the support count. For camera-path suppression,
  average the same support rule after omitting one uniformly chosen *emission*,
  including emissions that missed the gather. For a fixed query point and
  independent emissions, the estimators then have complementary expected
  mixture weights. The renderer samples one suppression decision per source and uses
  it for both the specular-sun NEE and the complementary terminal hit.
  Fixed-radius smoothing and approximate matching of represented camera paths
  remain sources of bias.
- **Controls.** Scene `[caustics]` exposes `enabled`, `num_photons`,
  `gather_radius`, and `weights`. More photons reduce sampling noise and can
  support a smaller radius, at greater build time and memory cost. A smaller radius preserves
  sharper spatial detail but is noisier/sparser at fixed photon count; a larger
  radius smooths noise while blurring the caustic and increasing bandwidth
  bias. Tune the pair together for the scene's world scale and target detail.
  For finished gem renders, `gem-final` sets a 16M-photon minimum on enabled
  scene maps with a positive budget. Larger scene budgets and explicit
  `--caustic-photons` values take precedence. The report generator sets
  the radius to 3% of the stone's width in scene units.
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

### Caustic validation after the transport fixes (2026-12-07)

A unit-IOR pane over a Lambertian floor gives the same combined radiance as an
unobstructed quad. It also gives an analytical partition between directions
that cross the pane and directions that reach the quad directly. The fixture
uses floor albedo 0.6, a 0.5-square light of radiance 16 at y=2, and a
0.6×4 pane at y=0.5, all centred at x=z=0. The 96×32 camera is at
`[0, 0.4, -0.08]` looking at the origin with a 66° vertical field of view.
Numerical quadrature of the light's projected solid angle gives both
reference terms. A 4096-spp photon-map-off render agreed within 0.04% in
mean radiance. The unclipped map-on results below pool three independent
photon and camera seeds (7, 104729, 209759).

| Photons | Gather radius | Mean error, old overlap | Mean error, corrected overlap | Peak mapped spill, corrected |
|---:|---:|---:|---:|---:|
| 256k | 0.16 | +0.18% | +0.17% | 14.64% |
| 512k | 0.08 | −0.15% | −0.15% | 7.25% |
| 2.048M | 0.04 | −0.10% | −0.09% | 1.96% |
| 4,096 | 0.04 | +22.33% | −1.38% | 0.00% |

The first three rows use 128 spp. The sparse test uses 2048 spp to reduce
camera variance. Spill is measured relative to the true local total radiance
where the true pane contribution is zero. In the sparse test the corrected
overlap reduced the combined image's normalized pixel RMSE from 51.37% to
15.91%. The dense runs retained almost the same spill at each radius.

Floor probes for the round brilliant (spin 124°, environment weight 4) and
the oval (environment only) used the same three photon seeds, a 0.02 grid
step, and the visible floor probes inside `[-0.35, 0.35]²`. The table reports
the RMS of pointwise standard deviations across seeds, divided by mean mapped
luminance in the crop. The round's scene radius is 0.03 and the oval's is
0.021424. The narrower runs use roughly two-thirds of those radii.

| Photon budget and radius | Round brilliant | Oval |
|---|---:|---:|
| 8M, scene radius | 13.24% | 7.04% |
| 8M, narrower | 19.44% | 10.39% |
| 32M, scene radius | 6.34% | 3.35% |
| 32M, narrower | 9.62% | 5.16% |

Across all four settings, the mean moved by under 0.2% on either stone. The
clamped and unclamped 8M grids at the scene radii were byte-identical for
these seeds. The round's HDRI supplied 92.5% of the measured mean at 8M. Its
key softbox supplied 2.1% but contributed an absolute seed RMS of 0.124,
compared with 0.164 for the HDRI. The HDRI had a positive gather everywhere
in the crop. The key softbox returned positive power for 20.3% of seed-point
pairs at 8M and 41.6% at 32M. Some points are physically outside its caustic
footprint. The coverage increase still identifies a practical target for more
efficient softbox photon emission.

In two paired-seed hard-light shots at 896×896, raising the budget from 8M to
16M at the existing radius reduced finished floor luminance variation by
25% on the step cut and 32% on the close round brilliant. The finished
studio images at 640×640 changed little. Their wall time rose by 13% for the
round and 18% for the oval. At 32M those increases were 31% and 51%,
respectively, which favored 16M for the general gem preset.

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
- Denoised pinhole stills with `gem-final` run one full-frame OIDN pass.
  The renderer blends its linear output at 95% inside the padded gem mask
  and feathers out to 98% over 12 pixels at 1080p. In paired-seed trials,
  this cut floor luminance variation by 42% in the studio render and 38%
  in the area-light caustic scene. The gem and its silhouette matched the
  uniform 95% baseline pixel for pixel. In the area-light scene, the
  95th percentile of the smoothed luminance change on the brightest
  mapped caustics was 0.17 on the 0–255 scale. A positive explicit `--denoise`
  sets the uniform blend and retains the gem sampling allocation.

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
- Settings load in ascending precedence from built-in defaults, base config,
  preset, and explicit CLI flags. Shipped presets pin fixed sampling, spectral
  bundles, denoising, firefly clamping, and photon-map settings. A zero denoise
  strength clears any inherited request before the frame output stage.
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

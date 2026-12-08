mod aabb;
mod bvh;
mod vec3;
mod ray;
mod spectrum;
mod hittable;
mod texture;
mod material;
mod perlin;
mod volume;
mod onb;
mod pdf;
mod sphere;
mod quad;
mod triangle;
mod mesh;
mod cylinder;
mod cone;
mod disk;
mod plane;
mod transform;
mod camera;
mod renderer;
mod scene;
mod scene_file;
mod render_config;
mod output;
mod animation;
mod diamond;
mod step_cut;
mod photon;
#[cfg(feature = "denoise")]
mod denoise;

use rayon::prelude::*;
use vec3::Color;
use camera::{Camera, CameraState};
use vec3::Vec3;
use render_config::GemSampling;
use renderer::{Background, PixelSampling, gem_sampling_mask, render_tiles};
#[cfg(feature = "denoise")]
use renderer::render_aux_pass;
use scene::SceneData;
use photon::{PhotonMaps, PhotonSourceId};
use output::{to_rgb_u32, save_png, save_pfm, apply_optics, ToneMapper};

use winit::{
    dpi::PhysicalSize,
    event::{DeviceEvent, ElementState, Event, KeyboardInput, VirtualKeyCode, WindowEvent},
    event_loop::{ControlFlow, EventLoop},
    window::{CursorGrabMode, WindowBuilder},
};
use softbuffer::{Context, Surface};
use std::num::NonZeroU32;
use std::io::{BufWriter, Write};
#[cfg(feature = "denoise")]
use std::sync::{Arc, Mutex};
#[cfg(feature = "denoise")]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

// Default frame is square (1:1) — the gem is centred, so no pixels are wasted
// on empty sides; 1080x1080 is the standard social/product square.
const WIDTH:  u32 = 1080;
const HEIGHT: u32 = 1080;
const MOUSE_SENS:  f32 = 0.002;
const TITLE_INTERVAL: Duration = Duration::from_millis(200);

fn compute_strata(samples: u32) -> u32 { (samples as f32).sqrt() as u32 }

// ── Bench ─────────────────────────────────────────────────────────────────────

fn bench_scene(scene: &SceneData, scratch: &mut Vec<Color>, samples: u32) -> Duration {
    let aspect = WIDTH as f32 / HEIGHT as f32;
    let mut cam = CameraState::from_params(&scene.cam_init);
    cam.autofocus(&*scene.world);
    let camera = cam.to_camera(aspect);
    let world  = scene.world.as_ref();
    scratch.resize((WIDTH * HEIGHT) as usize, Color::default());

    let strata = compute_strata(samples);
    let t0 = Instant::now();
    for s in 0..samples {
        render_tiles(scratch, None, s, PixelSampling::Fixed(strata), WIDTH, HEIGHT, &camera, world, &scene.background, &scene.lights, 1.0, scene.photon_map.as_deref(), None, 1, 0, None);
    }
    t0.elapsed()
}

fn run_bench() {
    const WARMUP:  u32 = 4;
    const SAMPLES: u32 = 128;

    let threads = rayon::current_num_threads();
    println!("rustracer benchmark — {}×{}  {} threads\n", WIDTH, HEIGHT, threads);

    let mut scratch: Vec<Color> = Vec::new();
    // The benchmark scene is a plain TOML file (bench.toml by default) so the
    // reference stays visible/editable; pass another file to bench that instead.
    let path = std::env::args().nth(2).filter(|p| p.ends_with(".toml"))
        .unwrap_or_else(|| "scenes/bench.toml".to_string());
    println!("Scene: {path}\n");
    let mut scene = match scene_file::load(&path) {
        Ok(s)  => s,
        Err(e) => { eprintln!("Failed to load '{path}': {e}"); std::process::exit(1); }
    };

    print!("Building scene… "); let _ = std::io::Write::flush(&mut std::io::stdout());
    scene.rebuild_caustics();
    println!("done.");

    print!("Warming up…     "); let _ = std::io::Write::flush(&mut std::io::stdout());
    bench_scene(&scene, &mut scratch, WARMUP);
    println!("done.\n");

    let elapsed  = bench_scene(&scene, &mut scratch, SAMPLES);
    let secs     = elapsed.as_secs_f64();
    let ms_per_s = secs * 1000.0 / SAMPLES as f64;
    let mpx_s    = (WIDTH as f64 * HEIGHT as f64 * SAMPLES as f64) / (secs * 1e6);

    println!("Score: {:.2} Mpx/s  ({} samples, {:.1} ms/sample, {:.1}s total)",
        mpx_s, SAMPLES, ms_per_s, secs);
}

// ── Headless render ───────────────────────────────────────────────────────────

/// Runtime firefly-clamp settings (defaults are the compile-time consts below;
/// `--firefly` overrides the clamp multiplier per render; the absolute floor
/// is fixed — with the max-channel clamp 1.0 protects first samples without
/// leaving visible dots in dark areas).
#[derive(Clone, Copy)]
pub(crate) struct FireflyConfig {
    pub(crate) clamp:       f32,   // <= 0 disables clamping entirely
    min_samples: u32,
    pub(crate) abs_floor:   f32,
}

impl Default for FireflyConfig {
    fn default() -> Self {
        Self { clamp: FIREFLY_CLAMP, min_samples: FIREFLY_MIN_SAMPLES, abs_floor: FIREFLY_ABS_FLOOR }
    }
}

pub(crate) struct RenderArgs {
    pub(crate) scene:      String,
    pub(crate) firefly:    FireflyConfig,
    pub(crate) aperture:   Option<f32>,
    pub(crate) focus_dist: Option<f32>,
    pub(crate) vignette:   f32,
    pub(crate) distortion: f32,
    pub(crate) samples:    Option<u32>,
    pub(crate) gem_sampling: Option<GemSampling>,
    pub(crate) width:      u32,
    pub(crate) height:     u32,
    pub(crate) exposure:   f32,
    pub(crate) output:     Option<String>,
    pub(crate) linear_pfm: Option<String>,
    pub(crate) caustic_pfm: Option<String>,
    pub(crate) tonemapper: ToneMapper,
    pub(crate) adaptive:         bool,
    pub(crate) convergence_pct:  f32,
    pub(crate) min_samples:      u32,
    pub(crate) no_photon_map:    bool,
    pub(crate) caustic_source:   Option<PhotonSourceId>,
    pub(crate) caustic_num_photons: Option<u32>,
    pub(crate) caustic_min_photons: u32,
    pub(crate) caustic_weights: Option<Vec<(PhotonSourceId, u32)>>,
    pub(crate) caustic_gather_radius: Option<f32>,
    pub(crate) photon_seed:      u64,
    pub(crate) caustic_probe_grid: Option<CausticProbeGrid>,
    pub(crate) photon_clamp:     bool,
    pub(crate) animate:          bool,
    pub(crate) frames:          Option<u32>,
    pub(crate) spin:            Option<f32>,
    pub(crate) spectral_bundles: u32,
    pub(crate) seed:             u64,
    pub(crate) denoise:    Option<f32>,
}

pub(crate) struct CausticProbeGrid {
    xmin: f32,
    xmax: f32,
    zmin: f32,
    zmax: f32,
    y: f32,
    spacing: f32,
    output: String,
}

impl Default for RenderArgs {
    fn default() -> Self {
        Self {
            scene:           "scenes/scene.toml".to_string(),
            firefly:         FireflyConfig::default(),
            aperture:        None,
            focus_dist:      None,
            vignette:        0.0,
            distortion:      0.0,
            samples:         None,
            gem_sampling:    None,
            width:           WIDTH,
            height:          HEIGHT,
            exposure:        1.0,
            output:          None,
            linear_pfm:      None,
            caustic_pfm:     None,
            tonemapper:      ToneMapper::AgX,
            adaptive:        false,
            convergence_pct: 99.0,
            min_samples:     128,
            no_photon_map:   false,
            caustic_source:  None,
            caustic_num_photons: None,
            caustic_min_photons: 0,
            caustic_weights: None,
            caustic_gather_radius: None,
            photon_seed:     0,
            caustic_probe_grid: None,
            photon_clamp:    true,
            animate:         false,
            frames:          None,
            spin:            None,
            spectral_bundles: 1,
            seed:             0,
            denoise:    None,
        }
    }
}

fn print_controls() {
    println!("Controls:");
    println!("  [R]          Reload scene file");
    println!("  [F]          Toggle free camera    [C]      Reset camera");
    println!("  WASD         Move (free cam)       [Space]  Move up");
    println!("  Mouse        Look (free cam)       [Shift]  Move down");
    println!("  [,] [.]      Decrease / increase FOV");
    println!("  [-] [=]      Decrease / increase exposure");
    println!("  [I]  [O]     Decrease / increase aperture");
    println!("  [Arrows]     Rotate sun");
    println!("  [L]          Print camera position (look_from / look_at for scenes/scene.toml)");
    println!("  [P]          Save PNG");
  println!("  [B]          Cycle spectral bundles (1/2/4/8 wavelengths per dispersive path)");
    println!("  [Enter]      Pause rendering");
    println!("  [T]          Toggle tonemapper (AgX / ACES)");
    println!("  [V]          Toggle adaptive sampling");
    println!("  [M]          Toggle photon map (caustics on/off)");
    #[cfg(feature = "denoise")]
    println!("  [N]          Toggle OIDN denoiser");
    #[cfg(feature = "denoise")]
    println!("  [J] [K]      Decrease / increase denoise blend");
    println!("  [?]          Reprint this list");
    println!("  [Esc]        Release mouse / quit");
    println!();
}

fn print_help() {
    println!("rustracer — path tracer\n");
    println!("USAGE");
    println!("  rustracer                      Interactive viewer (default scene: scenes/scene.toml)");
    println!("  rustracer --scene <path.toml>  Interactive viewer for that scene file ([R] reloads)");
    println!("  rustracer --render [options]   Headless still or animation render");
    println!("  rustracer --render --help      Render examples, presets, and options");
    println!("  rustracer --bench [scene.toml] Performance benchmark (default: scenes/bench.toml)");
    println!("  rustracer --help               Show this message\n");
    println!("QUICK PREVIEW");
    println!("  rustracer --render --scene scenes/scene.toml --preset preview --output preview.png");
}

fn print_render_help() {
    println!("rustracer --render [options]\n");
    println!("EVERYDAY RENDERS");
    println!("  rustracer --render --scene scenes/scene.toml --preset preview --output preview.png");
    println!("  rustracer --render --scene <gem.toml> --preset gem-final --output gem.png");
    println!("  rustracer --render --scene <animated.toml> --preset preview --animate --frames 12 --output frames");
    println!();
    println!("CHOOSE A PRESET");
    println!("  preview    Fast framing, pose, and lighting checks");
    println!("  gem-final  Finished gem stills, with extra sampling and denoising on the gem");
    println!("  final      General-purpose finished renders, including animations");
    println!("  reference  Raw, high-sample comparisons for noise and caustics");
    if !cfg!(feature = "denoise") {
        println!("  This build renders raw. Build with Cargo's --features denoise for OIDN.");
    }
    println!();
    println!("STILL AND ANIMATION OPTIONS");
    println!("  --scene <path.toml>  Scene file to render (default: scenes/scene.toml, or renderer.toml `scene`)");
    println!("  --config <path.toml> Settings file (default: ./renderer.toml when present)");
    println!("  --preset <name>      Load presets/<name>.toml");
    println!("  --output <path>      Still image file (default: auto-named), or animation directory (default: .)");
    println!("  --width  <n>         Output width in pixels (default: {WIDTH})");
    println!("  --height <n>         Output height in pixels (default: {HEIGHT})");
    println!("  --spin <deg>         Set the gem rotation for a still");
    println!("  --animate            Render the scene's [animation] block (stills are the default)");
    println!("  --frames <n>         With --animate, cap the animation to its first N frames");
    println!("  --help, -h           Show render help");
    println!();
    println!("Settings precedence: built-in defaults < renderer.toml (or --config PATH) < --preset NAME < CLI flags.");
    println!();
    println!("CAMERA OPTICS");
    println!("  --aperture <f> / --focus-dist <f>  Set aperture and focus distance");
    println!("  --vignette <f> / --distortion <k>  Set vignette strength and lens distortion");
    println!();
    println!("IMAGE QUALITY OVERRIDES");
    println!("  --samples <n>        Samples per pixel (default: scene maximum; with --adaptive, the hard SPP cap)");
    println!("  --exposure <f>       Exposure multiplier     (default: 1.0)");
    println!("  --tonemapper <name>  agx or aces             (default: agx)");
    println!("  --adaptive           Adaptive sampling: run until convergence target is reached");
    println!("  --convergence <pct> / --min-samples <n>  Set adaptive target and minimum valid SPP (at least 4)");
    println!("  --denoise [strength] Uniform OIDN blend (bare flag: 1.0; 0 skips OIDN)");
    println!("                       Positive strengths require the denoise feature");
    println!("  --spectral-bundles <k>  Wavelengths per dispersive path (1-8, default: 1)");
    println!("  --firefly <f>           Firefly clamp (default: 8.0; 0 = off)");
    println!();
    println!("CAUSTIC OVERRIDES");
    println!("  Set num_photons, gather_radius and source weights in the scene's [caustics] table.");
    println!("  --no-photon-map       Disable the caustic photon map");
    println!("  --no-photon-clamp     Disable photon power clamping");
    println!("  --caustic-photons <n> Override the total photon budget");
    println!("  --caustic-radius <r>  Override the gather radius");
    println!("  --caustic-weights <source=w,...|equal>  Override scene weights (e.g. env=4,area:0=2)");
    println!();
    println!("DIAGNOSTICS");
    println!("  --linear-pfm <path>        Also save raw linear RGB radiance");
    println!("  --caustic-pfm <path>       Also save the mapped caustic contribution as linear RGB");
    println!("  --caustic-source <source>  Use only env, sun, or area:N photons; scene lighting stays intact");
    println!("  --caustic-probe-grid <xmin> <xmax> <zmin> <zmax> <y> <step> <csv>");
    println!("                             Write source irradiance on a horizontal receiver grid; probe-only mode");
    println!("  --seed <n>                 Set the camera sampling seed (default: 0)");
    println!("  --photon-seed <n>          Seed photon emission independently of camera sampling");
}

pub(crate) fn set_denoise(r: &mut RenderArgs, strength: f32) -> Result<(), String> {
    if !strength.is_finite() {
        return Err("denoise strength must be finite".into());
    }
    r.denoise = (strength > 0.0).then_some(strength.min(1.0));
    Ok(())
}

fn parse_render_args() -> Result<RenderArgs, String> {
    let mut r  = RenderArgs::default();
    let argv: Vec<String> = std::env::args().skip(2).collect(); // skip binary + "--render"
    // Precedence: built-in defaults < base config (renderer.toml / --config PATH)
    // < --preset NAME (= presets/NAME.toml) < explicit flags below, so any explicit
    // flag later in the command line overrides config and preset, regardless of order.
    if let Some(path) = render_config::base_config_path(&argv) {
        let cfg = render_config::load(&path).map_err(|e| format!("config '{path}': {e}"))?;
        cfg.apply_to(&mut r)?;
        println!("Config: {path}");
    }
    if let Some(pos) = argv.iter().position(|a| a == "--preset") {
        let name = argv.get(pos + 1).ok_or("--preset requires a name. See --render --help.")?;
        let (cfg, path) = render_config::load_preset(name)?;
        cfg.apply_to(&mut r)?;
        println!("Config: {path}  (preset {name})");
    }
    let mut it = argv.into_iter().peekable();
    while let Some(flag) = it.next() {
        macro_rules! val {
            () => { it.next().ok_or_else(|| format!("'{flag}' requires a value"))? }
        }
        match flag.as_str() {
            "--config"    => { val!(); } // applied by the pre-scan above
            "--preset"    => { val!(); } // applied by the pre-scan above (presets/NAME.toml)
            "--scene"      => r.scene    = val!(),
            "--samples"    => {
                r.samples = Some(val!().parse::<u32>().map_err(|e| format!("--samples: {e}"))?);
                r.gem_sampling = None;
            }
            "--width"      => r.width    = val!().parse::<u32>().map_err(|e| format!("--width: {e}"))?,
            "--height"     => r.height   = val!().parse::<u32>().map_err(|e| format!("--height: {e}"))?,
            "--exposure"   => r.exposure = val!().parse::<f32>().map_err(|e| format!("--exposure: {e}"))?,
            "--output"     => r.output   = Some(val!()),
            "--linear-pfm" => r.linear_pfm = Some(val!()),
            "--caustic-pfm" => r.caustic_pfm = Some(val!()),
            "--tonemapper" => r.tonemapper = match val!().to_lowercase().as_str() {
                "agx"  => ToneMapper::AgX,
                "aces" => ToneMapper::Aces,
                s      => return Err(format!("Unknown tonemapper '{s}': use agx or aces")),
            },
            "--adaptive"      => r.adaptive      = true,
            "--convergence"   => r.convergence_pct = val!().parse::<f32>()
                .map_err(|e| format!("--convergence: {e}"))?.clamp(0.0, 100.0),
            "--min-samples"   => r.min_samples = val!().parse::<u32>()
                .map_err(|e| format!("--min-samples: {e}"))?,
            "--no-photon-map" => r.no_photon_map = true,
            "--no-photon-clamp" => r.photon_clamp = false,
            "--caustic-photons" => r.caustic_num_photons = Some(val!().parse::<u32>()
                .map_err(|e| format!("--caustic-photons: {e}"))?),
            "--caustic-weights" => {
                let value = val!();
                r.caustic_weights = Some(if value == "equal" {
                    Vec::new()
                } else {
                    value.split(',').map(|entry| {
                        let (source, weight) = entry.split_once('=')
                            .ok_or_else(|| format!("--caustic-weights: expected source=weight or equal, got '{entry}'"))?;
                        let source = source.trim().parse::<PhotonSourceId>()
                            .map_err(|e| format!("--caustic-weights: {e}"))?;
                        let weight = weight.trim().parse::<u32>().ok().filter(|&w| w > 0)
                            .ok_or_else(|| format!("--caustic-weights: weight for '{source}' must be a positive integer"))?;
                        Ok((source, weight))
                    }).collect::<Result<_, String>>()?
                });
            }
            "--caustic-radius" => {
                let radius = val!().parse::<f32>().map_err(|e| format!("--caustic-radius: {e}"))?;
                if !radius.is_finite() || radius <= 0.0 {
                    return Err("--caustic-radius must be finite and greater than zero".to_string());
                }
                r.caustic_gather_radius = Some(radius);
            }
            "--photon-seed" => r.photon_seed = val!().parse::<u64>()
                .map_err(|e| format!("--photon-seed: {e}"))?,
            "--caustic-probe-grid" => {
                let xmin = val!().parse::<f32>().map_err(|e| format!("--caustic-probe-grid xmin: {e}"))?;
                let xmax = val!().parse::<f32>().map_err(|e| format!("--caustic-probe-grid xmax: {e}"))?;
                let zmin = val!().parse::<f32>().map_err(|e| format!("--caustic-probe-grid zmin: {e}"))?;
                let zmax = val!().parse::<f32>().map_err(|e| format!("--caustic-probe-grid zmax: {e}"))?;
                let y = val!().parse::<f32>().map_err(|e| format!("--caustic-probe-grid y: {e}"))?;
                let spacing = val!().parse::<f32>().map_err(|e| format!("--caustic-probe-grid step: {e}"))?;
                let output = val!();
                if ![xmin, xmax, zmin, zmax, y, spacing].iter().all(|v| v.is_finite())
                    || xmax < xmin || zmax < zmin || spacing <= 0.0
                {
                    return Err("--caustic-probe-grid needs finite ordered bounds and a positive step".to_string());
                }
                let nx = ((xmax - xmin) / spacing).floor() + 1.0;
                let nz = ((zmax - zmin) / spacing).floor() + 1.0;
                if !nx.is_finite() || !nz.is_finite() || nx < 1.0 || nz < 1.0
                    || nx > 200_000.0 || nz > 200_000.0
                    || nx * nz > 200_000.0
                {
                    return Err("--caustic-probe-grid is limited to 200,000 points".to_string());
                }
                r.caustic_probe_grid = Some(CausticProbeGrid { xmin, xmax, zmin, zmax, y, spacing, output });
            }
            "--caustic-source" => r.caustic_source = Some(val!().parse::<PhotonSourceId>()
                .map_err(|e| format!("--caustic-source: {e}"))?),
            "--animate"       => r.animate = true,
            "--spectral-bundles" => r.spectral_bundles = val!().parse::<u32>()
                .map_err(|e| format!("--spectral-bundles: {e}"))?.clamp(1, 8),
            "--seed"          => r.seed = val!().parse::<u64>()
                .map_err(|e| format!("--seed: {e}"))?,
            "--firefly"       => r.firefly.clamp = val!().parse::<f32>().map_err(|e| format!("--firefly: {e}"))?,
            "--aperture"      => r.aperture   = Some(val!().parse::<f32>().map_err(|e| format!("--aperture: {e}"))?),
            "--focus-dist"    => r.focus_dist = Some(val!().parse::<f32>().map_err(|e| format!("--focus-dist: {e}"))?),
            "--vignette"      => r.vignette   = val!().parse::<f32>().map_err(|e| format!("--vignette: {e}"))?.clamp(0.0, 1.0),
            "--distortion"    => r.distortion = val!().parse::<f32>().map_err(|e| format!("--distortion: {e}"))?.clamp(0.0, 1.0),
            "--frames"    => r.frames = Some(val!().parse::<u32>().map_err(|e| format!("--frames: {e}"))?),
            "--spin"      => r.spin = Some(val!().parse::<f32>().map_err(|e| format!("--spin: {e}"))?),
            "--denoise"    => {
                let strength = if let Some(value) = it.peek().and_then(|s| s.parse::<f32>().ok()) {
                    let _ = it.next();
                    value
                } else {
                    1.0
                };
                set_denoise(&mut r, strength)?;
                #[cfg(not(feature = "denoise"))]
                if r.denoise.is_some() {
                    return Err("positive --denoise strengths require the 'denoise' feature (rebuild with: cargo run --features denoise)".into());
                }
                if let Some(budget) = &mut r.gem_sampling {
                    budget.surroundings_denoise = None;
                }
            }
            other => return Err(format!("Unknown flag '{other}'. Run with --render --help for usage.")),
        }
    }
    Ok(r)
}

fn write_caustic_probe_grid(
    scene: &SceneData,
    photon_maps: &PhotonMaps,
    grid: &CausticProbeGrid,
) -> Result<(usize, usize), String> {
    let nx = ((grid.xmax - grid.xmin) / grid.spacing).floor() as usize + 1;
    let nz = ((grid.zmax - grid.zmin) / grid.spacing).floor() as usize + 1;
    let file = std::fs::File::create(&grid.output)
        .map_err(|e| format!("cannot create '{}': {e}", grid.output))?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "x,y,z,source,irradiance_r,irradiance_g,irradiance_b")
        .map_err(|e| format!("cannot write '{}': {e}", grid.output))?;

    let mut valid_points = 0usize;
    let mut rows = 0usize;
    for iz in 0..nz {
        let z = grid.zmin + iz as f32 * grid.spacing;
        for ix in 0..nx {
            let x = grid.xmin + ix as f32 * grid.spacing;
            let origin = vec3::Point3::new(x, grid.y + 1e-3, z);
            let ray = ray::Ray::new_at_time(origin, Vec3::new(0.0, -1.0, 0.0), 0.0);
            let Some(hit) = scene.world.hit(&ray, 1e-5, f32::INFINITY) else { continue; };

            // Keep samples whose first hit near the probe height is a receiver.
            if (hit.p.y - grid.y).abs() > 1e-4 || !hit.mat.can_receive_caustics() { continue; }
            valid_points += 1;

            for (source, irradiance_over_pi) in
                photon_maps.irradiance_by_source(hit.p, hit.normal, 1.0)
            {
                let irradiance = irradiance_over_pi * std::f32::consts::PI;
                writeln!(writer, "{x:.7},{:.7},{z:.7},{source},{:.9e},{:.9e},{:.9e}",
                         hit.p.y, irradiance.x, irradiance.y, irradiance.z)
                    .map_err(|e| format!("cannot write '{}': {e}", grid.output))?;
                rows += 1;
            }
        }
    }
    writer.flush().map_err(|e| format!("cannot flush '{}': {e}", grid.output))?;
    Ok((valid_points, rows))
}

fn build_render_photon_maps(args: &RenderArgs, scene: &mut SceneData) -> Result<Duration, String> {
    let scene_photons = scene.caustic_num_photons;
    if let Some(n) = args.caustic_num_photons {
        scene.caustic_num_photons = n;
    } else if scene.enable_caustics && scene_photons > 0 {
        scene.caustic_num_photons = scene_photons.max(args.caustic_min_photons);
    }
    if let Some(r) = args.caustic_gather_radius { scene.caustic_gather_radius = r; }
    let sources = if args.no_photon_map { Vec::new() } else { scene.active_caustic_sources() };
    if let Some(source) = args.caustic_source {
        if sources.is_empty() {
            return Err("--caustic-source requires an enabled photon map".into());
        }
        if !sources.contains(&source) {
            return Err(format!("Requested caustic source {source:?} is not active in this scene\nActive sources: {sources:?}"));
        }
    }
    if args.caustic_probe_grid.is_some() && sources.is_empty() {
        return Err("--caustic-probe-grid requires an enabled photon map".into());
    }
    if !sources.is_empty() && (!scene.caustic_gather_radius.is_finite() || scene.caustic_gather_radius <= 0.0) {
        return Err("[caustics] gather_radius must be finite and greater than zero".into());
    }
    let photon_map_build_time = if !args.no_photon_map {
        let build_start = Instant::now();
        let budgets = scene.rebuild_caustics_with_power_clamp_and_seed(
            args.photon_clamp, args.photon_seed, args.caustic_weights.as_deref(),
        ).map_err(|e| format!("Failed to allocate caustic photons: {e}"))?;
        let elapsed = build_start.elapsed();
        if !budgets.is_empty() && (scene.caustic_num_photons != scene_photons
            || args.caustic_weights.is_some() || !scene.caustic_weights.is_empty())
        {
            let labels: Vec<_> = budgets.iter().map(|(source, count)| format!("{source}={count}")).collect();
            println!("Photon allocation: {}", labels.join(", "));
        }
        elapsed
    } else {
        Duration::ZERO
    };
    if let Some(source) = args.caustic_source {
        let maps = scene.photon_map.as_mut().and_then(std::sync::Arc::get_mut)
            .ok_or("--caustic-source requires an enabled photon map")?;
        if !maps.select_only(source) {
            return Err(format!("Requested caustic source {source:?} is not active in this scene\nActive sources: {:?}",
                maps.sources().collect::<Vec<_>>()));
        }
        println!("Photon source: {source:?} only (all scene lighting retained)");
    }
    Ok(photon_map_build_time)
}

fn validate_still_outputs(args: &RenderArgs, image_path: Option<&str>) -> Result<(), String> {
    let mut destinations = Vec::new();
    if let Some(path) = image_path {
        destinations.push((path, output::validate_image_output(path)?));
    }
    for (path, label) in [
        (args.linear_pfm.as_deref(), "linear radiance"),
        (args.caustic_pfm.as_deref(), "mapped caustics"),
    ] {
        let Some(path) = path else { continue; };
        let resolved = output::validate_output_file(path)
            .map_err(|e| format!("Failed to save {label} '{path}': {e}"))?;
        for (previous, target) in &destinations {
            if target == &resolved || (cfg!(windows) && target.as_os_str().eq_ignore_ascii_case(resolved.as_os_str())) {
                return Err(format!("Output paths must be separate: '{previous}' and '{path}' refer to the same file"));
            }
        }
        destinations.push((path, resolved));
    }
    Ok(())
}

fn animation_frame_path(directory: &str, slug: &str, frame: u32) -> String {
    format!("{directory}/{slug}_{frame:04}.png")
}

fn run_render(args: RenderArgs) -> Result<(), String> {
    if args.no_photon_map && args.caustic_weights.is_some() {
        return Err("--caustic-weights requires photon mapping".into());
    }
    if args.caustic_pfm.is_some() && (args.animate || args.caustic_probe_grid.is_some()) {
        return Err("--caustic-pfm requires a still image render".into());
    }
    if args.linear_pfm.is_some() && (args.animate || args.caustic_probe_grid.is_some()) {
        return Err("--linear-pfm currently supports still renders only".into());
    }
    if args.frames.is_some() && !args.animate {
        return Err("--frames requires --animate".into());
    }
    if args.frames == Some(0) {
        return Err("--frames must be greater than zero".into());
    }
    if args.animate && args.caustic_probe_grid.is_some() {
        return Err("--caustic-probe-grid cannot be combined with --animate".into());
    }
    if args.spin.is_some_and(|spin| !spin.is_finite()) {
        return Err("--spin must be finite".into());
    }
    let mut scene = scene_file::load_with(&args.scene, args.spin).map_err(|e| {
        format!("Failed to load '{}': {e}\nScenes are .toml files - e.g. --scene scenes/scene.toml", args.scene)
    })?;
    if let Some(grid) = &args.caustic_probe_grid {
        output::validate_output_file(&grid.output)
            .map_err(|e| format!("Caustic probe failed: cannot create '{}': {e}", grid.output))?;
        build_render_photon_maps(&args, &mut scene)?;
        let photon_maps = scene.photon_map.as_deref()
            .ok_or("--caustic-probe-grid requires an enabled photon map")?;
        let (points, rows) = write_caustic_probe_grid(&scene, photon_maps, grid)
            .map_err(|e| format!("Caustic probe failed: {e}"))?;
        println!("Wrote {rows} source irradiance samples at {points} receiver points to {}", grid.output);
        return Ok(());
    }
    let n_px = args.width.checked_mul(args.height)
        .and_then(|count| usize::try_from(count).ok())
        .filter(|&count| count > 0 && count <= isize::MAX as usize / std::mem::size_of::<Color>())
        .ok_or_else(|| format!("Invalid resolution {}×{}: use positive dimensions within the renderer's pixel limit", args.width, args.height))?;
    for (name, value) in [
        ("exposure", Some(args.exposure)),
        ("convergence", Some(args.convergence_pct)),
        ("firefly", Some(args.firefly.clamp)),
        ("aperture", args.aperture),
        ("focus-dist", args.focus_dist),
        ("vignette", Some(args.vignette)),
        ("distortion", Some(args.distortion)),
    ] {
        if value.is_some_and(|v| !v.is_finite()) {
            return Err(format!("--{name} must be finite"));
        }
    }
    if args.aperture.is_some_and(|v| v < 0.0) {
        return Err("--aperture must be nonnegative".into());
    }
    if args.focus_dist.is_some_and(|v| v <= 0.0) {
        return Err("--focus-dist must be greater than zero".into());
    }
    if let Some(a) = args.aperture   { scene.cam_init.aperture = a; }
    if let Some(f) = args.focus_dist { scene.cam_init.focus_dist = f; }

    let uniform_samples = args.samples.unwrap_or(scene.max_samples);
    if uniform_samples == 0 {
        return Err("Sample count must be greater than zero (--samples or scene max_samples)".into());
    }
    let strata      = compute_strata(uniform_samples);
    let aspect      = args.width as f32 / args.height as f32;
    let slug        = scene.name.to_lowercase().replace(' ', "_");

    // Scene animations are opt-in so still renders use the authored camera.
    let scene_animation = scene.animation.take();
    if args.animate && scene_animation.is_none() {
        return Err("--animate requires a scene with an [animation] block".into());
    }
    let animation = if args.animate { scene_animation } else { None };
    if animation.as_ref().is_some_and(|a| !(a.fps * a.duration).is_finite()) {
        return Err("Animation FPS and duration must yield a finite frame count".into());
    }
    let scene_frames = animation.as_ref().map_or(1u32, |a| a.total_frames().max(1));
    let total_frames = args.frames.map_or(scene_frames, |n| n.min(scene_frames).max(1));
    let is_anim = args.animate && animation.is_some();
    let animation_output = is_anim.then(|| args.output.as_deref().unwrap_or("."));
    #[cfg(feature = "denoise")]
    let gem_sampling = args.gem_sampling.filter(|_| {
        !args.adaptive && !is_anim && scene.cam_init.aperture == 0.0 && args.denoise.is_some()
    });
    #[cfg(not(feature = "denoise"))]
    let gem_sampling: Option<GemSampling> = None;
    let default_output = (args.output.is_none() && !is_anim && !args.adaptive && gem_sampling.is_none())
        .then(|| output::still_image_path(scene.name, uniform_samples));
    let still_output = args.output.as_deref().or(default_output.as_deref());
    if let Some(directory) = animation_output {
        if directory.is_empty() {
            return Err("--output requires a nonempty animation directory".into());
        }
        std::fs::create_dir_all(directory)
            .map_err(|e| format!("Failed to create animation output directory '{directory}': {e}"))?;
        for frame in 0..total_frames {
            output::validate_image_output(&animation_frame_path(directory, &slug, frame))?;
        }
    } else {
        validate_still_outputs(&args, still_output)?;
    }
    let photon_map_build_time = build_render_photon_maps(&args, &mut scene)?;

    // ── One-time header ───────────────────────────────────────────────────────
    let tm_name = if args.tonemapper == ToneMapper::AgX { "AgX" } else { "ACES" };
    println!("Scene:      {}", scene.name);
    println!("Resolution: {}×{}", args.width, args.height);
    if let Some(out_dir) = animation_output {
        let a = animation.as_ref().unwrap();
        println!("Animation:  {} frames  ·  {:.0} fps  ·  {:.1}s",
                 total_frames, a.fps, a.duration);
        println!("Output dir: {out_dir}");
    }
    if args.adaptive {
        println!("Samples:    adaptive  (target: {:.1}% convergence)", args.convergence_pct);
    } else if gem_sampling.is_none() {
        println!("Samples:    {uniform_samples}  (strata {strata}×{strata})");
    }
    println!("Tonemapper: {tm_name}  exposure {:.2}", args.exposure);
    if args.aperture.is_some() || args.focus_dist.is_some() {
        println!("Camera:     aperture {:.4}  focus {:.4} (CLI override)",
                 args.aperture.unwrap_or(scene.cam_init.aperture),
                 args.focus_dist.unwrap_or(scene.cam_init.focus_dist));
    }
    if args.vignette > 0.0 || args.distortion > 0.0 {
        println!("Optics:     vignette {:.3}  barrel {:.3}", args.vignette, args.distortion);
    }
    if args.no_photon_map { println!("Photon map: off"); }
    else if !args.photon_clamp { println!("Photon power clamp: off"); }
    if !args.no_photon_map {
        println!("Photon map build: {:.2}s", photon_map_build_time.as_secs_f64());
    }
    if args.spectral_bundles > 1 {
        println!("Bundles:    {} wavelengths per dispersive path", args.spectral_bundles);
    }
    #[cfg(feature = "denoise")]
    if let Some(blend) = args.denoise {
        if blend < 1.0 { println!("Denoiser:   OIDN ({:.0}% blend)", blend * 100.0); }
        else           { println!("Denoiser:   OIDN"); }
    }
    #[cfg(not(feature = "denoise"))]
    if args.denoise.is_some() {
        eprintln!("Note: rendering raw because this build lacks the 'denoise' feature.");
    }
    println!();

    // ── Per-frame loop ────────────────────────────────────────────────────────
    let mut accumulator = vec![Color::default(); n_px];
    let mut scratch     = vec![Color::default(); n_px];
    let mut caustic_buffers = args.caustic_pfm.as_ref().map(|_| {
        (vec![Color::default(); n_px], vec![Color::default(); n_px])
    });

    let adaptive        = args.adaptive;
    let convergence_pct = args.convergence_pct;
    // The first four progressive samples cover the four pixel quadrants.
    let min_samples     = args.min_samples.max(4);

    for frame_idx in 0..total_frames {
        // ── Camera for this frame ─────────────────────────────────────────────
        let camera: Camera = if let Some(anim) = &animation {
            let t  = frame_idx as f32 / anim.fps;
            let mut kf = anim.evaluate(t);
            if let Some(a) = args.aperture   { kf.aperture = a; }
            if let Some(f) = args.focus_dist { kf.focus_dist = f; }
            Camera::new(kf.look_from, kf.look_at, Vec3::new(0.0, 1.0, 0.0),
                        kf.vfov, aspect, kf.aperture, kf.focus_dist,
                        scene.cam_init.aperture_blades)
        } else {
            let mut cam = CameraState::from_params(&scene.cam_init);
            cam.autofocus(scene.world.as_ref());
            if let Some(a) = args.aperture   { cam.aperture = a; }
            if let Some(f) = args.focus_dist { cam.focus_dist = f; }
            cam.to_camera(aspect)
        };

        if is_anim {
            println!("[Frame {:>4} / {}]", frame_idx + 1, total_frames);
        }

        let t0 = Instant::now();
        let gem_budget = gem_sampling.and_then(|budget| {
            let mask = gem_sampling_mask(args.width, args.height, &camera, scene.world.as_ref());
            mask.iter().any(|&gem| gem).then_some((budget, mask))
        });
        let (samples_max, sampling) = if let Some((budget, mask)) = &gem_budget {
            println!("Samples:    {} gem / {} surroundings", budget.gem, budget.surroundings);
            #[cfg(feature = "denoise")]
            if let Some(blend) = budget.surroundings_denoise {
                println!("Surroundings OIDN: {:.0}% blend", blend * 100.0);
            }
            (budget.gem, PixelSampling::Gem {
                gem_strata: budget.gem.isqrt(),
                surroundings_strata: budget.surroundings.isqrt(),
                gem_mask: mask,
            })
        } else if adaptive {
            (uniform_samples, PixelSampling::Progressive)
        } else {
            if gem_sampling.is_some() {
                println!("Samples:    {uniform_samples}  (strata {strata}×{strata})");
            }
            (uniform_samples, PixelSampling::Fixed(strata))
        };

        // ── Reset per-frame state ─────────────────────────────────────────────
        accumulator.iter_mut().for_each(|c| *c = Color::default());
        scratch.iter_mut().for_each(|c| *c = Color::default());
        let mut pixel_samples = vec![0u32; n_px];
        let mut var_m2        = vec![Color::default(); n_px];
        let mut done          = vec![false; n_px];
        let mut n_converged   = 0usize;
        // ── Render loop ───────────────────────────────────────────────────────
        // Animation: each frame motion-blurs over its own slice of the timeline
        // [frame/fps, (frame+1)/fps), not over the whole [0, 1) range.
        let frame_time = animation.as_ref().map(|a| {
            let t0 = frame_idx as f32 / a.fps;
            (t0, t0 + 1.0 / a.fps)
        });
        let mut s = 0u32;
        loop {
            // Hard SPP cap in both modes. In adaptive mode this is --samples (or
            // the scene default) even when the convergence target is not reached,
            // so a few never-converging pixels cannot hang the render forever.
            if s >= samples_max { break; }

            if let Some((budget, mask)) = &gem_budget {
                if s == budget.surroundings {
                    for (done, &gem) in done.iter_mut().zip(mask) {
                        *done = !gem;
                    }
                }
            }
            render_tiles(&mut scratch,
                         if adaptive || gem_budget.is_some() { Some(done.as_slice()) } else { None },
                         s, sampling, args.width, args.height, &camera,
                         scene.world.as_ref(), &scene.background,
                         &scene.lights, 1.0,
                         scene.photon_map.as_deref(),
                         frame_time, args.spectral_bundles, args.seed,
                         caustic_buffers.as_mut().map(|(_, scratch)| scratch.as_mut_slice()));

            accumulate_sample(&mut accumulator, &scratch,
                              &mut pixel_samples, &mut var_m2, &done, &args.firefly,
                              caustic_buffers.as_mut().map(|(acc, scratch)| (acc.as_mut_slice(), scratch.as_slice())));
            s += 1;

            if adaptive && s >= min_samples {
                n_converged = mark_converged(&mut done, &pixel_samples, &var_m2, &accumulator, min_samples);
            }

            let target_reached = s >= min_samples && n_converged as f32 >= n_px as f32 * convergence_pct / 100.0;
            let print_now = if adaptive {
                s.is_multiple_of(5) || target_reached
            } else {
                s % 5 == 4 || s == samples_max - 1
            };
            if print_now {
                let elapsed = t0.elapsed().as_secs_f64();
                if adaptive {
                    let pct = n_converged as f32 * 100.0 / n_px.max(1) as f32;
                    print!("\r  {s:>5} spp  {pct:>5.1}% converged  {elapsed:5.0}s  ");
                } else {
                    let done   = s;
                    let eta    = if done < samples_max { elapsed / done as f64 * (samples_max - done) as f64 } else { 0.0 };
                    const BAR: usize = 32;
                    let filled = (done as usize * BAR / samples_max as usize).min(BAR);
                    let bar    = format!("{}{}", "█".repeat(filled), "░".repeat(BAR - filled));
                    print!("\r  {done:>5}/{samples_max}  [{bar}]  {elapsed:5.0}s elapsed  ETA {eta:4.0}s  ");
                }
                let _ = std::io::Write::flush(&mut std::io::stdout());
            }
            if adaptive && target_reached { break; }
        }
        if adaptive && (n_converged as f32) < (n_px as f32) * convergence_pct / 100.0 {
            let pct = n_converged as f32 * 100.0 / n_px.max(1) as f32;
            println!("\n  Warning: {:.1}% convergence target not reached — stopped at the {samples_max}-spp cap ({pct:.1}% converged).",
                     convergence_pct);
        }
        let actual_spp        = s;

        let elapsed = t0.elapsed();
        println!("\n\n  Render passes completed in {:.2}s  ({:.1} ms/spp)",
                 elapsed.as_secs_f64(), elapsed.as_millis() as f64 / actual_spp.max(1) as f64);
        if !is_anim {
            println!("  Total incl. initial photon-map build: {:.2}s\n",
                     (elapsed + photon_map_build_time).as_secs_f64());
        } else {
            println!();
        }

        // ── Frame output ───────────────────────────────────────────────────
        // Preserve pre-optics, pre-tonemapping radiance for quantitative image
        // comparisons. Adaptive pixels are divided by their own sample counts.
        let raw: Vec<Color> = accumulator.iter().zip(&pixel_samples)
            .map(|(&color, &count)| color / count.max(1) as f32)
            .collect();
        let frame_path = if let Some(directory) = animation_output {
            animation_frame_path(directory, &slug, frame_idx)
        } else if let Some(path) = still_output {
            path.to_owned()
        } else {
            // Adaptive and gem sampling determine the filename's SPP at runtime.
            let path = output::still_image_path(scene.name, actual_spp);
            validate_still_outputs(&args, Some(&path))?;
            path
        };
        if let Some(path) = &args.linear_pfm {
            save_pfm(path, &raw, args.width, args.height)
                .map_err(|e| format!("Failed to save linear radiance '{path}': {e}"))?;
            println!("Saved linear radiance {path}");
        }
        if let (Some(path), Some((mut caustics, _))) = (&args.caustic_pfm, caustic_buffers.take()) {
            for (caustic, &count) in caustics.iter_mut().zip(&pixel_samples) {
                *caustic /= count.max(1) as f32;
            }
            save_pfm(path, &caustics, args.width, args.height)
                .map_err(|e| format!("Failed to save mapped caustics '{path}': {e}"))?;
            println!("Saved mapped caustics {path}");
        }

        #[cfg(feature = "denoise")]
        let frame = if let Some(blend) = args.denoise {
            let color: Vec<f32> = raw.iter().flat_map(|c| [c.x, c.y, c.z]).collect();
            print!("  Denoising with OIDN…  ");
            let _ = std::io::Write::flush(&mut std::io::stdout());
            let (alb, nrm) = render_aux_pass(args.width, args.height, &camera,
                                             scene.world.as_ref(), &scene.background);
            let mut denoised = denoise::denoise_rgb(args.width, args.height, color, alb, nrm)
                .map_err(|e| format!("OIDN denoising failed: {e}"))?;
            let regional = gem_budget.as_ref().and_then(|(budget, mask)| {
                budget.surroundings_denoise.map(|strength| (strength, mask))
            });
            if let Some((surroundings, mask)) = regional {
                denoise::blend_gem_surroundings(
                    &mut denoised, &raw, mask, args.width as usize, blend, surroundings,
                );
            } else if blend < 1.0 {
                for (den, &raw) in denoised.iter_mut().zip(&raw) {
                    *den = *den * blend + raw * (1.0 - blend);
                }
            }
            denoised
        } else {
            raw
        };
        #[cfg(not(feature = "denoise"))]
        let frame = raw;

        // Both paths use per-pixel-normalized radiance, so save with samples=1.
        let frame = apply_optics(&frame, args.width, args.height, args.vignette, args.distortion);
        save_png(&frame, 1, None, scene.name, args.width, args.height, args.exposure,
                 args.tonemapper, Some(actual_spp), Some(&frame_path))?;
    }

    if let Some(out_dir) = animation_output {
        println!("\nAll frames saved to {out_dir}/");
        println!("Assemble with ffmpeg:");
        let fps = animation.as_ref().map_or(24.0, |a| a.fps);
        println!("  ffmpeg -r {fps:.0} -i \"{out_dir}/{slug}_%04d.png\" -c:v libx264 -pix_fmt yuv420p output.mp4");
    }
    Ok(())
}

// ── Shared helpers ────────────────────────────────────────────────────────────

// (luminance() now unused here: the firefly clamp keys on max channel — see accumulate_sample)

/// Accumulates one rendered sample into the accumulator with firefly clamping.
/// Per-pixel sample counts are always tracked. `done` marks pixels that either
/// converged adaptively or have finished their fixed sample budget.
fn accumulate_sample(
    accumulator:   &mut [Color],
    scratch:       &[Color],
    pixel_samples: &mut [u32],
    var_m2:        &mut [Color],
    done:          &[bool],
    ff:            &FireflyConfig,
    caustics:      Option<(&mut [Color], &[Color])>,
) {
    use rayon::iter::Either;
    let caustic_samples = match caustics {
        Some((acc, samples)) => {
            debug_assert_eq!(acc.len(), scratch.len());
            debug_assert_eq!(samples.len(), scratch.len());
            Either::Left(acc.par_iter_mut().zip(samples.par_iter()).map(Some))
        }
        None => Either::Right((0..scratch.len()).into_par_iter().map(|_| None)),
    };
    accumulator.par_iter_mut()
        .zip(scratch.par_iter())
        .zip(pixel_samples.par_iter_mut())
        .zip(var_m2.par_iter_mut())
        .zip(done.par_iter())
        .zip(caustic_samples)
        .for_each(|(((((a, &sc), n), m2), &done), caustic)| {
            if done { return; }
            // Drop non-finite samples entirely (no accumulate, no count): an inf/NaN
            // sample would otherwise poison the running mean and, via the firefly
            // clamp (inf * 0 = NaN), the accumulator forever. Because `n` counts only
            // finite samples, the clamp divisor stays exact even when drops occur.
            if !sc.x.is_finite() || !sc.y.is_finite() || !sc.z.is_finite() { return; }
            let old_n    = *n;
            let old_mean = if old_n > 0 { *a / old_n as f32 } else { Color::default() };
            // Firefly clamp keys on the MAX CHANNEL, not luminance: a saturated
            // dispersion spike (deep blue/violet from the CMF fire tint) has
            // near-zero luminance (0.0722*B for pure blue) and would escape a
            // luminance-based clamp entirely while still reading as a bright
            // colored dot after tonemapping.
            // The threshold is max(FIREFLY_CLAMP * old_peak, FIREFLY_ABS_FLOOR):
            // without the absolute floor, a pixel whose running mean is still ~0
            // (e.g. a dark pixel whose first samples are all zero) would clamp
            // its first legitimate bright sample to ~0 and render black despite
            // a healthy true mean.
            let old_peak = old_mean.x.max(old_mean.y).max(old_mean.z);
            let scale = if ff.clamp > 0.0 && old_n >= ff.min_samples {
                let peak   = sc.x.max(sc.y).max(sc.z);
                let thresh = (ff.clamp * old_peak).max(ff.abs_floor);
                if peak > thresh { thresh / peak } else { 1.0 }
            } else { 1.0 };
            let sc = sc * scale;
            if let Some((acc, contribution)) = caustic {
                *acc += *contribution * scale;
            }
            *a  += sc;
            *n  += 1;
            // Per-channel Welford update: variance is tracked for R, G, B
            // independently so chromatic noise is visible to mark_converged.
            let new_mean = *a / *n as f32;
            *m2 += (sc - old_mean) * (sc - new_mean);
        });
}

/// Updates per-pixel convergence flags and returns the count of converged pixels.
fn mark_converged(
    adap_conv:     &mut [bool],
    pixel_samples: &[u32],
    var_m2:    &[Color],
    accumulator:   &[Color],
    min_samples:   u32,
) -> usize {
    adap_conv.par_iter_mut()
        .zip(pixel_samples.par_iter())
        .zip(var_m2.par_iter())
        .zip(accumulator.par_iter())
        .for_each(|(((conv, &n), &m2), &acc)| {
            if *conv { return; }
            // Dropped non-finite samples cannot satisfy the convergence minimum.
            if n < min_samples { return; }
            // Per-channel relative standard error: a pixel is converged only when
            // EVERY non-dark channel is below the threshold. Channels with
            // mean < 1e-4 are exempt, so a pixel whose luminance is dark but that
            // has one bright channel (e.g. a saturated caustic) is still tracked.
            let mean = acc / n as f32;
            let mut all_ok = true;
            for c in 0..3 {
                let m = mean[c];
                if m < 1e-4 { continue; }
                let variance = m2[c] / (n - 1) as f32;
                let std_err  = (variance / n as f32).sqrt();
                if std_err / m >= ADAPTIVE_THRESHOLD { all_ok = false; break; }
            }
            if all_ok { *conv = true; }
        });
    adap_conv.iter().filter(|&&c| c).count()
}

fn write_tonemap(buf: &mut [u32], accumulator: &[Color], sc: f32, exposure: f32, tm: ToneMapper) {
    buf.par_iter_mut()
        .zip(accumulator.par_iter())
        .for_each(|(dst, &acc)| *dst = to_rgb_u32(acc * sc, exposure, tm));
}

/// Adaptive-sampling display: each pixel uses its own sample count.
fn write_tonemap_adaptive(buf: &mut [u32], accumulator: &[Color], pixel_samples: &[u32], exposure: f32, tm: ToneMapper) {
    buf.par_iter_mut()
        .zip(accumulator.par_iter())
        .zip(pixel_samples.par_iter())
        .for_each(|((dst, &acc), &n)| {
            *dst = to_rgb_u32(acc, exposure / n.max(1) as f32, tm);
        });
}

/// Maximum relative standard error (σ/μ) to consider a pixel converged.
const ADAPTIVE_THRESHOLD:   f32 = 0.05;
/// Per-sample firefly clamp: a new sample whose luminance exceeds this multiple
/// of the running pixel mean is scaled down to this ratio × mean.
///
/// **Bias:** this intentionally introduces a downward bias on high-variance
/// pixels.  Once a pixel has accumulated many samples its running mean tracks
/// its true brightness, so the clamp rarely fires on consistently bright
/// pixels (e.g. direct emitter hits).  The bias is most visible *early* in
/// the accumulation: a legitimately bright sample (caustic specular path,
/// first hit on an area light) can be clamped against a low running mean
/// before enough samples have been gathered to raise it.  This is an
/// acceptable tradeoff for interactive rendering — use OIDN denoising
/// (`--denoise`) for bias-free firefly suppression in final renders.
///
/// Photon-map caustics are unaffected: the photon irradiance estimate is
/// constant across samples, so it contributes equally to every sample and
/// never appears as a spike relative to the running mean.
// Defaults for FireflyConfig; the clamp multiplier is overridable per render
// with --firefly. The absolute floor is fixed at 1.0 (max-channel units): high
// enough to protect a dark pixel's first legitimate bright sample, low enough
// not to leave visible clamped dots in shadows.
const FIREFLY_CLAMP:        f32 = 8.0;
const FIREFLY_MIN_SAMPLES:  u32 = 4;
/// Absolute floor (linear max-channel) for the firefly-clamp threshold — see
/// accumulate_sample. Samples below this are never clamped.
const FIREFLY_ABS_FLOOR:    f32 = 1.0;

#[cfg(feature = "denoise")]
fn spawn_denoiser(
    win_w: u32,
    win_h: u32,
    accumulator:     &[Color],
    samples:         u32,
    pixel_samples:   Option<&[u32]>,
    aux_albedo:      &[f32],
    aux_normal:      &[f32],
    denoised:        &Arc<Mutex<Vec<Color>>>,
    denoise_running: &Arc<AtomicBool>,
    denoise_epoch:   &Arc<AtomicU64>,
) {
    let input = accumulator.iter().enumerate()
        .flat_map(|(i, c)| {
            let n = pixel_samples.map_or(samples, |ps| ps[i]).max(1) as f32;
            [c.x / n, c.y / n, c.z / n]
        })
        .collect::<Vec<f32>>();
    let alb     = aux_albedo.to_vec();
    let nrm     = aux_normal.to_vec();
    let dst     = Arc::clone(denoised);
    let running = Arc::clone(denoise_running);
    let epoch   = denoise_epoch.load(Ordering::Relaxed);
    let ep_ref  = Arc::clone(denoise_epoch);
    running.store(true, Ordering::Relaxed);
    std::thread::spawn(move || {
        if let Ok(result) = denoise::denoise_rgb(win_w, win_h, input, alb, nrm) {
            if ep_ref.load(Ordering::Relaxed) == epoch {
                *dst.lock().unwrap() = result;
            }
        }
        running.store(false, Ordering::Release);
    });
}

// ── Main loop ─────────────────────────────────────────────────────────────────

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args.next();
    match mode.as_deref() {
        Some("--help" | "-h") => { print_help(); return; }
        Some("--render") if args.any(|arg| matches!(arg.as_str(), "--help" | "-h")) => {
            print_render_help();
            return;
        }
        _ => {}
    }

    rayon::ThreadPoolBuilder::new()
        .stack_size(2 * 1024 * 1024)
        .build_global()
        .unwrap();
    match mode.as_deref() {
        Some("--bench")  => { run_bench(); return; }
        Some("--render") => {
            if let Err(e) = parse_render_args().and_then(run_render) {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
            return;
        }
        _ => {}
    }

    // Top-level `--scene <path.toml>` (interactive mode only): the hot-reloadable
    // file scene (slot 4, [R] to reload) loads this file instead of scene.toml.
    let mut file_scene = String::from("scenes/scene.toml");
    {
        let args: Vec<String> = std::env::args().skip(1).collect();
        // base config (renderer.toml / --config PATH) supplies defaults; CLI flags below override
        if let Some(path) = render_config::base_config_path(&args) {
            match render_config::load(&path) {
                Ok(cfg) => {
                    println!("Config: {path}");
                    if let Some(s) = cfg.scene      { file_scene = s; }
                }
                Err(e) => { eprintln!("Error: config '{path}': {e}"); std::process::exit(1); }
            }
        }
        if let Some(pos) = args.iter().position(|a| a == "--scene") {
            if let Some(p) = args.get(pos + 1) {
                if !p.ends_with(".toml") || p == "--render" {
                    // not a file path — leave default
                } else {
                    file_scene = p.clone();
                }
            }
        }
    }

    println!("Loading scene: {file_scene}");
    let mut scene: SceneData = match scene_file::load(&file_scene) {
        Ok(s)  => s,
        Err(e) => { eprintln!("Failed to load '{file_scene}': {e}"); std::process::exit(1); }
    };
    scene.rebuild_caustics();

    print_controls();

    let file_scene_evt = file_scene.clone();
    let event_loop = EventLoop::new();
    let window = WindowBuilder::new()
        .with_title("Ray Tracer")
        .with_inner_size(PhysicalSize::new(WIDTH, HEIGHT))
        .build(&event_loop)
        .unwrap();

    let _context = unsafe { Context::new(&window) }.unwrap();
    let mut surface = unsafe { Surface::new(&_context, &window) }.unwrap();
    surface.resize(NonZeroU32::new(WIDTH).unwrap(), NonZeroU32::new(HEIGHT).unwrap()).unwrap();

    let mut win_w       = WIDTH;
    let mut win_h       = HEIGHT;
    let mut cam_state   = CameraState::from_params(&scene.cam_init);
    cam_state.autofocus(scene.world.as_ref());
    let mut camera        = cam_state.to_camera(win_w as f32 / win_h as f32);
    let mut free_cam      = false;
    #[cfg(feature = "denoise")]
    let mut oidn_on       = false;
    #[cfg(feature = "denoise")]
    let mut denoise_blend = 0.8f32;  // 1.0 = full OIDN, 0.0 = raw
    #[cfg(feature = "denoise")]
    let denoised: Arc<Mutex<Vec<Color>>> = Arc::new(Mutex::new(Vec::new()));
    #[cfg(feature = "denoise")]
    let mut aux_albedo: Vec<f32> = Vec::new();
    #[cfg(feature = "denoise")]
    let mut aux_normal: Vec<f32> = Vec::new();
    #[cfg(feature = "denoise")]
    let denoise_running: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
    #[cfg(feature = "denoise")]
    let denoise_epoch:   Arc<AtomicU64>  = Arc::new(AtomicU64::new(0));
    let mut accumulator   = vec![Color::default(); (win_w * win_h) as usize];
    let mut scratch       = vec![Color::default(); (win_w * win_h) as usize];
    let mut samples       = 0u32;
    let mut strata = compute_strata(scene.max_samples);
    // Adaptive sampling state
    let mut tonemapper          = ToneMapper::AgX;
    let     firefly             = FireflyConfig::default();
    let     vignette            = 0.0f32;
    let     distortion          = 0.0f32;
    let mut adaptive_on         = false;
    let     min_adaptive_samples: u32 = 128;
    let mut photon_map_on  = true;
    let mut spectral_bundles: u32 = 1;  // [B] cycles 1 -> 2 -> 4 -> 8
    let mut pixel_samples: Vec<u32>   = vec![0; (WIDTH * HEIGHT) as usize];
    let mut var_m2:   Vec<Color>    = vec![Color::default(); (WIDTH * HEIGHT) as usize];
    let mut adap_conv:    Vec<bool>   = vec![false; (WIDTH * HEIGHT) as usize];
    let mut n_converged   = 0usize;
    let mut pressed           = std::collections::HashSet::<VirtualKeyCode>::new();
    let mut exposure          = 1.0f32;
    let mut cam_dirty         = false;
    let mut pending_autofocus = false;
    let mut last_title_update = Instant::now();

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Poll;

        macro_rules! reset_accum {
            () => {
                accumulator.fill(Color::default());
                pixel_samples.fill(0);
                var_m2.fill(Color::default());
                adap_conv.fill(false);
                n_converged = 0;
                samples = 0;
                #[cfg(feature = "denoise")]
                {
                    denoised.lock().unwrap().clear();
                    denoise_epoch.fetch_add(1, Ordering::Relaxed);
                    aux_albedo.clear();
                    aux_normal.clear();
                }
            }
        }
        match event {
            Event::WindowEvent { event, .. } => match event {
                WindowEvent::CloseRequested => *control_flow = ControlFlow::Exit,

                WindowEvent::Resized(size) => {
                    let new_w = size.width.max(1);
                    let new_h = size.height.max(1);
                    if new_w != win_w || new_h != win_h {
                        win_w = new_w;
                        win_h = new_h;
                        surface.resize(NonZeroU32::new(win_w).unwrap(), NonZeroU32::new(win_h).unwrap()).unwrap();
                        let n = (win_w * win_h) as usize;
                        accumulator.clear();  accumulator.resize(n, Color::default());
                        scratch.clear();      scratch.resize(n, Color::default());
                        pixel_samples.clear(); pixel_samples.resize(n, 0);
                        var_m2.clear();    var_m2.resize(n, Color::default());
                        adap_conv.clear();     adap_conv.resize(n, false);
                        n_converged = 0;
                        samples = 0;
                        cam_dirty = true;
                    }
                }

                WindowEvent::KeyboardInput {
                    input: KeyboardInput { state, virtual_keycode: Some(key), .. }, ..
                } => {
                    match state {
                        ElementState::Pressed => {
                            pressed.insert(key);
                            match key {
                                VirtualKeyCode::Escape => {
                                    if free_cam {
                                        free_cam = false;
                                        window.set_cursor_grab(CursorGrabMode::None).ok();
                                        window.set_cursor_visible(true);
                                    } else {
                                        *control_flow = ControlFlow::Exit;
                                    }
                                }
                                VirtualKeyCode::F => {
                                    free_cam = !free_cam;
                                    if free_cam {
                                        window.set_cursor_grab(CursorGrabMode::Locked)
                                            .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined))
                                            .ok();
                                        window.set_cursor_visible(false);
                                        println!("Free camera ON — Esc to release mouse");
                                    } else {
                                        window.set_cursor_grab(CursorGrabMode::None).ok();
                                        window.set_cursor_visible(true);
                                    }
                                }
                                VirtualKeyCode::P => {
                                    #[cfg(feature = "denoise")]
                                    let result = {
                                        let denoised_guard = denoised.lock().unwrap();
                                        if oidn_on && denoised_guard.len() == (win_w * win_h) as usize {
                                            let sc = 1.0 / samples.max(1) as f32;
                                            let blended: Vec<Color> = accumulator.iter().zip(denoised_guard.iter())
                                                .map(|(acc, den)| *den * denoise_blend + *acc * sc * (1.0 - denoise_blend))
                                                .collect();
                                            let blended = apply_optics(&blended, win_w, win_h, vignette, distortion);
                                            save_png(&blended, 1, None, scene.name, win_w, win_h, exposure, tonemapper, Some(samples), None)
                                        } else {
                                            let ps = Some(pixel_samples.as_slice());
                                            let acc2 = apply_optics(&accumulator, win_w, win_h, vignette, distortion);
                                            save_png(&acc2, samples, ps, scene.name, win_w, win_h, exposure, tonemapper, None, None)
                                        }
                                    };
                                    #[cfg(not(feature = "denoise"))]
                                    let result = {
                                        let ps = Some(pixel_samples.as_slice());
                                        save_png(&accumulator, samples, ps, scene.name, win_w, win_h, exposure, tonemapper, None, None)
                                    };
                                    if let Err(e) = result {
                                        eprintln!("Error: {e}");
                                    }
                                }
                                VirtualKeyCode::L => {
                                    let from = cam_state.pos;
                                    let at   = cam_state.look_at();
                                    println!("# paste into [camera] in scenes/scene.toml");
                                    println!("look_from = [{:.4}, {:.4}, {:.4}]", from.x, from.y, from.z);
                                    println!("look_at   = [{:.4}, {:.4}, {:.4}]", at.x,   at.y,   at.z);
                                    println!("vfov      = {:.1}", cam_state.vfov);
                                    println!("aperture  = {:.3}", cam_state.aperture);
                                }
                                VirtualKeyCode::I => {
                                    cam_state.aperture = (cam_state.aperture - 0.025).max(0.0);
                                    cam_dirty = true;
                                }
                                VirtualKeyCode::O => {
                                    cam_state.aperture += 0.025;
                                    cam_dirty = true;
                                }
                                VirtualKeyCode::Comma => {
                                    cam_state.vfov = (cam_state.vfov - 5.0).max(5.0);
                                    cam_dirty = true;
                                }
                                VirtualKeyCode::Period => {
                                    cam_state.vfov = (cam_state.vfov + 5.0).min(120.0);
                                    cam_dirty = true;
                                }
                                VirtualKeyCode::Minus => {
                                    exposure = (exposure * 0.8).max(0.125);
                                    window.request_redraw();
                                }
                                VirtualKeyCode::Equals => {
                                    exposure = (exposure / 0.8).min(8.0);
                                    window.request_redraw();
                                }
                                VirtualKeyCode::Left | VirtualKeyCode::Right => {
                                    if let Background::Physical { sun_dir, .. } = &mut scene.background {
                                        let step = if key == VirtualKeyCode::Right { 0.1f32 } else { -0.1f32 };
                                        let (s, c) = step.sin_cos();
                                        *sun_dir = vec3::Vec3::new(
                                            sun_dir.x * c - sun_dir.z * s,
                                            sun_dir.y,
                                            sun_dir.x * s + sun_dir.z * c,
                                        ).unit();
                                        reset_accum!();
                                        scene.rebuild_caustics();
                                    }
                                }
                                VirtualKeyCode::Up | VirtualKeyCode::Down => {
                                    if let Background::Physical { sun_dir, .. } = &mut scene.background {
                                        let step = if key == VirtualKeyCode::Up { 0.1f32 } else { -0.1f32 };
                                        let el = sun_dir.y.asin();
                                        let new_el = (el + step).clamp(-10f32.to_radians(), 85f32.to_radians());
                                        let horiz = vec3::Vec3::new(sun_dir.x, 0.0, sun_dir.z).length().max(1e-6);
                                        let scale = new_el.cos() / horiz;
                                        *sun_dir = vec3::Vec3::new(sun_dir.x * scale, new_el.sin(), sun_dir.z * scale);
                                        reset_accum!();
                                        scene.rebuild_caustics();
                                    }
                                }
                                VirtualKeyCode::C => {
                                    cam_state = CameraState::from_params(&scene.cam_init);
                                    cam_dirty = true;
                                    pending_autofocus = true;
                                }
                                #[cfg(feature = "denoise")]
                                VirtualKeyCode::N => {
                                    oidn_on = !oidn_on;
                                    if oidn_on {
                                        if samples > 0 && !denoise_running.load(Ordering::Acquire) {
                                            let ps = Some(pixel_samples.as_slice());
                                            spawn_denoiser(win_w, win_h, &accumulator, samples, ps,
                                                &aux_albedo, &aux_normal,
                                                &denoised, &denoise_running, &denoise_epoch);
                                        }
                                    } else {
                                        // Free denoised output and aux buffers when OIDN is turned off.
                                        *denoised.lock().unwrap() = Vec::new();
                                        aux_albedo = Vec::new();
                                        aux_normal = Vec::new();
                                    }
                                    window.request_redraw();
                                }
                                #[cfg(feature = "denoise")]
                                VirtualKeyCode::J => {
                                    denoise_blend = (denoise_blend - 0.1).max(0.0);
                                    window.request_redraw();
                                }
                                #[cfg(feature = "denoise")]
                                VirtualKeyCode::K => {
                                    denoise_blend = (denoise_blend + 0.1).min(1.0);
                                    window.request_redraw();
                                }
                                VirtualKeyCode::T => {
                                    tonemapper = if tonemapper == ToneMapper::AgX { ToneMapper::Aces } else { ToneMapper::AgX };
                                    window.request_redraw();
                                }
                                VirtualKeyCode::Slash => { print_controls(); }
                                VirtualKeyCode::V => {
                                    adaptive_on = !adaptive_on;
                                    n_converged = 0;
                                    reset_accum!();
                                    window.request_redraw();
                                }
                                VirtualKeyCode::M => {
                                    photon_map_on = !photon_map_on;
                                    reset_accum!();
                                    window.request_redraw();
                                }
                                VirtualKeyCode::B => {
                                    spectral_bundles = match spectral_bundles {
                                        1 => 2, 2 => 4, 4 => 8, _ => 1,
                                    };
                                    println!("Spectral bundles: {spectral_bundles} wavelength(s) per dispersive path");
                                    reset_accum!();
                                    window.request_redraw();
                                }
                                VirtualKeyCode::R => {
                                    match scene_file::load(&file_scene_evt) {
                                        Ok(s) => {
                                            println!("Reloaded: {}", s.name);
                                            scene = s;
                                            scene.rebuild_caustics();
                                            cam_state = CameraState::from_params(&scene.cam_init);
                                            strata = compute_strata(scene.max_samples);
                                            reset_accum!();
                                            cam_dirty = true;
                                            pending_autofocus = true;
                                        }
                                        Err(e) => println!("Reload failed — {e}"),
                                    }
                                }
                                _ => {}
                            }
                        }
                        ElementState::Released => { pressed.remove(&key); }
                    }
                }
                _ => {}
            }

            Event::DeviceEvent { event: DeviceEvent::MouseMotion { delta: (dx, dy) }, .. }
                if free_cam =>
            {
                cam_state.yaw   += dx as f32 * MOUSE_SENS;
                cam_state.pitch  = (cam_state.pitch - dy as f32 * MOUSE_SENS)
                    .clamp(-89f32.to_radians(), 89f32.to_radians());
                cam_dirty = true;
                pending_autofocus = true;
            }

            Event::MainEventsCleared => {
                if free_cam {
                    let spd   = cam_state.move_speed;
                    let fwd_h = cam_state.forward_horiz();
                    let rgt   = cam_state.right_horiz();
                    let mut moved = false;
                    if pressed.contains(&VirtualKeyCode::W)      { cam_state.pos += fwd_h * spd; moved = true; }
                    if pressed.contains(&VirtualKeyCode::S)      { cam_state.pos -= fwd_h * spd; moved = true; }
                    if pressed.contains(&VirtualKeyCode::A)      { cam_state.pos -= rgt   * spd; moved = true; }
                    if pressed.contains(&VirtualKeyCode::D)      { cam_state.pos += rgt   * spd; moved = true; }
                    if pressed.contains(&VirtualKeyCode::Space)  { cam_state.pos.y += spd;       moved = true; }
                    if pressed.contains(&VirtualKeyCode::LShift) { cam_state.pos.y -= spd;       moved = true; }
                    if moved {
                        cam_dirty = true;
                        pending_autofocus = true;
                    }
                }

                if cam_dirty {
                    if pending_autofocus {
                        cam_state.autofocus(scene.world.as_ref());
                        pending_autofocus = false;
                    }
                    camera = cam_state.to_camera(win_w as f32 / win_h as f32);
                    reset_accum!();
                    cam_dirty = false;
                }

                if last_title_update.elapsed() >= TITLE_INTERVAL {
                    let scene    = &scene;
                    let cam_state_str = if free_cam { "FREE CAM" } else { "" };
                    #[cfg(feature = "denoise")]
                    let oidn_str = if oidn_on {
                        let state = if denoise_running.load(Ordering::Relaxed) { "running…" } else { "on" };
                        format!("  OIDN {state} {:.0}%", denoise_blend * 100.0)
                    } else { String::new() };
                    #[cfg(not(feature = "denoise"))]
                    let oidn_str = "";
                    let sun_str = if let Background::Physical { sun_dir, .. } = &scene.background {
                        format!("  sun {:.0}°", sun_dir.y.asin().to_degrees())
                    } else { String::new() };
                    let adaptive_str = if adaptive_on {
                        let pct = n_converged * 100 / adap_conv.len().max(1);
                        format!("  adaptive {pct}% conv")
                    } else { String::new() };
                    let pm_str = if !photon_map_on && scene.photon_map.is_some() {
                        "  [photon map OFF]"
                    } else { "" };
                    let sb_str = if spectral_bundles > 1 {
                        format!("  bundles {spectral_bundles}")
                    } else { String::new() };
                    let tm_str = if tonemapper == ToneMapper::AgX { "AgX" } else { "ACES" };
                    let cam_str = if cam_state_str.is_empty() {
                        format!("apt {:.2}  fov {:.0}°", cam_state.aperture, cam_state.vfov)
                    } else {
                        cam_state_str.to_string()
                    };
                    window.set_title(&format!(
                        "rustracer — {} — {samples} spp  |  {cam_str}  exp {:.2}  {tm_str}{}{}{}{}{}",
                        scene.name, exposure, sun_str, oidn_str, adaptive_str, pm_str, sb_str,
                    ));
                    last_title_update = Instant::now();
                }

                let all_conv = adaptive_on && n_converged == adap_conv.len();
                if samples < scene.max_samples && !all_conv {
                    let bg_scale = 1.0;
                    let conv_mask = if adaptive_on { Some(adap_conv.as_slice()) } else { None };
                    let pm = if photon_map_on { scene.photon_map.as_deref() } else { None };
                    let sampling = if adaptive_on { PixelSampling::Progressive } else { PixelSampling::Fixed(strata) };
                    render_tiles(&mut scratch, conv_mask, samples, sampling, win_w, win_h, &camera,
                                 scene.world.as_ref(), &scene.background, &scene.lights, bg_scale,
                                 pm, None, spectral_bundles, 0, None);

                    accumulate_sample(&mut accumulator, &scratch,
                                      &mut pixel_samples, &mut var_m2, &adap_conv, &firefly, None);
                    samples += 1;

                    if adaptive_on && samples >= min_adaptive_samples {
                        n_converged = mark_converged(
                            &mut adap_conv, &pixel_samples, &var_m2, &accumulator, min_adaptive_samples,
                        );
                    }

                    // Build the aux buffers once per render sequence (first sample),
                    // so they are ready before the first OIDN invocation at sample 32.
                    #[cfg(feature = "denoise")]
                    if oidn_on && samples == 1 {
                        let (alb, nrm) = render_aux_pass(win_w, win_h, &camera,
                                                         scene.world.as_ref(), &scene.background);
                        aux_albedo = alb;
                        aux_normal = nrm;
                    }

                    #[cfg(feature = "denoise")]
                    if oidn_on && samples % 32 == 0 && !denoise_running.load(Ordering::Acquire) {
                        let ps = Some(pixel_samples.as_slice());
                        spawn_denoiser(win_w, win_h, &accumulator, samples, ps,
                            &aux_albedo, &aux_normal,
                            &denoised, &denoise_running, &denoise_epoch);
                    }

                    window.request_redraw();
                } else {
                    *control_flow = ControlFlow::Wait;
                }
            }

            Event::RedrawRequested(_) => {
                let mut buffer = surface.buffer_mut().unwrap();
                let sc = 1.0 / samples.max(1) as f32;
                let buf: &mut [u32] = &mut buffer;
                #[cfg(feature = "denoise")]
                {
                    let denoised_guard = denoised.lock().unwrap();
                    let use_denoised = oidn_on && denoised_guard.len() == (win_w * win_h) as usize;
                    if use_denoised {
                        if adaptive_on {
                            buf.par_iter_mut()
                                .zip(accumulator.par_iter())
                                .zip(denoised_guard.par_iter())
                                .zip(pixel_samples.par_iter())
                                .for_each(|(((dst, &acc), &den), &n)| {
                                    let raw = acc / n.max(1) as f32;
                                    *dst = to_rgb_u32(den * denoise_blend + raw * (1.0 - denoise_blend), exposure, tonemapper);
                                });
                        } else {
                            let sc = 1.0 / samples.max(1) as f32;
                            buf.par_iter_mut()
                                .zip(accumulator.par_iter())
                                .zip(denoised_guard.par_iter())
                                .for_each(|((dst, &acc), &den)| {
                                    let raw = acc * sc;
                                    *dst = to_rgb_u32(den * denoise_blend + raw * (1.0 - denoise_blend), exposure, tonemapper);
                                });
                        }
                    } else if adaptive_on {
                        write_tonemap_adaptive(buf, &accumulator, &pixel_samples, exposure, tonemapper);
                    } else {
                        let disp = apply_optics(&accumulator, win_w, win_h, vignette, distortion);
                        write_tonemap(buf, &disp, sc, exposure, tonemapper);
                    }
                }
                #[cfg(not(feature = "denoise"))]
                if adaptive_on {
                    write_tonemap_adaptive(buf, &accumulator, &pixel_samples, exposure, tonemapper);
                } else {
                    let disp = apply_optics(&accumulator, win_w, win_h, vignette, distortion);
                    write_tonemap(buf, &disp, sc, exposure, tonemapper);
                }
                buffer.present().unwrap();
            }

            _ => {}
        }
    });
}


#[cfg(test)]
mod firefly_tests {
    use super::*;

    fn px() -> (Vec<Color>, Vec<Color>, Vec<u32>, Vec<Color>, Vec<bool>) {
        (vec![Color::default(); 1], vec![Color::default(); 1],
         vec![0u32; 1], vec![Color::default(); 1], vec![false; 1])
    }

    #[test]
    fn default_config_clamps_spike() {
        let (mut acc, mut scratch, mut n, mut m2, conv) = px();
        let ff = FireflyConfig::default();
        // 4 dark samples first so min_samples is reached and mean ~ 0 (floor applies)
        for _ in 0..4 {
            scratch[0] = Color::new(0.0, 0.0, 0.0);
            accumulate_sample(&mut acc, &scratch, &mut n, &mut m2, &conv, &ff, None);
        }
        scratch[0] = Color::new(100.0, 100.0, 100.0);   // firefly
        accumulate_sample(&mut acc, &scratch, &mut n, &mut m2, &conv, &ff, None);
        // clamped to max(8*0, FIREFLY_ABS_FLOOR=1.0) = 1.0 peak
        assert!((acc[0].x / n[0] as f32 - 1.0 / 5.0).abs() < 1e-4, "mean should be 1/5=0.2, got {}", acc[0].x / n[0] as f32);
    }

    #[test]
    fn clamp_catches_saturated_chromatic_spikes() {
        // A pure-blue dispersion firefly has luminance 0.0722*B — under the old
        // luminance-keyed clamp it passed untouched (4.33 < floor 5.0); the
        // max-channel clamp must catch it.
        let (mut acc, mut scratch, mut n, mut m2, conv) = px();
        let ff = FireflyConfig { clamp: 16.0, abs_floor: 5.0, ..Default::default() };
        for _ in 0..4 {
            scratch[0] = Color::new(0.01, 0.01, 0.01);
            accumulate_sample(&mut acc, &scratch, &mut n, &mut m2, &conv, &ff, None);
        }
        scratch[0] = Color::new(0.0, 0.0, 60.0);   // blue firefly: lum = 4.33, peak = 60
        accumulate_sample(&mut acc, &scratch, &mut n, &mut m2, &conv, &ff, None);
        let mean = acc[0] / n[0] as f32;
        // thresh = max(16*0.01, 5.0) = 5.0 -> spike scaled to peak 5.0
        assert!(mean.z < 2.0, "blue spike must be clamped, mean.z = {mean:?}");
        assert!(mean.x < 0.1, "other channels stay small, mean = {mean:?}");
    }

    #[test]
    fn zero_clamp_disables_firefly_clamp() {
        let (mut acc, mut scratch, mut n, mut m2, conv) = px();
        let ff = FireflyConfig { clamp: 0.0, ..Default::default() };
        for _ in 0..4 {
            scratch[0] = Color::new(0.0, 0.0, 0.0);
            accumulate_sample(&mut acc, &scratch, &mut n, &mut m2, &conv, &ff, None);
        }
        scratch[0] = Color::new(100.0, 100.0, 100.0);
        accumulate_sample(&mut acc, &scratch, &mut n, &mut m2, &conv, &ff, None);
        assert!((acc[0].x / n[0] as f32 - 20.0).abs() < 1e-3, "spike must pass through unclamped: mean {}", acc[0].x / n[0] as f32);
    }

    #[test]
    fn caustic_output_shares_the_beauty_clamp_and_sample_count() {
        let mut beauty = [Color::default(); 3];
        let mut caustics = [Color::default(); 3];
        let mut counts = [4; 3];
        let mut variance = [Color::default(); 3];
        let bright = Color::new(4.0, 4.0, 4.0);
        let samples = [bright, Color::new(f32::NAN, 0.0, 0.0), bright];
        let caustic_samples = [Color::new(2.0, 2.0, 2.0); 3];
        let converged = [false, false, true];
        accumulate_sample(
            &mut beauty, &samples, &mut counts, &mut variance, &converged,
            &FireflyConfig::default(), Some((&mut caustics, &caustic_samples)),
        );
        assert_eq!(counts, [5, 4, 4]);
        assert_eq!(beauty.map(|pixel| pixel.x), [1.0, 0.0, 0.0]);
        assert_eq!(caustics.map(|pixel| pixel.x), [0.5, 0.0, 0.0]);
    }
}

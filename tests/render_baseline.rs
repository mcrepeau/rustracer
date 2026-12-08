//! Statistical image-regression baseline (ROADMAP.md item 3).
//!
//! Rendering output had no regression guard: two real bugs (an essentially
//! empty photon map and a mis-calibrated power clamp) shipped because nothing
//! measured images. This test renders `scenes/bench.toml` — fixed content on
//! purpose, "edit only when you intend to change the baseline" — at a small
//! fixed size/spp and compares ROBUST STATISTICS against a committed baseline.
//! Pixel-exact or tight-PSNR comparisons are deliberately avoided: they
//! false-fail on every legitimate rendering change and train people (and
//! agents) to reflexively "fix the test".
//!
//! Run (a few seconds; deterministic — RNG is seeded per row+sample, rayon
//! only partitions rows, so the same binary renders bit-identically):
//!
//!   cargo test --release --test render_baseline -- --ignored
//!
//! Re-baseline after an INTENDED rendering change (review the printed old/new
//! deltas, and put the baseline update in its own commit so the change is
//! visible):
//!
//! Set `RUSTRACER_UPDATE_BASELINES=1` and run the same command.
//!
//! The baseline lives in `tests/baselines/bench_64.toml`. Tolerance bands are
//! provisional (sized for cross-platform f32 drift, not measured yet on both
//! CI OSes — tighten after observing one green run on each).

use std::collections::BTreeMap;
use std::fs;
use std::process::Command;

const SCENE: &str = "scenes/bench.toml";
const WIDTH: u32 = 64;
const HEIGHT: u32 = 64;
const SAMPLES: u32 = 32;
const BASELINE_PATH: &str = "tests/baselines/bench_64.toml";
const UPDATE_ENV: &str = "RUSTRACER_UPDATE_BASELINES";
const RENDER_CONFIG: &str = r#"
adaptive = false
denoise = 0.0
exposure = 1.0
firefly_clamp = 8.0
no_photon_map = false
photon_clamp = true
seed = 0
spectral_bundles = 1
tonemapper = "agx"
"#;

/// Relative tolerance per statistic. Provisional: generous until drift is
/// measured on both CI platforms, then tightened to ~3x observed spread.
const TOL: f64 = 0.10;
const TOL_TAIL: f64 = 0.30; // p99 is a tail statistic — noisier by nature

#[derive(serde::Deserialize, serde::Serialize)]
struct Baseline {
    scene: String,
    width: u32,
    height: u32,
    samples: u32,
    stats: BTreeMap<String, f64>,
}

fn lum(px: &[u8]) -> Vec<f64> {
    px.chunks_exact(3)
        .map(|c| (0.2126 * c[0] as f64 + 0.7152 * c[1] as f64 + 0.0722 * c[2] as f64) / 255.0)
        .collect()
}

/// Robust statistics: global mean / p50 / p99 plus 2x2 quadrant means. The
/// quadrants are framing-agnostic regions; the bench camera places the gems
/// in the centre and the coloured walls apart, so each quadrant averages
/// different scene content.
fn stats_of(l: &[f64]) -> BTreeMap<String, f64> {
    let mut s = BTreeMap::new();
    let mut sorted = l.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = sorted.len();
    s.insert("mean".into(), l.iter().sum::<f64>() / n as f64);
    s.insert("p50".into(), sorted[n / 2]);
    s.insert("p99".into(), sorted[n * 99 / 100]);
    for (qi, (y0, y1, x0, x1)) in quadrant_rects().iter().enumerate() {
        let mut acc = 0.0;
        let mut cnt = 0;
        for y in *y0..*y1 {
            for x in *x0..*x1 {
                acc += l[y as usize * WIDTH as usize + x as usize];
                cnt += 1;
            }
        }
        s.insert(format!("q{qi}_mean"), acc / cnt as f64);
    }
    s
}

fn quadrant_rects() -> [(u32, u32, u32, u32); 4] {
    let (w, h) = (WIDTH / 2, HEIGHT / 2);
    [(0, h, 0, w), (0, h, w, 2 * w), (h, 2 * h, 0, w), (h, 2 * h, w, 2 * w)]
}

fn render_to_png() -> Vec<u8> {
    let directory = std::env::temp_dir().join(format!("rustracer_baseline_{}", std::process::id()));
    fs::create_dir(&directory).expect("create baseline working directory");
    let out = directory.join("bench.png");
    let config = directory.join("renderer.toml");
    fs::write(&config, RENDER_CONFIG).expect("write baseline render settings");
    let status = Command::new(env!("CARGO_BIN_EXE_rustracer"))
        .args([
            "--render",
            "--scene",
            SCENE,
            "--width",
            &WIDTH.to_string(),
            "--height",
            &HEIGHT.to_string(),
            "--samples",
            &SAMPLES.to_string(),
        ])
        .arg("--config")
        .arg(&config)
        .arg("--output")
        .arg(&out)
        .status();
    let bytes = fs::read(&out);
    if out.exists() {
        fs::remove_file(&out).expect("remove temporary baseline image");
    }
    fs::remove_file(config).expect("remove temporary baseline settings");
    fs::remove_dir(directory).expect("remove baseline working directory");
    let status = status.expect("failed to spawn rustracer binary");
    assert!(status.success(), "render failed with {status}");
    bytes.expect("render did not write the PNG")
}

#[test]
#[ignore] // needs the release binary and a few seconds of render; not part of `cargo test`
fn render_baseline_stats() {
    let png = render_to_png();
    let img = image::load_from_memory(&png)
        .expect("decode PNG")
        .to_rgb8();
    assert_eq!((img.width(), img.height()), (WIDTH, HEIGHT), "unexpected image size");
    let actual = stats_of(&lum(img.as_raw()));

    if std::env::var(UPDATE_ENV).ok().as_deref() == Some("1") {
        let header = format!(
            "# Generated by tests/render_baseline.rs ({UPDATE_ENV}=1).\n\
             # Statistics of a {WIDTH}x{HEIGHT} {SAMPLES}-spp raw render of {SCENE}.\n\
             # Update ONLY in a dedicated, reviewable commit that states what rendering\n\
             # change shifted the numbers (see ROADMAP.md item 3).\n"
        );
        let body = toml::to_string(&Baseline {
            scene: SCENE.into(),
            width: WIDTH,
            height: HEIGHT,
            samples: SAMPLES,
            stats: actual.clone(),
        })
        .expect("serialize baseline");
        fs::write(BASELINE_PATH, header + &body).expect("write baseline");
        println!("BASELINE WRITTEN: {BASELINE_PATH}");
        println!("Review the numbers, then commit the file separately from any code change.");
        return;
    }

    let text = fs::read_to_string(BASELINE_PATH).unwrap_or_else(|e| {
        panic!("Cannot read {BASELINE_PATH}: {e}. Set {UPDATE_ENV}=1 to regenerate it.")
    });
    let base: Baseline = toml::from_str(&text).expect("parse baseline TOML");
    assert_eq!((base.scene.as_str(), base.width, base.height, base.samples),
               (SCENE, WIDTH, HEIGHT, SAMPLES),
               "baseline does not match this test's fixed render parameters — \
                stale baseline; regenerate with RUSTRACER_UPDATE_BASELINES=1");

    println!("{:<12} {:>10} {:>10} {:>14}  {}", "stat", "baseline", "actual", "band", "verdict");
    let mut failures = Vec::new();
    for (name, want) in &base.stats {
        let Some(&got) = actual.get(name) else {
            failures.push(format!("missing statistic {name:?} in the render"));
            continue;
        };
        let tol = if name.starts_with("p") { TOL_TAIL } else { TOL };
        let ok = (got - want).abs() <= tol * want.abs().max(1e-6);
        println!("{:<12} {:10.5} {:10.5} {:>7.0}% +/-  {}", name, want, got, tol * 100.0,
                 if ok { "PASS" } else { "FAIL" });
        if !ok {
            failures.push(format!("{name}: baseline {want:.5}, actual {got:.5} (tolerance {:.0}%)",
                                  tol * 100.0));
        }
    }
    for name in actual.keys() {
        if !base.stats.contains_key(name) {
            failures.push(format!("baseline is missing statistic {name:?} — regenerate it"));
        }
    }
    if !failures.is_empty() {
        panic!(
            "image-regression baseline mismatch:\n  {}\n\n\
             IF you intentionally changed rendering: re-baseline and put the update in \
             its own commit, quoting these deltas in the message:\n  \
             set {UPDATE_ENV}=1 and run cargo test --release --test render_baseline -- --ignored\n\n\
             IF you did not: bisect the change that shifted the output — this test measures \
             region means and percentiles of a fixed deterministic render, so drift is a \
             real behavioural change, not noise.",
            failures.join("\n  ")
        );
    }
}

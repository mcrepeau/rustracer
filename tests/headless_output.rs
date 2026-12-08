use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::time::{SystemTime, UNIX_EPOCH};

fn test_directory() -> PathBuf {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let directory =
        std::env::temp_dir().join(format!("rustracer-output-{}-{timestamp}", process::id()));
    fs::create_dir(&directory).unwrap();
    directory
}

fn render_command(config: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rustracer"));
    command
        .args([
            "--render",
            "--scene",
            "scenes/bench.toml",
            "--width",
            "8",
            "--height",
            "8",
            "--samples",
            "1",
            "--caustic-photons",
            "128",
            "--config",
        ])
        .arg(config);
    command
}

fn assert_preflight_error(command: &mut Command, error: &str) {
    let result = command.output().unwrap();
    let stdout = String::from_utf8_lossy(&result.stdout);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains(error), "expected '{error}', got '{stderr}'");
    assert!(!stdout.contains("Photon allocation:"), "{stdout}");
    assert!(!stdout.contains("Render passes completed"), "{stdout}");
}

#[test]
fn render_help_explains_presets_before_diagnostics() {
    let exe = env!("CARGO_BIN_EXE_rustracer");
    let general = Command::new(exe).arg("--help").output().unwrap();
    assert!(general.status.success());
    assert!(String::from_utf8_lossy(&general.stdout).contains("--render --help"));

    let directory = test_directory();
    for help in ["--help", "-h"] {
        let render = Command::new(exe)
            .args(["--render", "--config"])
            .arg(directory.join("missing.toml"))
            .arg(help)
            .output()
            .unwrap();
        assert!(render.status.success(), "{:?}", render.stderr);
        assert!(render.stderr.is_empty());
        let help = String::from_utf8(render.stdout).unwrap();
        let presets = help.find("CHOOSE A PRESET").unwrap();
        let diagnostics = help.find("DIAGNOSTICS").unwrap();
        assert!(presets < diagnostics);
        let guide = &help[presets..diagnostics];
        for preset in ["preview", "gem-final", "final", "reference"] {
            assert!(guide
                .lines()
                .any(|line| line.split_whitespace().next() == Some(preset)));
        }
        assert!(help.contains("--caustic-probe-grid"));
    }
    fs::remove_dir(directory).unwrap();
}

#[test]
fn raw_gem_final_uses_the_split_until_samples_are_overridden() {
    let directory = test_directory();
    let image = directory.join("render.png");
    for (extra_args, expected) in [
        (&[][..], "289 gem / 81 surroundings"),
        (&["--samples", "169"][..], "169  (strata 13×13)"),
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_rustracer"))
            .args([
                "--render", "--scene", "scenes/bench.toml", "--preset", "gem-final",
                "--denoise", "0", "--width", "16", "--height", "16", "--no-photon-map",
            ])
            .args(extra_args)
            .arg("--output")
            .arg(&image)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&result.stdout);
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        assert!(stdout.contains(&format!("Samples:    {expected}")), "{stdout}");
        assert!(!stdout.contains("OIDN"), "{stdout}");
        fs::remove_file(&image).unwrap();
    }
    fs::remove_dir(directory).unwrap();
}

#[test]
fn headless_render_rejects_invalid_outputs_before_tracing() {
    let directory = test_directory();
    let config = directory.join("renderer.toml");
    fs::write(&config, "").unwrap();
    let image = directory.join("render.png");
    let missing_parent = directory.join("missing");

    for (flag, filename, error) in [
        ("--output", "render.png", "Failed to save image"),
        (
            "--linear-pfm",
            "linear.pfm",
            "Failed to save linear radiance",
        ),
        (
            "--caustic-pfm",
            "caustic.pfm",
            "Failed to save mapped caustics",
        ),
    ] {
        let invalid_path = missing_parent.join(filename);
        let mut command = render_command(&config);
        if flag != "--output" {
            command.arg("--output").arg(&image);
        }
        assert_preflight_error(command.arg(flag).arg(&invalid_path), error);
        assert!(!image.exists(), "{flag} wrote a PNG after an output error");
    }

    for filename in ["render.unknown", "render.exr"] {
        assert_preflight_error(
            render_command(&config)
                .arg("--output")
                .arg(directory.join(filename)),
            "Failed to save image",
        );
    }
    let csv = missing_parent.join("probe.csv");
    assert_preflight_error(
        render_command(&config)
            .args(["--caustic-probe-grid", "0", "0", "0", "0", "0", "1"])
            .arg(&csv),
        "Caustic probe failed",
    );

    fs::write(&image, "original").unwrap();
    assert_preflight_error(
        render_command(&config)
            .arg("--output")
            .arg(&image)
            .arg("--linear-pfm")
            .arg(directory.join("./render.png")),
        "Output paths must be separate",
    );
    assert_eq!(fs::read(&image).unwrap(), b"original");
    fs::remove_file(image).unwrap();
    fs::remove_file(config).unwrap();
    fs::remove_dir(directory).unwrap();
}

#[test]
fn headless_render_rejects_invalid_settings_before_photon_emission() {
    let directory = test_directory();
    let config = directory.join("renderer.toml");
    fs::write(&config, "").unwrap();

    for (args, error) in [
        (&["--width", "0"][..], "Invalid resolution"),
        (
            &["--width", "65536", "--height", "65536"][..],
            "Invalid resolution",
        ),
        (
            &["--samples", "0"][..],
            "Sample count must be greater than zero",
        ),
        (&["--exposure", "NaN"][..], "--exposure must be finite"),
        (&["--frames", "12"][..], "--frames requires --animate"),
        (
            &["--animate"][..],
            "--animate requires a scene with an [animation] block",
        ),
        (
            &["--caustic-source", "area:100"][..],
            "is not active in this scene",
        ),
    ] {
        assert_preflight_error(render_command(&config).args(args), error);
    }

    fs::remove_file(config).unwrap();
    fs::remove_dir(directory).unwrap();
}

#[test]
fn headless_render_rejects_repeated_settings_options() {
    let directory = test_directory();
    let config = directory.join("renderer.toml");
    fs::write(&config, "").unwrap();
    assert_preflight_error(
        render_command(&config).arg("--config").arg(&config),
        "--config may only be specified once",
    );
    assert_preflight_error(
        render_command(&config).args(["--preset", "preview", "--preset", "reference"]),
        "--preset may only be specified once",
    );
    fs::remove_file(config).unwrap();
    fs::remove_dir(directory).unwrap();
}

#[test]
fn headless_outputs_cannot_overwrite_the_scene_or_settings() {
    let directory = test_directory();
    let scene = directory.join("scene.toml");
    let original = fs::read("scenes/bench.toml").unwrap();
    fs::write(&scene, &original).unwrap();
    let config = directory.join("renderer.toml");
    let config_content = b"width = 8\n";
    fs::write(&config, config_content).unwrap();
    let image = directory.join("render.png");

    assert_preflight_error(
        render_command(&config)
            .arg("--scene")
            .arg(&scene)
            .arg("--output")
            .arg(&image)
            .arg("--linear-pfm")
            .arg(directory.join("./scene.toml")),
        "would overwrite input",
    );
    assert_preflight_error(
        render_command(&config)
            .arg("--scene")
            .arg(&scene)
            .args(["--caustic-probe-grid", "0", "0", "0", "0", "0", "1"])
            .arg(&config),
        "would overwrite input",
    );

    let preset_dir = directory.join("presets");
    fs::create_dir(&preset_dir).unwrap();
    let preset = preset_dir.join("test.toml");
    fs::write(&preset, config_content).unwrap();
    let benchmark = fs::canonicalize("scenes/bench.toml").unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_rustracer"));
    assert_preflight_error(
        command
            .current_dir(&directory)
            .args(["--render", "--preset", "test", "--scene"])
            .arg(benchmark)
            .arg("--output")
            .arg(&image)
            .arg("--caustic-pfm")
            .arg(&preset),
        "would overwrite input",
    );

    assert_eq!(fs::read(&scene).unwrap(), original);
    assert_eq!(fs::read(&config).unwrap(), config_content);
    assert_eq!(fs::read(&preset).unwrap(), config_content);
    assert!(!image.exists());
    fs::remove_file(preset).unwrap();
    fs::remove_dir(preset_dir).unwrap();
    fs::remove_file(scene).unwrap();
    fs::remove_file(config).unwrap();
    fs::remove_dir(directory).unwrap();
}

#[test]
fn animation_checks_later_frame_paths_before_tracing() {
    let directory = test_directory();
    let config = directory.join("renderer.toml");
    fs::write(&config, "").unwrap();
    let scene = directory.join("animated.toml");
    let benchmark = fs::read_to_string("scenes/bench.toml").unwrap();
    let animation = r#"
[animation]
fps = 2
duration = 1.0

[animation.orbit]
center = [0.0, 0.0, 0.0]
radius = 9.0
height = 3.4
look_at = [0.0, 2.247, 1.1993]
start_angle = 180.0
end_angle = 190.0
"#;
    fs::write(&scene, format!("{benchmark}\n{animation}")).unwrap();
    let first_frame = directory.join("benchmark_0000.png");
    let blocked_frame = directory.join("benchmark_0001.png");
    fs::create_dir(&blocked_frame).unwrap();
    assert_preflight_error(
        render_command(&config)
            .arg("--scene")
            .arg(&scene)
            .args(["--animate", "--linear-pfm", "linear.pfm"])
            .arg("--output")
            .arg(&directory),
        "--linear-pfm currently supports still renders only",
    );
    assert_preflight_error(
        render_command(&config)
            .arg("--scene")
            .arg(&scene)
            .args(["--animate", "--output"])
            .arg(&directory),
        "benchmark_0001.png",
    );
    assert!(!first_frame.exists());
    fs::remove_dir(blocked_frame).unwrap();
    fs::remove_file(scene).unwrap();
    fs::remove_file(config).unwrap();
    fs::remove_dir(directory).unwrap();
}

#[test]
fn reference_and_explicit_zero_skip_denoising() {
    let directory = test_directory();
    let config = directory.join("renderer.toml");
    fs::write(
        &config,
        "adaptive = true\nno_photon_map = true\ndenoise = 0.7\n",
    )
    .unwrap();

    for (name, args) in [
        ("reference", &["--preset", "reference"][..]),
        (
            "explicit-zero",
            &["--preset", "final", "--denoise", "0"][..],
        ),
    ] {
        let image = directory.join(format!("{name}.png"));
        let result = Command::new(env!("CARGO_BIN_EXE_rustracer"))
            .args([
                "--render",
                "--scene",
                "scenes/bench.toml",
                "--width",
                "8",
                "--height",
                "8",
                "--samples",
                "4",
                "--caustic-photons",
                "128",
                "--config",
            ])
            .arg(&config)
            .arg("--output")
            .arg(&image)
            .args(args)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&result.stdout);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{name}: {stderr}");
        assert!(image.is_file(), "{name}: {stdout}");
        assert!(stdout.contains("Samples:    4"), "{name}: {stdout}");
        assert!(stdout.contains("Photon map build:"), "{name}: {stdout}");
        assert!(!stdout.contains("Denoising with OIDN"), "{name}: {stdout}");
        assert!(!stdout.contains("Denoiser:"), "{name}: {stdout}");
        assert!(
            !stderr.contains("lacks the 'denoise' feature"),
            "{name}: {stderr}"
        );
        fs::remove_file(image).unwrap();
    }

    fs::remove_file(config).unwrap();
    fs::remove_dir(directory).unwrap();
}

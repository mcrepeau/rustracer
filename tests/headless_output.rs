use std::fs;
use std::process::{self, Command};
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn headless_render_reports_output_write_failures() {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let directory =
        std::env::temp_dir().join(format!("rustracer-output-{}-{timestamp}", process::id()));
    fs::create_dir(&directory).unwrap();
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
                "--no-photon-map",
                "--config",
            ])
            .arg(&config);
        if flag != "--output" {
            command.arg("--output").arg(&image);
        }
        let result = command.arg(flag).arg(&invalid_path).output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);

        assert_eq!(result.status.code(), Some(1), "{flag}: {stderr}");
        assert!(stderr.contains(error), "{flag}: {stderr}");
        assert!(stderr.contains(filename), "{flag}: {stderr}");
        assert!(!image.exists(), "{flag} wrote a PNG after an output error");
    }

    fs::remove_file(config).unwrap();
    fs::remove_dir(directory).unwrap();
}

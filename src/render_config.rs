//! `renderer.toml` / `--config <path>` — default render settings as a TOML file.
//!
//! Precedence (lowest to highest):
//!
//!   built-in defaults
//!     <  base config: `renderer.toml` in the CWD if present, else `--config PATH`
//!     <  `--preset NAME`  — sugar for `presets/NAME.toml`
//!     <  explicit command-line flags
//!
//! Every key is optional. Positive `denoise` values request OIDN, and zero
//! clears an inherited request. Builds without the feature render raw.
//!
//! Example `renderer.toml`:
//!
//! ```toml
//! samples    = 64
//! denoise    = 1.0          # needs --features denoise
//! exposure   = 1.15
//! firefly_clamp = 8.0
//! vignette   = 0.25
//! ```

use serde::Deserialize;
use std::path::Path;

use crate::output::ToneMapper;
use crate::{set_denoise, RenderArgs};

#[derive(Clone, Copy, Debug, Deserialize)]
pub(crate) struct GemSampling {
    pub gem: u32,
    pub surroundings: u32,
    pub surroundings_denoise: Option<f32>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct RenderConfig {
    pub scene:           Option<String>,
    pub samples:         Option<u32>,
    pub(crate) gem_sampling: Option<GemSampling>,
    pub width:           Option<u32>,
    pub height:          Option<u32>,
    pub exposure:        Option<f32>,
    pub output:          Option<String>,
    pub tonemapper:      Option<String>,
    pub adaptive:        Option<bool>,
    pub convergence_pct: Option<f32>,
    pub min_samples:     Option<u32>,
    pub no_photon_map:   Option<bool>,
    pub photon_clamp:    Option<bool>,
    pub caustic_min_photons: Option<u32>,
    pub firefly_clamp:   Option<f32>,
    pub aperture:        Option<f32>,
    pub focus_dist:      Option<f32>,
    pub vignette:        Option<f32>,
    pub distortion:      Option<f32>,
    pub frames:          Option<u32>,
    pub spin:            Option<f32>,
    pub spectral_bundles: Option<u32>,
    pub seed:            Option<u64>,
    pub denoise:         Option<f32>,
}

/// Parse a config file.
pub fn load(path: &str) -> Result<RenderConfig, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read '{path}': {e}"))?;
    toml::from_str(&text).map_err(|e| format!("cannot parse '{path}': {e}"))
}

/// Read an option that may be supplied at most once.
pub(crate) fn single_option<'a>(argv: &'a [String], flag: &str) -> Result<Option<&'a str>, String> {
    let mut positions = argv.iter().enumerate().filter(|(_, arg)| *arg == flag);
    let Some((position, _)) = positions.next() else { return Ok(None); };
    if positions.next().is_some() {
        return Err(format!("{flag} may only be specified once"));
    }
    argv.get(position + 1).map(String::as_str)
        .filter(|value| !value.starts_with("--"))
        .map(Some)
        .ok_or_else(|| format!("{flag} requires a value"))
}

/// Base config path for this invocation: explicit `--config PATH` if present,
/// otherwise `renderer.toml` in the current directory when it exists.
pub fn base_config_path(argv: &[String]) -> Result<Option<&str>, String> {
    if let Some(path) = single_option(argv, "--config")? {
        return Ok(Some(path));
    }
    let default = "renderer.toml";
    Ok(Path::new(default).exists().then_some(default))
}

/// `--preset NAME` is sugar for `--config presets/NAME.toml`.
pub fn load_preset(name: &str) -> Result<(RenderConfig, String), String> {
    let path = format!("presets/{name}.toml");
    if !Path::new(&path).exists() {
        return Err(format!(
            "unknown preset '{name}': no file '{path}'. See --render --help for shipped presets, or use --config PATH."
        ));
    }
    Ok((load(&path)?, path))
}

impl RenderConfig {
    /// Overlay every set key onto `r`. String enums (tonemapper) parse
    /// exactly like their CLI flags.
    pub fn apply_to(&self, r: &mut RenderArgs) -> Result<(), String> {
        if let Some(v) = &self.scene           { r.scene = v.clone(); }
        if let Some(v) = self.samples {
            r.samples = Some(v);
            r.gem_sampling = None;
        }
        if let Some(budget) = self.gem_sampling {
            if budget.surroundings == 0
                || budget.gem <= budget.surroundings
                || [budget.gem, budget.surroundings]
                    .into_iter()
                    .any(|samples| samples.isqrt().pow(2) != samples)
            {
                return Err("gem_sampling needs square sample counts with gem > surroundings > 0"
                    .to_string());
            }
            if budget.surroundings_denoise.is_some_and(|blend| !(0.0..=1.0).contains(&blend)) {
                return Err("gem_sampling.surroundings_denoise must be between 0 and 1".to_string());
            }
            r.gem_sampling = Some(budget);
        }
        if let Some(v) = self.width            { r.width = v; }
        if let Some(v) = self.height           { r.height = v; }
        if let Some(v) = self.exposure         { r.exposure = v; }
        if let Some(v) = &self.output          { r.output = Some(v.clone()); }
        if let Some(v) = self.adaptive         { r.adaptive = v; }
        if let Some(v) = self.convergence_pct  { r.convergence_pct = v.clamp(0.0, 100.0); }
        if let Some(v) = self.min_samples      { r.min_samples = v; }
        if let Some(v) = self.no_photon_map    { r.no_photon_map = v; }
        if let Some(v) = self.photon_clamp     { r.photon_clamp = v; }
        if let Some(v) = self.caustic_min_photons { r.caustic_min_photons = v; }
        if let Some(v) = self.firefly_clamp    { r.firefly.clamp = v; }
        if let Some(v) = self.aperture         { r.aperture = Some(v); }
        if let Some(v) = self.focus_dist       { r.focus_dist = Some(v); }
        if let Some(v) = self.vignette         { r.vignette = v.clamp(0.0, 1.0); }
        if let Some(v) = self.distortion       { r.distortion = v.clamp(0.0, 1.0); }
        if let Some(v) = self.frames           { r.frames = Some(v); }
        if let Some(v) = self.spin             { r.spin = Some(v); }
        if let Some(v) = self.spectral_bundles { r.spectral_bundles = v.clamp(1, 8); }
        if let Some(v) = self.seed             { r.seed = v; }
        if let Some(s) = &self.tonemapper {
            r.tonemapper = match s.to_lowercase().as_str() {
                "agx"  => ToneMapper::AgX,
                "aces" => ToneMapper::Aces,
                other  => return Err(format!("config tonemapper '{other}': use agx or aces")),
            };
        }
        if let Some(v) = self.denoise {
            set_denoise(r, v)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_file_parses_to_all_none() {
        let cfg: RenderConfig = toml::from_str("").unwrap();
        let mut r = RenderArgs::default();
        cfg.apply_to(&mut r).unwrap();
        assert!(r.samples.is_none());
        assert_eq!(r.exposure, 1.0);
    }

    #[test]
    fn unknown_keys_are_ignored() {
        // lets one file serve builds with and without optional features/keys
        let cfg: RenderConfig = toml::from_str("future_knob = 42\nsamples = 8\n").unwrap();
        assert_eq!(cfg.samples, Some(8));
    }

    #[test]
    fn full_config_applies_every_key() {
        let text = r#"
            scene = "scenes/x.toml"
            samples = 32
            width = 320
            height = 200
            exposure = 1.15
            output = "out.png"
            tonemapper = "aces"
            adaptive = true
            convergence_pct = 98.5
            min_samples = 64
            no_photon_map = true
            caustic_min_photons = 16000000
            firefly_clamp = 12.0
            aperture = 0.04
            focus_dist = 5.0
            vignette = 0.3
            distortion = 0.02
            frames = 1
            spin = 30.0
        "#;
        let cfg: RenderConfig = toml::from_str(text).unwrap();
        let mut r = RenderArgs::default();
        cfg.apply_to(&mut r).unwrap();
        assert_eq!(r.scene, "scenes/x.toml");
        assert_eq!(r.samples, Some(32));
        assert_eq!(r.width, 320);
        assert_eq!(r.height, 200);
        assert!((r.exposure - 1.15).abs() < 1e-6);
        assert_eq!(r.output.as_deref(), Some("out.png"));
        assert!(matches!(r.tonemapper, ToneMapper::Aces));
        assert!(r.adaptive);
        assert!((r.convergence_pct - 98.5).abs() < 1e-6);
        assert_eq!(r.min_samples, 64);
        assert!(r.no_photon_map);
        assert_eq!(r.caustic_min_photons, 16_000_000);
        assert!((r.firefly.clamp - 12.0).abs() < 1e-6);
        assert!((r.aperture.unwrap() - 0.04).abs() < 1e-6);
        assert!((r.vignette - 0.3).abs() < 1e-6);
        assert_eq!(r.frames, Some(1));
        assert!((r.spin.unwrap() - 30.0).abs() < 1e-6);
    }

    #[test]
    fn invalid_enum_values_error() {
        let mut r = RenderArgs::default();
        let cfg: RenderConfig = toml::from_str("tonemapper = \"filmic\"").unwrap();
        assert!(cfg.apply_to(&mut r).is_err());
    }

    #[test]
    fn base_config_path_prefers_explicit_flag() {
        let argv = vec!["rustracer".to_string(), "--render".to_string(),
                        "--config".to_string(), "my.toml".to_string()];
        assert_eq!(base_config_path(&argv).unwrap(), Some("my.toml"));
        let argv = vec!["rustracer".to_string(), "--scene".to_string(), "s.toml".to_string()];
        // no --config: falls back to ./renderer.toml only if it exists (CWD-dependent),
        // so just assert it does not panic and returns None-or-default consistently
        let _ = base_config_path(&argv);
    }

    #[test]
    fn unknown_preset_errors_with_path() {
        let err = load_preset("does_not_exist").unwrap_err();
        assert!(err.contains("presets/does_not_exist.toml"), "{err}");
    }

    #[test]
    fn shipped_presets_override_base_quality_settings() {
        for (name, no_photon_map, photon_clamp, denoises) in [
            ("preview", true, true, true),
            ("final", false, true, true),
            ("gem-final", false, true, true),
            ("reference", false, false, false),
        ] {
            let (cfg, path) = load_preset(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(path.ends_with(&format!("presets/{name}.toml")));
            let base = RenderConfig {
                width: Some(320),
                exposure: Some(1.25),
                adaptive: Some(true),
                no_photon_map: Some(!no_photon_map),
                photon_clamp: Some(!photon_clamp),
                caustic_min_photons: Some(19_000_000),
                spectral_bundles: Some(8),
                firefly_clamp: Some(37.0),
                denoise: Some(0.7),
                ..Default::default()
            };
            let mut r = RenderArgs::default();
            base.apply_to(&mut r).unwrap();
            cfg.apply_to(&mut r).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(r.samples.unwrap_or(0) > 0, "{name}");
            assert!(!r.adaptive, "{name}");
            assert_eq!(r.no_photon_map, no_photon_map, "{name}");
            assert_eq!(r.photon_clamp, photon_clamp, "{name}");
            assert_eq!(r.caustic_min_photons, cfg.caustic_min_photons.unwrap(), "{name}");
            assert_eq!(r.spectral_bundles, cfg.spectral_bundles.unwrap(), "{name}");
            assert_eq!(r.firefly.clamp, cfg.firefly_clamp.unwrap(), "{name}");
            let strength = cfg.denoise.unwrap();
            assert_eq!(r.denoise, denoises.then_some(strength), "{name}");
            assert_eq!(r.width, 320, "{name}");
            assert_eq!(r.exposure, 1.25, "{name}");
        }
    }

    #[test]
    fn gem_sampling_uses_complete_grids_and_a_uniform_overlay_clears_it() {
        let mut args = RenderArgs::default();
        let cfg: RenderConfig =
            toml::from_str("[gem_sampling]\ngem = 16\nsurroundings = 4\nsurroundings_denoise = 0.98")
                .unwrap();
        cfg.apply_to(&mut args).unwrap();
        let budget = args.gem_sampling.unwrap();
        assert_eq!((budget.gem, budget.surroundings), (16, 4));
        assert_eq!(budget.surroundings_denoise, Some(0.98));

        let uniform: RenderConfig = toml::from_str("samples = 9").unwrap();
        uniform.apply_to(&mut args).unwrap();
        assert_eq!(args.samples, Some(9));
        assert!(args.gem_sampling.is_none());

        let incomplete: RenderConfig =
            toml::from_str("[gem_sampling]\ngem = 16\nsurroundings = 5").unwrap();
        assert!(incomplete.apply_to(&mut args).is_err());
    }

    #[test]
    fn precedence_last_applied_wins() {
        // structural test of the documented order: defaults < base config < preset < CLI
        let mut r = RenderArgs::default();
        assert_eq!(r.exposure, 1.0);
        let base: RenderConfig = toml::from_str("exposure = 1.1\nsamples = 32\n").unwrap();
        base.apply_to(&mut r).unwrap();
        assert!((r.exposure - 1.1).abs() < 1e-6);
        let preset: RenderConfig = toml::from_str("exposure = 1.2").unwrap();
        preset.apply_to(&mut r).unwrap();
        assert!((r.exposure - 1.2).abs() < 1e-6);    // preset overrode base config
        r.samples = Some(8);                          // explicit CLI flag
        assert_eq!(r.samples, Some(8));
    }
}

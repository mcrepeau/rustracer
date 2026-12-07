//! Scene file loading, split from the former single-file scene_file.rs.
//!
//! `load`/`load_with` stay here; the TOML schema lives in config.rs, the
//! scene assembly in build.rs, and the gem translation in gem_builder.rs.
//! Re-exports keep every `crate::scene_file::...` path stable.

mod build;
mod config;
mod gem_builder;

pub use config::*;

use build::build;
use crate::scene::SceneData;
use crate::vec3::{Color, Point3, Vec3};

// ── Public entry point ────────────────────────────────────────────────────────

/// Parse `path` (TOML) and return a fully built `SceneData`, or a human-readable
/// error string suitable for printing to the console.
pub fn load(path: &str) -> Result<SceneData, String> {
    load_with(path, None)
}

/// Like `load`, but overrides every [[gems]] `spin` (static rotation about the
/// gem's own vertical axis, degrees).  Used by `--spin <deg>` to render a series
/// of crisp stills with the gem rotated: static placement, no motion blur, the
/// camera never moves.
pub fn load_with(path: &str, gem_spin: Option<f32>) -> Result<SceneData, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {path}: {e}"))?;
    let mut file: SceneFile = toml::from_str(&text)
        .map_err(|e| format!("parse error in {path}:\n{e}"))?;
    if let Some(s) = gem_spin { apply_gem_spin(&mut file, s); }
    // Asset paths in the file resolve relative to the scene file's own
    // directory first (so scenes/ can carry its own assets/), then cwd, then
    // the shared scenes/assets/ pool.
    let base = std::path::Path::new(path)
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .to_path_buf();
    build(file, &base)
}

/// Set `spin` on every gem (used by `load_with` / `--spin`).
fn apply_gem_spin(file: &mut SceneFile, spin: f32) {
    for g in file.gems.iter_mut() { g.spin = Some(spin); }
}


// ── Tiny array-to-vec3/point3/color helpers ───────────────────────────────────

#[inline] fn v3([x, y, z]: [f32; 3]) -> Vec3   { Vec3::new(x, y, z) }
#[inline] fn p3([x, y, z]: [f32; 3]) -> Point3 { Point3::new(x, y, z) }
#[inline] fn col([r, g, b]: [f32; 3]) -> Color  { Color::new(r, g, b) }


#[cfg(test)]
mod tests {
    use super::*;
    use super::build::{build_material, load_img};
    use super::gem_builder::{build_gem, gem_absorption, gem_preset};
    use crate::photon::PhotonSourceId;
    use crate::ray::Ray;

    const WEIGHTED_CAUSTICS_SCENE: &str = r#"
[camera]
look_from = [0, 2, -5]
look_at = [0, 0, 0]

[background]
type = "physical"
sun_elevation = -10

[[lights]]
corner = [-1, 2, -1]
u = [1, 0, 0]
v = [0, 0, 1]
color = [1, 1, 1]

[[lights]]
corner = [0, 2, -1]
u = [1, 0, 0]
v = [0, 0, 1]
color = [1, 1, 1]

[caustics]
num_photons = 60
weights = { sun = 5, "area:0" = 4 }
"#;

    #[test]
    fn scene_caustic_weights_follow_active_sources_and_can_be_overridden() {
        let file = toml::from_str(WEIGHTED_CAUSTICS_SCENE).unwrap();
        let mut scene = build(file, std::path::Path::new(".")).unwrap();
        let area0 = PhotonSourceId::AreaLight(0);
        let area1 = PhotonSourceId::AreaLight(1);
        let sun = PhotonSourceId::Sun;

        let counts = scene.rebuild_caustics_with_power_clamp_and_seed(true, 0, None).unwrap();
        assert_eq!(counts, [(area0, 47), (area1, 13)]);
        let counts = scene.rebuild_caustics_with_power_clamp_and_seed(true, 0, Some(&[])).unwrap();
        assert_eq!(counts, [(area0, 30), (area1, 30)]);
        let counts = scene.rebuild_caustics_with_power_clamp_and_seed(true, 0, Some(&[(area1, 4)])).unwrap();
        assert_eq!(counts, [(area0, 13), (area1, 47)]);

        if let crate::renderer::Background::Physical { sun_dir, .. } = &mut scene.background {
            *sun_dir = Vec3::new(0.0, 1.0, 0.0);
        }
        let counts = scene.rebuild_caustics_with_power_clamp_and_seed(true, 0, None).unwrap();
        assert_eq!(counts, [(sun, 29), (area0, 24), (area1, 7)]);
    }

    #[test]
    fn scene_caustic_weights_reject_missing_emitters_and_zero_weights() {
        for (entry, expected_error) in [
            ("\"area:99\" = 5", "inactive source 'area:99'"),
            ("sun = 0", "weight for 'sun' must be positive"),
        ] {
            let text = WEIGHTED_CAUSTICS_SCENE.replace("sun = 5", entry);
            let file = toml::from_str(&text).unwrap();
            let error = build(file, std::path::Path::new(".")).err().expect("invalid source weights");
            assert!(error.contains(expected_error), "{error}");
        }
    }

    #[test]
    fn gem_rest_on_touches_floor_plane() {
        for rest in ["culet", "table", "pavilion", "girdle"] {
            let text = format!(
                "name = \"t\"
[camera]
look_from = [0, 2, -5]
look_at = [0, 0, 0]
\n                 [background]
type = \"solid\"
color = [0, 0, 0]
\n                 [[gems]]
report = \"T\"
measurements_mm = [3.875, 3.875, 2.42]
\n                 table_pct = 61
crown_pct = 13
pavilion_pct = 44.5
color_grade = \"D\"
\n                 center = [0.0, 0.25, 0.0]
scale_mm = 0.258065
rest_on = \"{rest}\"
"
            );
            let file: SceneFile = toml::from_str(&text).unwrap();
            let h = build_gem(&file.gems[0]).unwrap();
            // Ray-cast straight down through the gem centre: the hit point is
            // the true contact point (a rotated AABB would be conservative).
            let ray = Ray::new(Point3::new(0.0, -10.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
            let rec = h.hit(&ray, 0.001, f32::INFINITY).expect("downward ray must hit the gem");
            assert!(
                (rec.p.y - 0.25).abs() < 0.01,
                "rest_on={rest}: expected contact at the surface y=0.25, got y = {}",
                rec.p.y
            );
            if rest == "pavilion" {
                // The contact face must be a pavilion facet lying flat:
                // its outward normal points straight down.
                assert!(rec.normal.y < -0.99,
                        "rest_on=pavilion: contact normal should be straight down, got {:?}", rec.normal);
            }
        }
    }

    #[test]
    fn env_map_visible_gradient_parses() {
        let text = "name = \"t\"\n[camera]\nlook_from = [0,0,-5]\nlook_at = [0,0,0]\n[background]\ntype = \"env_map\"\npath = \"x.hdr\"\nvisible = { type = \"gradient\", top = [1.0, 1.0, 1.0], bottom = [0.8, 0.8, 0.8] }\n";
        let file: SceneFile = toml::from_str(text).unwrap();
        match &file.background {
            BackgroundConfig::EnvMap { visible: Some(VisibleBg::Gradient { .. }), .. } => {}
            _ => panic!("gradient visible not parsed"),
        }
    }

    #[test]
    fn env_map_visible_field_parses() {
        let text = "name = \"t\"
[camera]
look_from = [0,0,-5]
look_at = [0,0,0]
[background]
type = \"env_map\"
path = \"x.hdr\"
visible = { type = \"solid\", color = [1.0, 1.0, 1.0] }
";
        let file: SceneFile = toml::from_str(text).unwrap();
        match &file.background {
            BackgroundConfig::EnvMap { visible, .. } =>
                assert!(visible.is_some(), "visible parsed as None"),
            _ => panic!("wrong background variant"),
        }
    }

    #[test]
    fn load_img_supports_tiff() {
        // Poly Haven-style TIFF maps must load through image::open (tiff is a
        // default image feature) and round-trip pixel values exactly.
        let path = std::env::temp_dir().join(format!("rustracer_tiff_test_{}.tiff", std::process::id()));
        let img = image::RgbImage::from_fn(2, 2, |x, y| image::Rgb([(x * 40) as u8, (y * 80) as u8, 200u8]));
        img.save(&path).expect("save test tiff");
        let loaded = load_img(path.to_str().unwrap()).expect("load tiff");
        assert_eq!(loaded.dimensions(), (2, 2));
        assert_eq!(loaded.get_pixel(1, 1).0, [40, 80, 200]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rotate_euler_param_parses_for_objects_and_gems() {
        let text = "name = \"t\"\n[camera]\nlook_from = [0,0,-5]\nlook_at = [0,0,0]\n[background]\ntype = \"solid\"\ncolor = [0.1, 0.1, 0.1]\n[[objects]]\nshape = { type = \"sphere\", center = [2,0,0], radius = 0.5 }\nmaterial = { type = \"lambertian\", color = [0.5, 0.5, 0.5] }\nrotate = [0.0, 90.0, 0.0]\nspin = 15.0\n[[gems]]\nmeasurements_mm = [5.0, 5.0, 3.0]\nmaterial = \"diamond\"\ncolor_grade = \"D\"\ncenter = [0.0, 0.5, 0.0]\nscale_mm = 0.001\nrotate = [10.0, 0.0, 0.0]\nspin = 30.0\n";
        let file: SceneFile = toml::from_str(text).unwrap();
        assert_eq!(file.objects[0].rotate, Some([0.0, 90.0, 0.0]));
        assert_eq!(file.objects[0].spin, Some(15.0));
        assert_eq!(file.gems[0].spin, Some(30.0));
        assert_eq!(file.gems[0].rotate, Some([10.0, 0.0, 0.0]));
        build(file, std::path::Path::new(".")).unwrap();  // builds with rotations applied
    }

    #[test]
    fn apply_gem_spin_sets_every_gem() {
        let text = "name = \"t\"\n[camera]\nlook_from = [0,0,-5]\nlook_at = [0,0,0]\n[background]\ntype = \"solid\"\ncolor = [0.1,0.1,0.1]\n[[gems]]\nmeasurements_mm = [5.0,5.0,3.0]\nmaterial = \"diamond\"\ncenter = [0,0,0]\nscale_mm = 0.001\n[[gems]]\nmeasurements_mm = [4.0,4.0,2.5]\nmaterial = \"ruby\"\ncenter = [2,0,0]\nscale_mm = 0.001\n";
        let mut file: SceneFile = toml::from_str(text).unwrap();
        apply_gem_spin(&mut file, 45.0);
        assert_eq!(file.gems.len(), 2);
        assert!(file.gems.iter().all(|g| g.spin == Some(45.0)));
    }

    #[test]
    fn gem_girdle_finish_parses_and_validates() {
        let g = parse_gem("[[gems]]\nmeasurements_mm = [5.0, 5.0, 3.0]\nmaterial = \"diamond\"\ncolor_grade = \"D\"\ncenter = [0,0,0]\nscale_mm = 0.001\ngirdle_finish = \"faceted\"\n");
        assert_eq!(g.girdle_finish.as_deref(), Some("faceted"));
        build_gem(&g).expect("faceted builds");
        let bad = parse_gem("[[gems]]\nmeasurements_mm = [5.0, 5.0, 3.0]\nmaterial = \"diamond\"\ncolor_grade = \"D\"\ncenter = [0,0,0]\nscale_mm = 0.001\ngirdle_finish = \"rough\"\n");
        assert!(build_gem(&bad).is_err(), "unknown finish must error");
    }

    #[test]
    fn sample_scene_file_loads() {
        // scenes/sample.toml is the documented parameter reference (README points
        // to it) — it must always parse and build.
        let scene = load("scenes/sample.toml").expect("scenes/sample.toml must load");
        assert_eq!(scene.name, "Sample scene");
        assert!(!scene.lights.objects.is_empty(), "sample scene should have one light");
        assert!(scene.animation.is_none(), "sample scene ships with animation commented out");
    }

    #[test]
    fn gem_absorption_rescales_with_scale_mm() {
        let (_, _, ruby) = gem_preset("ruby").unwrap();   // [25, 550, 450] at scale_mm 0.001
        let g_m = parse_gem("[[gems]]\nmeasurements_mm = [5.0, 5.0, 3.0]\nmaterial = \"ruby\"\ncolor_grade = \"F\"\ncenter = [0,0,0]\nscale_mm = 0.001\n");
        let a_m = gem_absorption(&g_m, ruby);
        assert!((a_m.x - 25.0).abs() < 1e-4 && (a_m.y - 550.0).abs() < 1e-3, "calibration scale: {a_m:?}");
        // same stone normalized to 1 scene unit (scale_mm = 1/5): 200x less sigma,
        // so Beer-Lambert depth over the 1-unit path matches the physical stone
        let g_n = parse_gem("[[gems]]\nmeasurements_mm = [5.0, 5.0, 3.0]\nmaterial = \"ruby\"\ncolor_grade = \"F\"\ncenter = [0,0,0]\nscale_mm = 0.2\n");
        let a_n = gem_absorption(&g_n, ruby);
        assert!((a_n.x - 25.0 * 0.005).abs() < 1e-5 && (a_n.y - 550.0 * 0.005).abs() < 1e-4, "normalized scale: {a_n:?}");
        // explicit absorption is per scene unit and must NOT be rescaled
        let g_x = parse_gem("[[gems]]\nmeasurements_mm = [5.0, 5.0, 3.0]\nmaterial = \"ruby\"\ncolor_grade = \"F\"\nabsorption = [1.0, 2.0, 3.0]\ncenter = [0,0,0]\nscale_mm = 0.2\n");
        let a_x = gem_absorption(&g_x, ruby);
        assert!((a_x.z - (450.0 * 0.005 + 3.0)).abs() < 1e-4, "explicit override: {a_x:?}");
        // grade tint also rescales: grade K at scale 0.001 has sigma 230
        let g_k = parse_gem("[[gems]]\ncarat = 1.0\ncolor_grade = \"K\"\ncenter = [0,0,0]\nscale_mm = 0.001\n");
        let a_k = gem_absorption(&g_k, Color::new(0.0, 0.0, 0.0));
        assert!((a_k.x - 230.0).abs() < 1e-3, "grade K tint: {a_k:?}");
    }

    #[test]
    fn noise_material_builds_from_toml() {

        let cfg: MaterialConfig = toml::from_str(
            "type = \"noise\"
lo = [0.4,0.4,0.42]
hi = [0.45,0.45,0.47]").unwrap();
        build_material(cfg, std::path::Path::new(".")).unwrap();   // default scale = 3.0
    }

    fn parse_gem(gem_block: &str) -> GemConfig {

        let text = format!(
            "name = \"t\"
[camera]
look_from = [0,0,-1]
look_at = [0,0,0]
[background]
type = \"solid\"
color = [0,0,0]
{gem_block}"
        );
        let file: SceneFile = toml::from_str(&text).unwrap();
        assert_eq!(file.gems.len(), 1);
        file.gems.into_iter().next().unwrap()
    }

    #[test]
    fn gem_carat_maps_to_girdle_diameter() {
        let g = parse_gem("[[gems]]
carat = 1.0
center = [0,0,0]
");
        let h = build_gem(&g).unwrap();
        let bb = h.bounding_box().unwrap();
        let width = bb.max.x - bb.min.x;
        // 1 ct -> d = (1/0.00355)^(1/3) ~= 6.55 mm; scale_mm default 0.001 -> 0.00655 units.
        // The bbox uses the smooth 64-gon band circumradius r/cos(pi/64), so width = d*scale/cos(pi/64).
        let expected = (1.0f32 / 0.00355).cbrt() * 0.001 / (std::f32::consts::PI / 64.0).cos();
        assert!((width - expected).abs() < 1e-6, "width {width} vs expected {expected}");
    }

    #[test]
    fn gem_measurements_override_carat() {
        let g = parse_gem("[[gems]]
carat = 99.0
measurements_mm = [6.50, 6.40, 4.01]
center = [0,0,0]
");
        let h = build_gem(&g).unwrap();
        let bb = h.bounding_box().unwrap();
        let width = bb.max.x - bb.min.x;
        // minor axis W = 6.40 sets the radius; L/W = 1.016 < 2% -> round
        let expected = 6.40 * 0.001 / (std::f32::consts::PI / 64.0).cos();
        assert!((width - expected).abs() < 1e-6, "width {width} vs expected {expected}");
    }

    #[test]
    fn gem_requires_a_size_source() {
        let g = parse_gem("[[gems]]
center = [0,0,0]
");
        assert!(build_gem(&g).is_err());
    }

    #[test]
    fn gem_oval_measurements_set_ratio_and_radius() {
        // IGI LG625469749-style: 8.99 x 6.42 x 3.97 mm oval
        let g = parse_gem("[[gems]]
measurements_mm = [8.99, 6.42, 3.97]
table_pct = 58.0
center = [0,0,0]
");
        let h = build_gem(&g).unwrap();
        let bb = h.bounding_box().unwrap();
        let wx = bb.max.x - bb.min.x;
        let wz = bb.max.z - bb.min.z;
        let circ = (std::f32::consts::PI / 64.0).cos();   // ovals auto-use 64 girdle facets
        // semi-minor r = 6.42/2 mm -> z width = 6.42*0.001/circ; x stretched by 8.99/6.42
        assert!((wz - 6.42 * 0.001 / circ).abs() < 1e-6, "wz {wz}");
        assert!((wx / wz - 8.99 / 6.42).abs() < 1e-4, "ratio {} vs {}", wx / wz, 8.99 / 6.42);
    }

    #[test]
    fn gem_igi_percentages_convert_to_angles() {
        // 16% crown / 41% pavilion of the 6.42 mm minor axis, table 58%:
        // crown_h = 1.0272 mm over run (r - table_r) = 1.3482 mm -> 37.3 deg
        // pavilion_h = 2.6322 mm over r = 3.21 mm -> 39.35 deg
        let g = parse_gem("[[gems]]
measurements_mm = [8.99, 6.42, 3.97]
table_pct = 58.0
crown_pct = 16.0
pavilion_pct = 41.0
center = [0,0,0]
");
        let r_mm = 6.42 / 2.0f32;
        let table_r = 0.58 * r_mm;
        let exp_crown = (0.16 * 6.42 / (r_mm - table_r)).atan().to_degrees();
        let exp_pav   = (0.41 * 6.42 / r_mm).atan().to_degrees();
        // build_gem doesn't expose params; rebuild the same math here and check
        // the constructed diamond's bbox height matches girdle + crown_h + pavilion_h
        // (default girdle_pct = 2% of the 6.42 mm minor-axis diameter).
        let h = build_gem(&g).unwrap();
        let bb = h.bounding_box().unwrap();
        let h_mm = (bb.max.y - bb.min.y) / 0.001;
        let exp_h = 0.02 * 6.42 + 0.16 * 6.42 + 0.41 * 6.42;
        assert!((h_mm - exp_h).abs() < 0.02, "height {h_mm} mm vs expected {exp_h} mm");
        assert!((exp_crown - 37.3).abs() < 0.2 && (exp_pav - 39.35).abs() < 0.2,
                "angles {exp_crown} / {exp_pav}");
    }

    #[test]
    fn gem_defaults_to_tolkowsky_cut() {
        let g = parse_gem("[[gems]]
carat = 0.5
center = [0,0,0]
");
        assert!((g.table_pct - 53.0).abs() < 1e-6);
        assert!((g.crown_angle - 34.5).abs() < 1e-6);
        assert!((g.pavilion_angle - 40.75).abs() < 1e-6);
    }

    #[test]
    fn gem_material_presets_have_distinct_ior_and_absorption() {
        let d = gem_preset("diamond").unwrap();
        let s = gem_preset("sapphire").unwrap();
        let r = gem_preset("ruby").unwrap();
        let e = gem_preset("emerald").unwrap();
        assert!((d.0 - 2.351).abs() < 1e-6 && d.2.length_squared() == 0.0);
        // Diamond dispersion must be physical: nF - nC ~= 0.044, not 0.011.
        let nf = crate::spectrum::cauchy_ior(486.1, d.0, d.1);
        let nc = crate::spectrum::cauchy_ior(656.3, d.0, d.1);
        assert!((nf - nc - 0.044).abs() < 0.002, "diamond nF-nC = {:.4}", nf - nc);
        assert!((s.0 - 1.741).abs() < 1e-6 && (e.0 - 1.556).abs() < 1e-6);
        assert!(s.2.x > 100.0 && s.2.z < 100.0, "sapphire: absorb red, transmit blue");
        assert!(r.2.y > 100.0 && r.2.x < 100.0, "ruby: absorb green, transmit red");
        assert!(e.2.y < 100.0 && e.2.x > 100.0 && e.2.z > 100.0, "emerald: transmit green only");
        assert!(gem_preset("topaz").is_err());
    }

    #[test]
    fn gem_step_cut_uses_measurements_as_rectangle() {
        let g = parse_gem("[[gems]]
measurements_mm = [9.0, 6.0, 3.9]
cut = \"step\"
material = \"emerald\"
center = [0,0,0]
");
        let h = build_gem(&g).unwrap();
        let bb = h.bounding_box().unwrap();
        assert!((bb.max.x - bb.min.x - 0.009).abs() < 1e-6, "length 9 mm -> 0.009 units");
        assert!((bb.max.z - bb.min.z - 0.006).abs() < 1e-6, "width 6 mm -> 0.006 units");
    }

    #[test]
    fn gem_princess_cut_is_square() {
        let g = parse_gem("[[gems]]
measurements_mm = [7.0, 7.0, 4.2]
cut = \"princess\"
material = \"sapphire\"
center = [0,0,0]
");
        let h = build_gem(&g).unwrap();
        let bb = h.bounding_box().unwrap();
        assert!((bb.max.x - bb.min.x - 0.007).abs() < 1e-6, "square side 7 mm");
        assert!((bb.max.z - bb.min.z - 0.007).abs() < 1e-6, "square side 7 mm");
    }

    #[test]
    fn gem_princess_with_chevrons_builds() {
        let g = parse_gem("[[gems]]
measurements_mm = [7.0, 7.0, 4.2]
cut = \"princess\"
chevrons = 2
center = [0,0,0]
");
        let h = build_gem(&g).unwrap();
        let bb = h.bounding_box().unwrap();
        assert!((bb.max.x - bb.min.x - 0.007).abs() < 1e-6);
    }

    #[test]
    fn gem_trillion_and_marquise_build() {
        let g = parse_gem("[[gems]]
measurements_mm = [7.0, 7.0, 4.2]
cut = \"trillion\"
center = [0,0,0]
");
        let h = build_gem(&g).unwrap();
        let bb = h.bounding_box().unwrap();
        // triangle vertices (0, b), (+-0.866 a, -0.5 b), a = b = 3.5 mm * 0.001
        let a = 0.0035f32;
        assert!((bb.max.x - bb.min.x - 2.0 * 0.866 * a).abs() < 1e-5, "w {}", bb.max.x - bb.min.x);
        assert!((bb.max.z - bb.min.z - 1.5 * a).abs() < 1e-5, "d {}", bb.max.z - bb.min.z);

        let g = parse_gem("[[gems]]
measurements_mm = [10.0, 4.0, 3.0]
cut = \"marquise\"
center = [0,0,0]
");
        let h = build_gem(&g).unwrap();
        let bb = h.bounding_box().unwrap();
        assert!((bb.max.x - bb.min.x - 0.010).abs() < 1e-6, "length 10 mm");
        assert!((bb.max.z - bb.min.z - 0.004).abs() < 1e-6, "width 4 mm");
    }

    #[test]
    fn gem_unknown_cut_or_material_errors() {
        let g = parse_gem("[[gems]]
carat = 1.0
cut = \"heart\"
center = [0,0,0]
");
        assert!(build_gem(&g).err().map(|e| e.contains("cut")).unwrap_or(false));
        let g = parse_gem("[[gems]]
carat = 1.0
material = \"topaz\"
center = [0,0,0]
");
        assert!(build_gem(&g).err().map(|e| e.contains("material")).unwrap_or(false));
    }
}


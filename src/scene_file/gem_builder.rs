//! Gem translation: [[gems]] config -> engine hittable. Owns the report-
//! derived geometry (round brilliants, step-family cuts), the gem material
//! presets (Cauchy/absorption), cut validation, and the deterministic
//! rest_on seating math.

use std::sync::Arc;
use super::config::*;
use super::{col, p3, v3};
use crate::diamond::{Diamond, DiamondParams};
use crate::hittable::{Hittable, Material};
use crate::material::{Lambertian, SpectralDielectric};
use crate::step_cut::{StepCut, StepCutParams, StepOutline};
use crate::texture::Texture;
use crate::transform::{Rotate, UniformScale, Translate};
use crate::vec3::Color;

/// Map a `girdle_finish` TOML string to the enum; errors on unknown values.
pub(crate) fn parse_girdle_finish(s: Option<&str>, what: &str) -> Result<crate::diamond::GirdleFinish, String> {
    Ok(match s.map(str::to_lowercase).as_deref() {
        None | Some("")              => crate::diamond::GirdleFinish::Uniform,
        Some("faceted")             => crate::diamond::GirdleFinish::Faceted,
        Some("polished") | Some("bruted") => crate::diamond::GirdleFinish::Polished,
        Some(other) => return Err(format!("{what}: girdle_finish must be faceted|polished|bruted, got '{other}'")),
    })
}

/// Resolve an asset path from a scene file: a relative path that exists next


/// Material presets for `[[gems]]`: `(cauchy_b, cauchy_c, absorption)`.
/// Cauchy B/C in µm² (see [`crate::spectrum::cauchy_ior`]); the absorption is a
/// Beer-Lambert sigma per scene unit at the calibration scale_mm = 0.001 (mm -> m,
/// a 6.5 mm stone spans ~0.0065 units), added on top of the color_grade tint.
/// [`gem_absorption`] rescales it to the gem's actual scale_mm.
pub(crate) fn gem_preset(name: &str) -> Result<(f32, f32, Color), String> {

    match name {
        // Diamond: nD = 2.417, nF-nC ~= 0.044 (textbook dispersion — the old
        // C = 0.00585 gave only 0.011, so refracted light barely separated: no fire).
        "diamond"  => Ok((2.351, 0.0230, Color::new(0.0, 0.0, 0.0))),
        // Corundum (sapphire / ruby): nD 1.768, dispersion ~ 0.018.  Blue
        // sapphire absorbs red+yellow (Cr3+/Fe-Ti charge transfer); ruby
        // absorbs green+violet (Cr3+).
        "sapphire" => Ok((1.741, 0.0094, Color::new(650.0, 320.0, 25.0))),
        "ruby"     => Ok((1.741, 0.0094, Color::new(25.0, 550.0, 450.0))),
        // Beryl (emerald): nD 1.577, dispersion ~ 0.014; Cr3+ absorbs red+violet.
        "emerald"  => Ok((1.556, 0.0073, Color::new(480.0, 25.0, 380.0))),
        other => Err(format!(
            "unknown gem material '{other}' (expected diamond, sapphire, ruby or emerald)")),
    }
}

/// Map a `step_cut` shape's `outline` string to a [`StepOutline`].
pub(crate) fn step_outline_name(name: &str, corner_pct: f32, corner_segs: u32, oval_segs: u32, pear: bool,
                     points: Option<Vec<[f32; 2]>>) -> Result<StepOutline, String>
{
    Ok(match name {
        "rect"         => StepOutline::Rect { corner_pct },
        "rounded_rect" => StepOutline::RoundedRect { corner_pct, segs: corner_segs },
        "triangle"     => StepOutline::Triangle,
        "hexagon"      => StepOutline::Hexagon,
        "marquise"     => StepOutline::PointedOval { segs: oval_segs, pear: false },
        "pear"         => StepOutline::PointedOval { segs: oval_segs, pear },
        "polygon"      => StepOutline::Polygon(points.ok_or("outline = \"polygon\" requires `points`")?),
        other => return Err(format!(
            "unknown step_cut outline '{other}' (expected rect, rounded_rect, triangle, hexagon, marquise, pear, polygon)")),
    })
}

/// Total Beer-Lambert absorption for a gem: material-preset body colour + D..Z
/// grade tint, both calibrated for scale_mm = 0.001 and rescaled by 0.001/scale_mm
/// so the body colour is independent of the scene's mm->unit scale (a 5 mm stone
/// normalized to 1 scene unit must not go black), plus any explicit `absorption`
/// override, which is per scene unit and NOT rescaled.
pub(crate) fn gem_absorption(g: &GemConfig, preset_abs: Color) -> Color {
    // Colour grade D..Z -> faint yellow-brown body tint (heuristic Beer-Lambert).
    let sigma = match g.color_grade.trim().to_uppercase().chars().next() {
        Some('D') | Some('E') | Some('F') => 0.0,
        Some('G') => 50.0,
        Some('H') => 80.0,
        Some('I') => 120.0,
        Some('J') => 170.0,
        Some('K') => 230.0,
        Some('L') | Some('M') => 300.0,
        _         => 400.0,
    };
    let grade_tint = Color::new(1.0, 0.75, 0.35) * sigma;
    let unit_fix = 0.001 / g.scale_mm;
    (preset_abs + grade_tint) * unit_fix + g.absorption.map(col).unwrap_or_default()
}

/// Named cut presets for `[[gems]] cut = "..."` (other than "brilliant"):

/// (outline, culet_pct, crown_steps, pavilion_steps, step_spread, default chevrons).
fn step_cut_preset(cut: &str, g: &GemConfig, crown_angle: f32, pavilion_angle: f32)
    -> Result<StepCutParams, String>
{
    use StepOutline::*;
    let ch = g.chevrons;
    let (outline, culet_pct, crown_steps, pavilion_steps, step_spread, chev) = match cut {
        "step"     => (Rect { corner_pct: 12.0 }, 8.0, 3, 3, 0.25, ch.unwrap_or(0)),
        "princess" => (Rect { corner_pct: 0.0 },  0.0, 4, 4, 0.15, ch.unwrap_or(3)),
        "asscher"  => (Rect { corner_pct: 22.0 }, 8.0, 3, 3, 0.20, ch.unwrap_or(0)),
        "radiant"  => (Rect { corner_pct: 12.0 }, 0.0, 4, 4, 0.15, ch.unwrap_or(2)),
        "baguette" => (Rect { corner_pct: 4.0 },  8.0, 2, 2, 0.10, ch.unwrap_or(0)),
        "cushion"  => (RoundedRect { corner_pct: 30.0, segs: 4 }, 8.0, 3, 3, 0.15, ch.unwrap_or(0)),
        "trillion" => (Triangle,                  0.0, 4, 4, 0.15, ch.unwrap_or(2)),
        "marquise" => (PointedOval { segs: 24, pear: false }, 0.0, 4, 4, 0.15, ch.unwrap_or(2)),
        "pear"     => (PointedOval { segs: 24, pear: true },  0.0, 4, 4, 0.15, ch.unwrap_or(2)),
        other => return Err(format!(
            "unknown gem cut '{other}' (expected brilliant, step, princess, asscher, radiant, baguette, cushion, trillion, marquise or pear)")),
    };
    Ok(StepCutParams {
        table_pct: g.table_pct, crown_angle, pavilion_angle,
        outline, culet_pct, crown_steps, pavilion_steps, step_spread, chevrons: chev,
        girdle_pct: g.girdle_pct.unwrap_or(2.0),
        polish:     g.polish,
    })
}

/// Build an analytic gem from a grading report's key fields: a round/oval
/// brilliant `Diamond` (cut = "brilliant", default) or a step-family `StepCut`
/// (cut = "step"/"princess"/"asscher"/"radiant"/"baguette"/"cushion"/
/// "trillion"/"marquise"/"pear"), with a preset or overridden
/// `SpectralDielectric`.
/// Reject NaN/inf and out-of-range gem parameters early: a NaN plane would
/// otherwise produce phantom hits at t = infinity during BVH traversal.
pub(crate) fn validate_diamond_params(radius: f32, table_pct: f32, crown_angle: f32, pavilion_angle: f32, girdle_pct: f32, what: &str) -> Result<(), String> {
    if !(radius > 0.0 && radius.is_finite()) {
        return Err(format!("{what}: radius must be positive and finite, got {radius}"));
    }
    if !(table_pct > 0.0 && table_pct < 100.0) {
        return Err(format!("{what}: table_pct must be in (0, 100), got {table_pct}"));
    }
    if !(crown_angle.is_finite() && crown_angle > 0.0 && crown_angle < 90.0) {
        return Err(format!("{what}: crown angle must be in (0, 90) deg, got {crown_angle}"));
    }
    if !(pavilion_angle.is_finite() && pavilion_angle > 0.0 && pavilion_angle < 90.0) {
        return Err(format!("{what}: pavilion angle must be in (0, 90) deg, got {pavilion_angle}"));
    }
    if !(girdle_pct.is_finite() && girdle_pct >= 0.0 && girdle_pct < 100.0) {
        return Err(format!("{what}: girdle_pct must be in [0, 100), got {girdle_pct}"));
    }
    Ok(())
}

pub(crate) fn build_gem(g: &GemConfig) -> Result<Arc<dyn Hittable>, String> {
    // Size: explicit measurements win, else carat weight.  With measurements,
    // the minor axis W sets the radius and L/W the oval ratio (round if ~equal).
    let (w_mm, oval_ratio) = if let Some(m) = g.measurements_mm {
        if m[0] <= 0.0 || m[1] <= 0.0 { return Err("measurements_mm must be positive".into()); }
        let (l, w) = if m[0] >= m[1] { (m[0], m[1]) } else { (m[1], m[0]) };
        let ratio = if (l - w) / w > 0.02 { l / w } else { 1.0 };
        (w, ratio)
    } else if let Some(ct) = g.carat {
        if ct <= 0.0 { return Err("carat must be positive".into()); }
        ((ct / 0.00355).cbrt(), 1.0)   // round brilliant: ct ~= 0.00355 * d_mm^3
    } else {
        return Err("provide either carat or measurements_mm".into());
    };
    if g.scale_mm <= 0.0 { return Err("scale_mm must be positive".into()); }
    let radius = 0.5 * w_mm * g.scale_mm;

    if !(g.table_pct > 0.0 && g.table_pct < 100.0) {
        return Err(format!("gem '{}': table_pct must be in (0, 100), got {}", g.report, g.table_pct));
    }
    let girdle_pct_val = g.girdle_pct.unwrap_or(2.0);
    if !(girdle_pct_val.is_finite() && girdle_pct_val >= 0.0 && girdle_pct_val < 100.0) {
        return Err(format!("gem '{}': girdle_pct must be in [0, 100), got {}", g.report, girdle_pct_val));
    }

    // IGI-style crown/pavilion percentages are fractions of the MINOR axis;
    // convert to facet angles via the (round-space) facet geometry.
    let table_r = (g.table_pct / 100.0) * radius;
    let crown_angle = match g.crown_pct {
        Some(p) => (p / 100.0 * w_mm * g.scale_mm / (radius - table_r)).atan().to_degrees(),
        None    => g.crown_angle,
    };
    let pavilion_angle = match g.pavilion_pct {
        Some(p) => (p / 100.0 * w_mm * g.scale_mm / radius).atan().to_degrees(),
        None    => g.pavilion_angle,
    };
    validate_diamond_params(radius, g.table_pct, crown_angle, pavilion_angle, girdle_pct_val, &format!("gem '{}'", g.report))?;

    let finish = parse_girdle_finish(g.girdle_finish.as_deref(), &format!("gem '{}'", g.report))?;
    // Facet count n drives the crown/pavilion planes; the girdle band outline is
    // handled inside Diamond::new (n-gon for Faceted, smooth 64-gon shell otherwise).
    let facets = g.girdle_facets.unwrap_or(if oval_ratio > 1.05 { 64 } else { 16 });

    let params = DiamondParams {
        table_pct:      g.table_pct,
        crown_angle,
        pavilion_angle,
        oval_ratio,
        girdle_facets:  facets,
        girdle_finish:  finish,
        girdle_pct:     g.girdle_pct.unwrap_or(2.0),
        polish:         g.polish,
    };

    // Cross-check the reported total depth against the facet heights (warning
    // only; the reported depth includes the girdle band, which we now model).
    if let Some(depth) = g.depth_pct {
        let crown_h    = (radius - table_r) * crown_angle.to_radians().tan();
        let pavilion_h = radius * pavilion_angle.to_radians().tan();
        let girdle_h   = g.girdle_pct.unwrap_or(2.0) / 100.0 * 2.0 * radius;
        let calc = (girdle_h + crown_h + pavilion_h) / (2.0 * radius) * 100.0;

        if (calc - depth).abs() > 6.0 {
            eprintln!("warning: gem '{}': reported depth {depth}% but proportions give {calc:.1}% (girdle included)",
                      g.report);
        }
    }

    // Debug materials for geometry checks: `material = "checker"` renders the gem
    // as an opaque fine 3-D checkerboard (facet layout / normals at a glance),
    // `"opaque"` as plain matte grey. Both ignore cauchy/absorption.
    let mat_name = g.material.as_deref().unwrap_or("diamond");
    let mat: Arc<dyn Material> = match mat_name {
        "checker" => Arc::new(Lambertian { texture: Texture::Checker {
            scale: 12.0, even: Color::new(0.9, 0.9, 0.9), odd: Color::new(0.05, 0.05, 0.05) } }),
        "opaque"  => Arc::new(Lambertian { texture: Texture::from(Color::new(0.8, 0.8, 0.8)) }),
        _ => {
            let (mut cauchy_b, mut cauchy_c, preset_abs) = gem_preset(mat_name)?;
            if let Some(v) = g.cauchy_b { cauchy_b = v; }
            if let Some(v) = g.cauchy_c { cauchy_c = v; }
            let absorption = gem_absorption(g, preset_abs);
            Arc::new(SpectralDielectric { cauchy_b, cauchy_c, absorption })
        }
    };

    let cut = g.cut.as_deref().unwrap_or("brilliant");

    // Placement: rotation pivots on the gem's own center.  `rest_on` picks a
    // canonical pose and computes center.y so the stone rests on y = 0 —
    // deterministic, no physics.
    let mut center = p3(g.center);
    let mut angles = g.rotate.unwrap_or([0.0, 0.0, 0.0]);
    if let Some(a) = g.rotate_y { angles[1] += a; }
    if let Some(a) = g.spin     { angles[1] += a; }
    if let Some(rest) = g.rest_on.as_deref() {
        let crown_h    = (radius - table_r) * crown_angle.to_radians().tan();
        let pavilion_h = radius * pavilion_angle.to_radians().tan();
        let girdle_h   = g.girdle_pct.unwrap_or(2.0) / 100.0 * 2.0 * radius;
        // Distance from the girdle centre down to the contact point/plane.
        let pav_rad = pavilion_angle.to_radians();
        let (tilt, support) = match rest {
            "culet"  => (0.0,   pavilion_h + 0.5 * girdle_h),
            "table"  => (180.0, crown_h + 0.5 * girdle_h),
            // Lie one pavilion facet flat on the surface.  Pavilion facet
            // normals point down-outward, theta_p away from straight down, so
            // the tilt is +pavilion_angle (NOT 180 - theta_p, which would lay a
            // crown facet down).  Support = exact lowest-facet depth from the
            // plane list (analytic fallback for step cuts).
            "pavilion" => {
                let tilt = pavilion_angle;
                let support = if cut == "brilliant" {
                    Diamond::new(center, radius, params.clone(), mat.clone())
                        .support_below_center(tilt.to_radians())
                } else {
                    radius * pav_rad.sin() + 0.5 * girdle_h * pav_rad.cos()
                };
                (tilt, support)
            }
            "girdle" => (90.0,  radius),
            other => return Err(format!(
                "gem '{}': rest_on must be \"culet\", \"table\", \"pavilion\" or \"girdle\" (got '{other}')", g.report)),
        };
        angles[0] += tilt;
        center.y += support;   // center.y input = resting-surface height + gap
    }

    // Cut style: brilliant (round/oval) or a step-family preset.
    let mut hittable: Arc<dyn Hittable> = match cut {
        "brilliant" =>
            Arc::new(Diamond::new(center, radius, params, mat)),
        other => {
            let sp = step_cut_preset(other, g, crown_angle, pavilion_angle)?;
            let cut_obj = StepCut::new(center, radius * oval_ratio, radius, sp, mat)
                .map_err(|e| format!("gem '{}': {e}", g.report))?;
            Arc::new(cut_obj)
        }
    };
    if let Some(s) = g.scale { hittable = Arc::new(UniformScale::new(hittable, s)); }
    if angles != [0.0, 0.0, 0.0] { hittable = Rotate::euler_about(hittable, center, angles); }
    if let Some(t) = g.translate { hittable = Arc::new(Translate::new(hittable, v3(t))); }
    Ok(hittable)
}


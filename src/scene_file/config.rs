//! TOML schema for scene files: every serde(Deserialize) config type and
//! its default-value functions. Pure schema -- no engine imports.
//!
//! A scene TOML declares [camera], [background], [[objects]], [[lights]],
//! [[gems]], [caustics] and [animation]; the builders in build.rs and
//! gem_builder.rs translate this into engine objects.

use serde::Deserialize;

// ── Serde types ───────────────────────────────────────────────────────────────

#[derive(Deserialize)]
pub struct SceneFile {
    #[serde(default = "default_name")]
    pub name:        String,
    pub camera:      CameraConfig,
    pub background:  BackgroundConfig,
    #[serde(default)]
    pub objects:     Vec<ObjectConfig>,
    #[serde(default)]
    pub lights:      Vec<LightConfig>,
    /// Gemstones described by the key fields of a grading report (IGI/GIA).
    #[serde(default)]
    pub gems:        Vec<GemConfig>,
    pub caustics:    Option<CausticsConfig>,
    #[serde(default = "default_max_samples")]
    pub max_samples: u32,
    pub animation:   Option<AnimationConfig>,
}

fn default_name()        -> String { "Custom Scene".to_string() }
fn default_max_samples() -> u32    { 2000 }

#[derive(Deserialize)]
pub struct AnimationConfig {
    pub fps:      f32,
    pub duration: f32,
    /// Keyframe-based path — Catmull-Rom spline through each control point.
    #[serde(default)]
    pub keyframes: Vec<KeyframeConfig>,
    /// True circular orbit — camera travels on a perfect circle in the XZ-plane.
    /// Takes precedence over `keyframes` when both are present.
    pub orbit: Option<OrbitConfig>,

}

#[derive(Deserialize)]
pub struct OrbitConfig {
    /// World-space center of the orbit circle (only XZ used; Y is set by `height`).
    pub center:      [f32; 3],
    /// Orbit radius in scene units.
    pub radius:      f32,
    /// World-space Y position of the camera throughout the orbit.
    pub height:      f32,
    /// Fixed look-at point (can differ from `center`).
    pub look_at:     [f32; 3],
    /// Starting angle in degrees; 0° = +Z from center (clockwise when viewed from above).
    #[serde(default)]
    pub start_angle: f32,
    /// Ending angle in degrees; 360° = full orbit back to start.
    #[serde(default = "default_end_angle")]
    pub end_angle:   f32,
    /// Overrides the scene camera vfov for the orbit.
    pub vfov:        Option<f32>,
    /// Overrides the scene camera aperture for the orbit.
    pub aperture:    Option<f32>,
    /// Fixed focus distance; defaults to camera→look_at distance if omitted.
    pub focus_dist:  Option<f32>,
}

fn default_end_angle() -> f32 { 360.0 }

#[derive(Deserialize)]
pub struct KeyframeConfig {
    pub time:       f32,
    pub look_from:  [f32; 3],
    pub look_at:    [f32; 3],
    /// Overrides the scene camera vfov for this keyframe.
    pub vfov:       Option<f32>,
    /// Overrides the scene camera aperture for this keyframe.
    pub aperture:   Option<f32>,
    /// Overrides the scene camera focus distance; defaults to look_from→look_at distance.
    pub focus_dist: Option<f32>,
}

#[derive(Deserialize)]
pub struct CameraConfig {
    pub look_from:  [f32; 3],
    pub look_at:    [f32; 3],
    #[serde(default = "default_vfov")]
    pub vfov:       f32,
    #[serde(default)]
    pub aperture:   f32,
    /// If omitted, computed as the distance from look_from to look_at.
    pub focus_dist: Option<f32>,
    #[serde(default = "default_move_speed")]
    pub move_speed: f32,
    /// Aperture blade count for polygonal bokeh (0 = circular, 5/6/8 = typical lenses).
    #[serde(default)]
    pub aperture_blades: u32,
}

fn default_vfov()       -> f32 { 40.0 }
fn default_move_speed() -> f32 { 0.5  }

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BackgroundConfig {
    /// Preetham atmospheric sky with a physical sun.
    Physical {
        /// Degrees clockwise from +Z axis when viewed from above.
        #[serde(default)]
        sun_azimuth:   f32,
        /// Degrees above the horizon (0 = horizon, 90 = zenith).
        #[serde(default = "default_sun_elevation")]
        sun_elevation: f32,
        /// Atmospheric turbidity T (1.7 = min valid, 2 = very clear, 3 = clear, 5 = light haze, 10 = heavy haze).
        #[serde(default = "default_turbidity")]
        turbidity:     f32,
    },
    /// Uniform colour background.
    Solid { color: [f32; 3] },
    /// Equirectangular HDR environment map (.hdr RGBE or .exr).
    EnvMap {
        path: String,
        /// Yaw-rotate the map (degrees) to place its key light where wanted.
        #[serde(default)]
        rotate_y: Option<f32>,
        /// Optional visible backdrop for miss rays; the env map still provides
        /// all lighting (NEE + indirect + photons), e.g. a white seamless:
        /// visible = { type = "solid", color = [1.0, 1.0, 1.0] }
        #[serde(default)]
        visible: Option<VisibleBg>,
    },
}

/// Visible backdrop used with `env_map` backgrounds (lighting stays on the env).
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VisibleBg {
    Solid { color: [f32; 3] },
    /// Vertical sweep backdrop: `bottom` at nadir, `top` at zenith.
    Gradient { top: [f32; 3], bottom: [f32; 3] },
}

fn default_sun_elevation() -> f32 { 30.0 }
fn default_turbidity()     -> f32 {  3.0 }

#[derive(Deserialize)]
pub struct ObjectConfig {
    pub shape:    ShapeConfig,
    /// Required for surface shapes; omit (or leave out entirely) for volume shapes.
    #[serde(default)]
    pub material: Option<MaterialConfig>,
    /// Uniform scale applied before rotation and translation (e.g. 0.01 converts cm → m).
    #[serde(default)]
    pub scale:     Option<f32>,
    /// Rotation around the world Y axis in degrees, applied after scale.
    #[serde(default)]
    pub rotate_y:  Option<f32>,
    /// Euler rotation in degrees [rx, ry, rz] (fwd = Ry*Rx*Rz, Rz first), applied
    /// after scale and before translate, about the object's local origin.
    /// Adds to `rotate_y` (both may be set).
    #[serde(default)]
    pub rotate:    Option<[f32; 3]>,
    /// Static spin in degrees around the local Y axis — shorthand for
    /// rotate = [0, spin, 0].  STATIC placement, not an animation: stills
    /// render crisp at this angle.
    #[serde(default)]
    pub spin:      Option<f32>,
    /// World-space translation applied last (after scale and rotation).
    #[serde(default)]
    pub translate: Option<[f32; 3]>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ShapeConfig {
    Sphere        { center: [f32; 3], radius: f32 },
    Quad          { corner: [f32; 3], u: [f32; 3], v: [f32; 3] },
    Box           { p_min:  [f32; 3], p_max: [f32; 3] },
    Cylinder      { center: [f32; 3], radius: f32, height: f32 },
    Cone          { center: [f32; 3], radius: f32, height: f32 },
    Disk          { center: [f32; 3], normal: [f32; 3], radius: f32 },
    /// Round brilliant diamond as an analytic convex polyhedron.
    /// Proportions default to the Tolkowsky ideal cut when omitted.
    Diamond {
        center:   [f32; 3],
        radius:   f32,
        #[serde(default = "default_table_pct")]
        table_pct:      f32,
        #[serde(default = "default_crown_angle")]
        crown_angle:    f32,
        #[serde(default = "default_pavilion_angle")]
        pavilion_angle: f32,
        /// Girdle stretch along X (length/width); 1.0 = round.  radius = semi-minor axis.
        #[serde(default = "default_oval_ratio")]
        oval_ratio:     f32,
        /// Total girdle segments (even). 16 = classic round brilliant; ovals
        /// want 64+ so the stretched outline reads as a true ellipse.
        #[serde(default = "default_girdle_facets")]
        girdle_facets:  u32,
        /// Girdle band thickness as % of the girdle diameter (0 = knife edge).
        #[serde(default = "default_girdle_pct")]
        girdle_pct:     f32,
        #[serde(default = "default_polish")]
        polish:         f32,
        /// Girdle condition: "faceted" (wavy/alveola band), "polished"/"bruted" (smooth).
        #[serde(default)]
        girdle_finish: Option<String>,
    },
    /// Step-family cut (emerald/princess/cushion/trillion/marquise/...) as an
    /// analytic convex polyhedron: polygon girdle outline, stepped crown and
    /// pavilion, flat table/culet.
    StepCut {
        center:   [f32; 3],
        /// Full length along X and width along Z (scene units).
        length:   f32,
        width:    f32,
        #[serde(default = "default_table_pct")]
        table_pct:      f32,
        #[serde(default = "default_crown_angle")]
        crown_angle:    f32,
        #[serde(default = "default_pavilion_angle")]
        pavilion_angle: f32,
        /// Girdle outline: "rect" (default), "rounded_rect" (cushion),
        /// "triangle" (trillion), "hexagon", "marquise", "pear", or
        /// "polygon" (requires `points`).
        #[serde(default)]
        outline:        Option<String>,
        /// Explicit outline vertices for outline = "polygon" (XZ, relative
        /// to `center`).
        #[serde(default)]
        points:         Option<Vec<[f32; 2]>>,
        /// Corner chamfer as % of the smaller semi-axis (rect outlines).
        #[serde(default = "default_corner_pct")]
        corner_pct:     f32,
        /// Arc segments per corner (rounded_rect).
        #[serde(default = "default_corner_segs")]
        corner_segs:    u32,
        /// Outline segments for marquise/pear ovals.
        #[serde(default = "default_oval_segs")]
        oval_segs:      u32,
        /// Round one end and point the other (marquise/pear).
        #[serde(default)]
        pear:           bool,
        #[serde(default = "default_steps")]
        crown_steps:    u32,
        #[serde(default = "default_steps")]
        pavilion_steps: u32,
        /// Culet flat as % of the width (0 = pointed culet).
        #[serde(default = "default_culet_pct")]
        culet_pct:      f32,
        /// Angle spread between girdle and table rows (0 = single slope).
        #[serde(default = "default_step_spread")]
        step_spread:    f32,
        /// Diagonal chevron rows per outline vertex (0 = none).
        #[serde(default)]
        chevrons:       u32,
        /// Girdle band thickness as % of the width (0 = knife edge).
        #[serde(default = "default_girdle_pct")]
        girdle_pct:     f32,
        #[serde(default = "default_polish")]
        polish:         f32,
    },
    InfinitePlane {
        point:  [f32; 3],
        normal: [f32; 3],
        #[serde(default)]
        wave_amplitude: f32,
        #[serde(default = "default_wave_scale")]
        wave_scale: f32,
    },
    /// OBJ mesh file — path relative to the working directory.
    /// Material is applied to all triangles.
    Mesh { path: String },
    // ── Volume shapes — `material` field is ignored; color+density are inline ──
    /// Uniform-density participating medium enclosed in a sphere.
    /// `g`: Henyey-Greenstein asymmetry (0 = isotropic, 0.85 = cloud droplets).
    ConstantVolumeSphere {
        center: [f32; 3], radius: f32, density: f32, color: [f32; 3],
        #[serde(default)] g: f32,
    },
    /// Uniform-density participating medium enclosed in an axis-aligned box.
    ConstantVolumeBox {
        p_min: [f32; 3], p_max: [f32; 3], density: f32, color: [f32; 3],
        #[serde(default)] g: f32,
    },
    /// Perlin-noise–driven heterogeneous medium enclosed in a sphere.
    /// `noise_scale` controls feature size (larger = smaller features).
    /// `threshold` [0, 1) clips the noise: 0 = full volume, 0.5 = patchy clouds.
    /// `g`: Henyey-Greenstein asymmetry (0 = isotropic, 0.85 = cloud droplets).
    NoiseVolumeSphere {
        center:  [f32; 3],
        radius:  f32,
        density: f32,
        color:   [f32; 3],
        #[serde(default = "default_noise_scale")]
        noise_scale: f32,
        #[serde(default)]
        threshold:   f32,
        #[serde(default)]
        g:           f32,
    },
    /// Perlin-noise–driven heterogeneous medium enclosed in an axis-aligned box.
    NoiseVolumeBox {
        p_min:   [f32; 3],
        p_max:   [f32; 3],
        density: f32,
        color:   [f32; 3],
        #[serde(default = "default_noise_scale")]
        noise_scale: f32,
        #[serde(default)]
        threshold:   f32,
        #[serde(default)]
        g:           f32,
    },
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MaterialConfig {
    Lambertian { color: [f32; 3] },
    /// Lambertian with a 3-D checker texture.  `scale` controls tile size in world units.
    Checker {
        even:  [f32; 3],
        odd:   [f32; 3],
        #[serde(default = "default_checker_scale")]
        scale: f32,
    },
    /// Lambertian with soft Perlin mottling between two colours (seamless
    /// studio-floor look).  `scale` = noise frequency per world unit.
    Noise {
        lo:    [f32; 3],
        hi:    [f32; 3],
        #[serde(default = "default_noise_tex_scale")]
        scale: f32,
    },

    /// Lambertian with an sRGB image texture (e.g. a world map), path relative to the cwd.
    Image { path: String },
    Metal {
        color: [f32; 3],
        #[serde(default)]
        fuzz:  f32,
    },
    Dielectric { ior: f32 },
    /// Dispersive glass — use for diamonds and other high-IOR materials.
    SpectralDielectric {
        ior: f32,
        /// Half-spread of IOR across R/G/B (0 = no dispersion).
        /// Diamond ≈ 0.04, glass ≈ 0.01.
        #[serde(default)]
        dispersion: f32,
        /// Beer-Lambert absorption coefficient per unit length (RGB, scene units).
        /// [0,0,0] = clear glass. Example: [0.05, 0.01, 0.0] gives amber tint.
        #[serde(default)]
        absorption: [f32; 3],
    },
    DiffuseLight { color: [f32; 3] },
    Pbr {
        albedo:    [f32; 3],
        #[serde(default)]
        metallic:  f32,
        #[serde(default = "default_roughness")]
        roughness: f32,
        #[serde(default)]
        anisotropy: f32,
        #[serde(default)]
        anisotropy_angle: f32,
        #[serde(default)]
        clearcoat: f32,
        #[serde(default = "default_clearcoat_roughness")]
        clearcoat_roughness: f32,
        #[serde(default)]
        film_thickness: f32,
        #[serde(default = "default_film_ior")]
        film_ior: f32,
        #[serde(default)]
        sheen: f32,
        #[serde(default = "default_sheen_tint")]
        sheen_tint: f32,
        #[serde(default)]
        emission: [f32; 3],
        #[serde(default)]
        emission_strength: f32,
    },
    /// PBR material driven by image texture maps.
    /// `albedo_path` is required; the others are optional (fall back to scalar defaults).
    /// Normal maps are not yet supported.
    TexturedPbr {
        albedo_path:    String,
        #[serde(default)]
        roughness_path: Option<String>,
        #[serde(default)]
        metallic_path:  Option<String>,
        #[serde(default)]
        ao_path:        Option<String>,
        #[serde(default)]
        normal_path:    Option<String>,
        #[serde(default = "default_roughness")]
        roughness:      f32,
        #[serde(default)]
        metallic:       f32,
    },
    /// Conductor Fresnel from J&C 1972 tabulated IOR data.
    SpectralMetal {
        /// "gold", "copper", or "silver"
        variant:   String,
        #[serde(default)]
        roughness: f32,
    },
    /// Subsurface scattering (jade, marble, skin): albedo tint, absorption sigma_a,
    /// boundary ior, density (scattering-coefficient scale) and HG asymmetry g.
    Sss {
        albedo:  [f32; 3],
        sigma_a: [f32; 3],
        ior:     f32,
        density: f32,
        g:       f32,
    },
    Pearl {
        #[serde(default = "default_pearl_color")]
        base_color:      [f32; 3],
        #[serde(default = "default_pearl_ior")]
        ior:             f32,
        #[serde(default = "default_film_thickness")]
        film_thickness:  f32,
        #[serde(default = "default_orient_strength")]
        orient_strength: f32,
        #[serde(default = "default_film_scale")]
        film_scale:      f32,
        #[serde(default = "default_luster_roughness")]
        luster_roughness: f32,
    },
}

fn default_roughness()          -> f32 { 0.5 }
fn default_clearcoat_roughness() -> f32 { 0.03 }
fn default_film_ior()           -> f32 { 1.5 }
fn default_pearl_color()        -> [f32; 3] { [0.98, 0.93, 0.88] }
fn default_pearl_ior()          -> f32 { 1.56 }
fn default_film_thickness()     -> f32 { 450.0 }
fn default_orient_strength()    -> f32 { 0.30 }
fn default_film_scale()         -> f32 { 3.0 }
fn default_luster_roughness()   -> f32 { 0.05 }
fn default_sheen_tint()         -> f32 { 0.5 }

/// A quad that emits light — added to both the world and the NEE light list.
#[derive(Deserialize)]
pub struct LightConfig {
    pub corner: [f32; 3],
    pub u:      [f32; 3],
    pub v:      [f32; 3],
    pub color:  [f32; 3],
    /// If set, the emitter is a blackbody at this temperature (K) with `intensity`
    /// (Planck spectrum, spectrally weighted); `color` is then ignored.
    #[serde(default)]
    pub temp_k:    Option<f32>,
    #[serde(default)]
    pub intensity: Option<f32>,
}

#[derive(Deserialize)]
pub struct CausticsConfig {
    #[serde(default = "default_true")]
    pub enabled:       bool,
    #[serde(default = "default_gather_radius")]
    pub gather_radius: f32,
    /// Photons to trace.  Increase for small or far-away objects where most
    /// photons miss the target (e.g. 5_000_000 for a small diamond).
    #[serde(default = "default_num_photons")]
    pub num_photons:   u32,
}

fn default_checker_scale() -> f32  { 1.0   }
fn default_noise_tex_scale() -> f32  { 3.0   }
fn default_num_photons()   -> u32  { 500_000 }
fn default_true()          -> bool { true  }
fn default_gather_radius() -> f32  { 0.15  }
fn default_wave_scale()    -> f32  { 1.0   }

fn default_gem_scale_mm()  -> f32  { 0.001 }  // mm -> metres
fn default_color_grade()   -> String { "D".to_string() }

/// A gemstone ingested from a grading report (IGI/GIA).  The size comes from
/// `measurements_mm` (L x W x depth, mm) when present, otherwise from `carat`
/// via the round-brilliant approximation ct ~= 0.00355 * d_mm^3.  The cut is
/// table_pct / crown_angle / pavilion_angle, exactly as reported.  The colour
/// grade maps to a faint yellow-brown body tint (heuristic Beer-Lambert).
/// `material` selects a gem preset (diamond/sapphire/ruby/emerald) and `cut`
/// selects "brilliant" (default) or "step" (rectangular emerald cut).
#[derive(Deserialize)]
pub struct GemConfig {
    /// Free-text provenance, e.g. the report number.
    #[serde(default)]
    pub report:          String,
    #[serde(default)]
    pub carat:           Option<f32>,
    /// [length, width, depth] in mm — overrides carat for the girdle diameter.
    #[serde(default)]
    pub measurements_mm: Option<[f32; 3]>,
    #[serde(default = "default_table_pct")]
    pub table_pct:       f32,
    #[serde(default = "default_crown_angle")]
    pub crown_angle:     f32,
    #[serde(default = "default_pavilion_angle")]
    pub pavilion_angle:  f32,
    /// IGI-style proportions diagram: crown height as % of the minor axis.
    /// When present, overrides crown_angle (converted via the facet geometry).
    #[serde(default)]
    pub crown_pct:       Option<f32>,
    /// IGI-style proportions diagram: pavilion depth as % of the minor axis.
    /// When present, overrides pavilion_angle.
    #[serde(default)]
    pub pavilion_pct:    Option<f32>,
    /// Reported total depth % — cross-checked against the angles (warning only).
    #[serde(default)]
    pub depth_pct:       Option<f32>,
    #[serde(default = "default_color_grade")]
    pub color_grade:     String,
    /// Gem material preset: "diamond" (default), "sapphire", "ruby" or "emerald".
    /// Debug: "checker" (opaque checkerboard) or "opaque" (matte grey) for geometry checks.
    /// Sets IOR/dispersion and a body-colour absorption (Beer-Lambert); the
    /// color_grade tint and explicit cauchy_b/cauchy_c/absorption add on top.
    #[serde(default)]
    pub material:        Option<String>,
    /// Cut style: "brilliant" (default; round/oval), "step" (rectangular
    /// emerald cut), "princess" (square brilliant + chevrons), "asscher",
    /// "radiant", "baguette", "cushion", "trillion", "marquise" or "pear".
    #[serde(default)]
    pub cut:             Option<String>,
    #[serde(default)]
    pub cauchy_b:        Option<f32>,
    #[serde(default)]
    pub cauchy_c:        Option<f32>,
    #[serde(default)]
    /// Extra Beer-Lambert sigma per SCENE UNIT (not rescaled by scale_mm), added
    /// on top of the preset + grade tint.
    pub absorption:      Option<[f32; 3]>,

    /// Diagonal chevron rows per corner for step/princess cuts
    /// (default 0 for "step", 3 for "princess").
    #[serde(default)]
    pub chevrons:        Option<u32>,
    /// Total girdle segments (even).  None = 16 for round, 64 for oval
    /// (ratio > 1.05) so the girdle outline is a smooth ellipse.
    #[serde(default)]
    pub girdle_facets:   Option<u32>,
    /// Girdle band thickness as a percentage of the girdle diameter/width
    /// (GIA-style: thin ~1.5%, medium ~3%, thick ~5%).  Default 2%; 0 = knife edge.
    pub girdle_pct:      Option<f32>,
    /// Per-facet micro-tilt in radians (polish marks); 0 = optical-perfect planes.
    #[serde(default = "default_polish")]
    pub polish:          f32,
    /// Girdle condition: "faceted" (distinct vertical facets on the band, the
    /// default look) or "polished"/"bruted" (smooth band, approximated by
    /// raising the outline to >= 64 facets).  Brilliant-family cuts only.
    #[serde(default)]
    pub girdle_finish:   Option<String>,
    /// Girdle centre in scene units.  When `rest_on` is set, the y component
    /// is treated as the resting-surface height (+ any air gap): the final
    /// center.y = surface + support height from the cut geometry.
    pub center:          [f32; 3],
    /// Deterministic resting pose: "culet" (culet point down), "table"
    /// (table facet down), "pavilion" (one pavilion facet flat down —
    /// side view) or "girdle" (on the girdle edge).  Sets the
    /// canonical tilt (added to `rotate[0]`) and adds the support height
    /// (from crown/pavilion/girdle geometry) to center.y so the lowest
    /// point touches the surface plane exactly — no physics.
    #[serde(default)]
    pub rest_on:         Option<String>,
    /// mm -> scene units applied to the size.
    #[serde(default = "default_gem_scale_mm")]
    pub scale_mm:        f32,
    /// Same SRT placement transforms as objects.  For gems the rotation pivot is
    /// the gem's own `center` — the stone turns/tilts in place, not around the
    /// world origin.
    #[serde(default)]
    pub scale:           Option<f32>,
    #[serde(default)]
    pub rotate_y:        Option<f32>,
    /// Full Euler rotation in degrees [rx, ry, rz] about the gem center.
    #[serde(default)]
    pub rotate:          Option<[f32; 3]>,
    /// Static spin in degrees around the gem's own vertical axis (shorthand for
    /// rotate = [0, spin, 0], pivot = center).  Static placement, not animation.
    #[serde(default)]
    pub spin:            Option<f32>,
    #[serde(default)]
    pub translate:       Option<[f32; 3]>,
}
fn default_noise_scale()   -> f32  { 1.0   }
fn default_table_pct()     -> f32  { 53.0  }
fn default_crown_angle()   -> f32  { 34.5  }
fn default_pavilion_angle()-> f32  { 40.75 }
fn default_oval_ratio()    -> f32  { 1.0   }
fn default_girdle_facets()  -> u32  { 16    }
fn default_girdle_pct()     -> f32  { 2.0   }
fn default_polish()         -> f32  { 0.02  }
fn default_corner_pct()     -> f32  { 12.0  }
fn default_corner_segs()    -> u32  { 4     }
fn default_oval_segs()      -> u32  { 24    }
fn default_steps()          -> u32  { 3     }
fn default_culet_pct()      -> f32  { 8.0   }
fn default_step_spread()    -> f32  { 0.25  }

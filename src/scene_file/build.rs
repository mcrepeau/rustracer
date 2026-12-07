//! Scene assembly: config -> SceneData. Camera, background (env-map/HDR
//! loading, asset resolution), objects, lights, animation, materials.
//! Gem placement goes through gem_builder.

use std::sync::Arc;
use super::config::*;
use super::gem_builder::{build_gem, parse_girdle_finish, step_outline_name, validate_diamond_params};
use super::{col, p3, v3};
use crate::animation::{AnimationData, AnimationKind, Keyframe, OrbitData};
use crate::bvh::BvhTree;
use crate::camera::SceneCameraParams;
use crate::cone::Cone;
use crate::cylinder::Cylinder;
use crate::disk::Disk;
use crate::diamond::{Diamond, DiamondParams};
use crate::hittable::{Hittable, HittableList, Material};
use crate::material::{
    BlackbodyLight, Dielectric, DiffuseLight, Lambertian, PbrMaterial, PearlMaterial, SpectralDielectric,
    SpectralMetal, SpectralMetalVariant, SSSMaterial,
};
use crate::photon::PhotonSourceId;
use crate::plane::InfinitePlane;
use crate::quad::{make_box, Quad};
use crate::renderer::{Background, EnvMapData};
use crate::scene::{CausticQuad, SceneData};
use crate::sphere::Sphere;
use crate::step_cut::{StepCut, StepCutParams};
use crate::perlin::Perlin;
use crate::texture::Texture;
use crate::transform::{Rotate, UniformScale, Translate};
use crate::vec3::{Color, Point3, Vec3};
use crate::volume::{ConstantMedium, NoiseMedium};

/// Resolve an asset path from a scene file: a relative path that exists next
/// to the scene file wins; otherwise the path is used as-is (cwd-relative).
fn resolve_asset(base: &std::path::Path, p: &str) -> String {
    if std::path::Path::new(p).is_relative() {
        let cand = base.join(p);
        if cand.exists() { return cand.to_string_lossy().into_owned(); }
        // Fall back to the shared scenes/assets pool, so scenes living outside
        // scenes/ (e.g. examples/) can reference the same HDRs/chart/textures.
        let shared = std::path::Path::new("scenes").join(p);
        if shared.exists() { return shared.to_string_lossy().into_owned(); }
    }
    p.to_string()
}

// ── Scene builder ─────────────────────────────────────────────────────────────

pub(crate) fn build(file: SceneFile, base: &std::path::Path) -> Result<SceneData, String> {
    // ── Camera ────────────────────────────────────────────────────────────────
    let from = p3(file.camera.look_from);
    let at   = p3(file.camera.look_at);
    let focus_dist = file.camera.focus_dist
        .unwrap_or_else(|| (from - at).length().max(0.01));
    let cam_init = SceneCameraParams {
        pos:             from,
        lookat:          at,
        vfov:            file.camera.vfov,
        aperture:        file.camera.aperture,
        focus_dist,
        move_speed:      file.camera.move_speed,
        aperture_blades: file.camera.aperture_blades,
    };

    // ── Background ────────────────────────────────────────────────────────────
    let background = match file.background {
        BackgroundConfig::Physical { sun_azimuth, sun_elevation, turbidity } => {
            let el = sun_elevation.to_radians();
            let az = sun_azimuth.to_radians();
            Background::Physical {
                sun_dir: Vec3::new(
                    el.cos() * az.sin(),
                    el.sin(),
                    el.cos() * az.cos(),
                ).unit(),
                turbidity,
            }
        }
        BackgroundConfig::Solid { color } => Background::Solid(col(color)),
        BackgroundConfig::EnvMap { path, visible, rotate_y } => {
            let path = resolve_asset(base, &path);
            let mut reader = image::ImageReader::open(&path)
                .map_err(|e| format!("cannot load environment map '{path}': {e}"))?
                .with_guessed_format()
                .map_err(|e| format!("cannot load environment map '{path}': {e}"))?;
            reader.limits(image::Limits::no_limits());
            let img = reader
                .decode()
                .map_err(|e| format!("cannot load environment map '{path}': {e}"))?
                .into_rgb32f();
            let env = Arc::new(EnvMapData::new(img).with_rotation(rotate_y.unwrap_or(0.0)));
            match visible {
                Some(VisibleBg::Solid { color }) =>
                    Background::EnvMapSplit { env, visible: Box::new(Background::Solid(col(color))) },
                Some(VisibleBg::Gradient { top, bottom }) =>
                    Background::EnvMapSplit { env, visible: Box::new(Background::Gradient { top: col(top), bottom: col(bottom) }) },
                None => Background::EnvMap(env),
            }
        }
    };

    // ── Static objects ────────────────────────────────────────────────────────
    let mut static_objects: Vec<Arc<dyn Hittable>> = Vec::new();
    // Created up front so emissive objects found below can join the NEE light list.
    let mut lights = HittableList::new();

    // A throwaway Lambertian is used as the boundary-shape material for volume
    // types; it is never actually sampled — the HG phase function inside the
    // medium is what scatters photons.
    let dummy_mat = || -> Arc<dyn Material> {
        Arc::new(Lambertian { texture: Texture::from(Color::new(0.5, 0.5, 0.5)) })
    };

    for (i, obj) in file.objects.into_iter().enumerate() {
        let (scale, rotate_y, rotate, spin, translate) = (obj.scale, obj.rotate_y, obj.rotate, obj.spin, obj.translate);
        let mut hittable: Arc<dyn Hittable> = match obj.shape {
            // ── Volume shapes (material field is ignored) ──────────────────
            ShapeConfig::ConstantVolumeSphere { center, radius, density, color, g } => {
                let boundary = Arc::new(Sphere::new(p3(center), radius, dummy_mat()));
                Arc::new(ConstantMedium::new(boundary, density, col(color), g))
            }
            ShapeConfig::ConstantVolumeBox { p_min, p_max, density, color, g } => {
                let boundary = Arc::new(BvhTree::from_list(make_box(p3(p_min), p3(p_max), dummy_mat())));
                Arc::new(ConstantMedium::new(boundary, density, col(color), g))
            }
            ShapeConfig::NoiseVolumeSphere { center, radius, density, color, noise_scale, threshold, g } => {
                let boundary = Arc::new(Sphere::new(p3(center), radius, dummy_mat()));
                Arc::new(NoiseMedium::new(boundary, col(color), density, noise_scale, threshold, g))
            }
            ShapeConfig::NoiseVolumeBox { p_min, p_max, density, color, noise_scale, threshold, g } => {
                let boundary = Arc::new(BvhTree::from_list(make_box(p3(p_min), p3(p_max), dummy_mat())));
                Arc::new(NoiseMedium::new(boundary, col(color), density, noise_scale, threshold, g))
            }
            // ── Surface shapes (material field required) ───────────────────
            shape => {
                let mat = build_material(
                    obj.material.ok_or_else(|| format!("objects[{i}]: material is required for this shape type"))?,
                    base,
                ).map_err(|e| format!("objects[{i}].material: {e}"))?;
                match shape {
                    ShapeConfig::Sphere { center, radius } =>
                        Arc::new(Sphere::new(p3(center), radius, mat)),
                    ShapeConfig::Quad { corner, u, v } =>
                        Arc::new(Quad::new(p3(corner), v3(u), v3(v), mat)),
                    ShapeConfig::Box { p_min, p_max } =>
                        Arc::new(BvhTree::from_list(make_box(p3(p_min), p3(p_max), mat))),
                    ShapeConfig::Cylinder { center, radius, height } =>
                        Arc::new(Cylinder { center: p3(center), radius, height, mat }),
                    ShapeConfig::Cone { center, radius, height } =>
                        Arc::new(Cone { center: p3(center), radius, height, mat }),
                    ShapeConfig::Disk { center, normal, radius } =>
                        Arc::new(Disk::new(p3(center), v3(normal), radius, mat)),
                    ShapeConfig::Diamond { center, radius, table_pct, crown_angle, pavilion_angle, oval_ratio, girdle_facets, girdle_pct, girdle_finish } => {
                        validate_diamond_params(radius, table_pct, crown_angle, pavilion_angle, girdle_pct, &format!("objects[{i}]"))
                            .map_err(|e| format!("objects[{i}].shape: {e}"))?;
                        Arc::new(Diamond::new(
                            p3(center), radius,
                            DiamondParams { table_pct, crown_angle, pavilion_angle, oval_ratio, girdle_facets, girdle_pct,
                                             girdle_finish: parse_girdle_finish(girdle_finish.as_deref(), &format!("objects[{i}]"))? },
                            mat,
                        ))
                    }
                    ShapeConfig::StepCut { center, length, width, table_pct, crown_angle, pavilion_angle, outline, points, corner_pct, corner_segs, oval_segs, pear, crown_steps, pavilion_steps, culet_pct, step_spread, chevrons, girdle_pct } => {
                        let ol = step_outline_name(outline.as_deref().unwrap_or("rect"), corner_pct, corner_segs, oval_segs, pear, points)
                            .map_err(|e| format!("objects[{i}].shape: {e}"))?;
                        let sc = StepCut::new(
                            p3(center), 0.5 * length, 0.5 * width,
                            StepCutParams { table_pct, crown_angle, pavilion_angle, outline: ol, crown_steps, pavilion_steps, culet_pct, step_spread, chevrons, girdle_pct },
                            mat,
                        ).map_err(|e| format!("objects[{i}].shape: {e}"))?;
                        Arc::new(sc)
                    }
                    ShapeConfig::InfinitePlane { point, normal, wave_amplitude, wave_scale } =>
                        Arc::new(InfinitePlane::new(p3(point), v3(normal), wave_amplitude, wave_scale, mat)),
                    ShapeConfig::Mesh { path } =>
                        crate::mesh::load_obj(&resolve_asset(base, &path), mat)
                            .map_err(|e| format!("objects[{i}]: {e}"))?,
                    _ => unreachable!(), // volume variants handled above
                }
            }
        };
        // Apply SRT transforms: scale -> rotate (Euler, see `rotate`) -> translate.
        if let Some(s) = scale    { hittable = Arc::new(UniformScale::new(hittable, s)); }
        let mut angles = rotate.unwrap_or([0.0, 0.0, 0.0]);
        if let Some(a) = rotate_y { angles[1] += a; }
        if let Some(a) = spin     { angles[1] += a; }
        if angles != [0.0, 0.0, 0.0] { hittable = Rotate::euler_about(hittable, Point3::default(), angles); }
        if let Some(t) = translate { hittable = Arc::new(Translate::new(hittable, v3(t))); }
        // Emissive, NEE-sampleable objects (e.g. an OBJ mesh with a light material,
        // an emissive sphere) join the light list so NEE targets them explicitly;
        // the same Arc serves both world and lights.
        if hittable.light_area() > 0.0 {
            lights.add_shared(Arc::clone(&hittable));
        }
        static_objects.push(hittable);
    }

    // ── Gems from grading reports ─────────────────────────────────────────────
    for (i, g) in file.gems.iter().enumerate() {
        let hittable = build_gem(g).map_err(|e| format!("gems[{i}]: {e}"))?;
        static_objects.push(hittable);
    }

    // ── Lights ────────────────────────────────────────────────────────────────
    // Each entry creates a DiffuseLight quad in both the world and the NEE list.
    for (i, lc) in file.lights.iter().enumerate() {
        let _ = i;
        let mat: Arc<dyn Material> = match lc.temp_k {
            Some(t) => Arc::new(BlackbodyLight::new(t, lc.intensity.unwrap_or(1.0))),
            None    => Arc::new(DiffuseLight { emit: Texture::from(col(lc.color)) }),
        };
        let corner = p3(lc.corner);
        let u      = v3(lc.u);
        let v      = v3(lc.v);
        static_objects.push(Arc::new(Quad::new(corner, u, v, Arc::clone(&mat))));
        lights.add(Quad::new(corner, u, v, mat));
    }

    // ── Caustics ──────────────────────────────────────────────────────────────
    let (enable_caustics, caustic_gather_radius, caustic_num_photons, caustic_weights) = match file.caustics {
        Some(c) => {
            let weights = c.weights.into_iter().map(|(name, weight)| {
                name.parse::<PhotonSourceId>()
                    .map(|source| (source, weight))
                    .map_err(|e| format!("[caustics.weights]: {e}"))
            }).collect::<Result<Vec<_>, _>>()?;
            (c.enabled, c.gather_radius, c.num_photons, weights)
        }
        None => (false, 0.15, 500_000, Vec::new()),
    };

    // ── Assemble SceneData ────────────────────────────────────────────────────
    // Leak the name string so it lives for 'static — the leak is at most a few
    // bytes per reload, negligible over the life of the process.
    let name: &'static str = Box::leak(file.name.into_boxed_str());

    let mut world_list = HittableList::new();
    for obj in static_objects { world_list.objects.push(obj); }
    let world: Arc<dyn Hittable> = Arc::new(BvhTree::from_list(world_list));

    // ── Animation ─────────────────────────────────────────────────────────────
    let animation = file.animation.and_then(|ac| {
        let kind = if let Some(oc) = ac.orbit {
            let look_at_pt = p3(oc.look_at);
            AnimationKind::Orbit(OrbitData {
                center:      p3(oc.center),
                radius:      oc.radius,
                height:      oc.height,
                look_at:     look_at_pt,
                start_angle: oc.start_angle.to_radians(),
                end_angle:   oc.end_angle.to_radians(),
                vfov:        oc.vfov      .unwrap_or(cam_init.vfov),
                aperture:    oc.aperture  .unwrap_or(cam_init.aperture),
                focus_dist:  oc.focus_dist,
            })
        } else {
            let keyframes = ac.keyframes.into_iter().map(|kc| {
                let from = p3(kc.look_from);
                let at   = p3(kc.look_at);
                Keyframe {
                    time:       kc.time,
                    look_from:  from,
                    look_at:    at,
                    vfov:       kc.vfov      .unwrap_or(cam_init.vfov),
                    aperture:   kc.aperture  .unwrap_or(cam_init.aperture),
                    focus_dist: kc.focus_dist.unwrap_or_else(|| (from - at).length().max(0.01)),
                }
            }).collect();
            AnimationKind::Keyframes(keyframes)
        };
        AnimationData::new(ac.fps, ac.duration, kind)
    });

    let scene = SceneData {
        world,
        lights,
        background,
        name,
        cam_init,
        max_samples:   file.max_samples,
        enable_caustics,
        caustic_quads: file.lights.iter().enumerate().map(|(source_index, lc)| {
            let color = match lc.temp_k {
                Some(temp_k) => BlackbodyLight::new(temp_k, lc.intensity.unwrap_or(1.0)).average_color(),
                None => col(lc.color),
            };
            CausticQuad {
                source_index,
                origin: p3(lc.corner),
                u: v3(lc.u),
                v: v3(lc.v),
                color,
            }
        }).collect(),
        caustic_gather_radius,
        caustic_num_photons,
        caustic_weights,
        photon_map:    None,
        animation,
    };
    scene.validate_caustic_weights().map_err(|e| format!("[caustics.weights]: {e}"))?;
    Ok(scene)
}

// ── Material builder ──────────────────────────────────────────────────────────

pub(crate) fn load_img(path: &str) -> Result<Arc<image::RgbImage>, String> {
    image::open(path)
        .map_err(|e| format!("cannot load texture '{path}': {e}"))
        .map(|img| Arc::new(img.into_rgb8()))
}

pub(crate) fn build_material(cfg: MaterialConfig, base: &std::path::Path) -> Result<Arc<dyn Material>, String> {
    Ok(match cfg {
        MaterialConfig::Lambertian { color } =>
            Arc::new(Lambertian { texture: Texture::from(col(color)) }),

        MaterialConfig::Checker { even, odd, scale } =>
            Arc::new(Lambertian { texture: Texture::Checker { scale, even: col(even), odd: col(odd) } }),
        MaterialConfig::Noise { lo, hi, scale } =>
            Arc::new(Lambertian { texture: Texture::Mottle { perlin: Arc::new(Perlin::new(&mut { use rand::SeedableRng; rand::rngs::StdRng::seed_from_u64(0x5EED) })), scale, lo: col(lo), hi: col(hi) } }),

        MaterialConfig::Image { path } =>
            Arc::new(Lambertian { texture: Texture::load(&resolve_asset(base, &path)).map_err(|e| format!("texture '{path}': {e}"))? }),

        MaterialConfig::Metal { color, fuzz } =>
            Arc::new(PbrMaterial { albedo: col(color), metallic: 1.0, roughness: fuzz, ..Default::default() }),

        MaterialConfig::Dielectric { ior } =>
            Arc::new(Dielectric { ir: ior }),

        MaterialConfig::SpectralDielectric { ior, dispersion, absorption } => {
            // Convert (ior at d-line, spread over visible) to Cauchy n(λ)=B+C/λ²
            // C determined from spread: Δn = C × (1/λ_b² − 1/λ_r²), λ in μm.
            // λ_b = 0.435 μm, λ_r = 0.700 μm → denominator ≈ 3.250 μm⁻².
            let cauchy_c = dispersion / 3.250;
            // B so that n(d-line, 587.56 nm) = ior: B = ior − C / 0.58756².
            // The d-line (He 587.56 nm) is the standard reference for optical glass IOR.
            let cauchy_b = ior - cauchy_c / (0.58756 * 0.58756);
            Arc::new(SpectralDielectric {
                cauchy_b,
                cauchy_c,
                absorption: Color::new(absorption[0], absorption[1], absorption[2]),
            })
        }

        MaterialConfig::DiffuseLight { color } =>
            Arc::new(DiffuseLight { emit: Texture::from(col(color)) }),

        MaterialConfig::Pbr { albedo, metallic, roughness, anisotropy, anisotropy_angle,
                              clearcoat, clearcoat_roughness, film_thickness, film_ior,
                              sheen, sheen_tint, emission, emission_strength } =>
            Arc::new(PbrMaterial { albedo: col(albedo), metallic, roughness,
                                   anisotropy, anisotropy_angle,
                                   clearcoat, clearcoat_roughness, film_thickness, film_ior,
                                   sheen, sheen_tint,
                                   emission: col(emission), emission_strength,
                                   ..PbrMaterial::default() }),

        MaterialConfig::TexturedPbr { albedo_path, roughness_path, metallic_path, ao_path, normal_path, roughness, metallic } =>
            Arc::new(PbrMaterial {
                albedo_tex:    Some(load_img(&resolve_asset(base, &albedo_path))?),
                roughness_tex: roughness_path.as_deref().map(|p| load_img(&resolve_asset(base, p))).transpose()?,
                metallic_tex:  metallic_path.as_deref().map(|p| load_img(&resolve_asset(base, p))).transpose()?,
                ao_tex:        ao_path.as_deref().map(|p| load_img(&resolve_asset(base, p))).transpose()?,
                normal_tex:    normal_path.as_deref().map(|p| load_img(&resolve_asset(base, p))).transpose()?,
                roughness,
                metallic,
                ..PbrMaterial::default()
            }),

        MaterialConfig::SpectralMetal { variant, roughness } => {
            let v = match variant.to_lowercase().as_str() {
                "copper" => SpectralMetalVariant::Copper,
                "silver" => SpectralMetalVariant::Silver,
                _        => SpectralMetalVariant::Gold,
            };
            Arc::new(SpectralMetal::new(v, roughness))
        }

        MaterialConfig::Pearl { base_color, ior, film_thickness, orient_strength, film_scale, luster_roughness } =>
            Arc::new(PearlMaterial { base_color: col(base_color), ior, film_thickness, orient_strength, film_scale, luster_roughness }),

        MaterialConfig::Sss { albedo, sigma_a, ior, density, g } =>
            Arc::new(SSSMaterial { albedo: col(albedo), sigma_a: col(sigma_a), ior, density, g }),
    })
}


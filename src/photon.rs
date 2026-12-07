use std::f32::consts::PI;
use rand::Rng;
use rand::rngs::SmallRng;
use rand::SeedableRng;
use rayon::prelude::*;
use crate::aabb::Aabb;
use crate::hittable::Hittable;
use crate::ray::Ray;
use crate::vec3::{Color, Point3, Vec3};

struct KdPhoton {
    pos:   [f32; 3],
    power: [f32; 3],
    nor:   [f32; 3],
    /// Split axis used when this node was inserted (x=0, y=1, z=2).
    /// Only meaningful for interior nodes; leaves keep the default 0.
    axis:  u8,
}

const DISK_R: f32 = 20.0;
pub const PHOTON_MAX_DEPTH: i32 = 12;

fn distant_sampling_disk(bounds: Option<Aabb>) -> (Point3, f32) {
    // Keep the existing footprint around the caustic casters, including the
    // cap for geometry with proxy bounds.
    let Some(bb) = bounds else { return (Point3::default(), DISK_R); };
    let clip = |v: f32| v.clamp(-1.0e3, 1.0e3);
    let min = Vec3::new(clip(bb.min.x), clip(bb.min.y), clip(bb.min.z));
    let max = Vec3::new(clip(bb.max.x), clip(bb.max.y), clip(bb.max.z));
    ((min + max) * 0.5, ((max - min).length() * 0.5).max(1.0e-3))
}

fn distant_launch_distance(center: Point3, radius: f32, scene_bounds: Option<Aabb>, to_source: Vec3) -> f32 {
    let Some(bb) = scene_bounds else { return radius; };
    // Project the upstream corner of the finite scene bounds onto the light
    // axis. Moving the disk along that axis preserves its area and ray lines.
    let corner = Point3::new(
        if to_source.x >= 0.0 { bb.max.x } else { bb.min.x },
        if to_source.y >= 0.0 { bb.max.y } else { bb.min.y },
        if to_source.z >= 0.0 { bb.max.z } else { bb.min.z },
    );
    let projection = (corner - center).dot(to_source);
    // Clear the ray's near cutoff and leave room for world-space rounding
    // when constructing the origin.
    let scale = corner.x.abs().max(corner.y.abs()).max(corner.z.abs()).max(radius);
    let padding = 0.002 + 8.0 * f32::EPSILON * scale;
    radius.max(projection + padding)
}

#[derive(Clone, Copy)]
enum PhotonEmitter {
    Sun(Vec3),
    Environment,
    Quad { source_index: usize, origin: Point3, u: Vec3, v: Vec3 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PhotonSourceId {
    Sun,
    Environment,
    AreaLight(usize),
}

impl PhotonSourceId {
    pub(crate) fn inline_bit(self) -> Option<u128> {
        let slot = match self {
            Self::Sun => 0,
            Self::Environment => 1,
            Self::AreaLight(index) => index.checked_add(2)?,
        };
        (slot < u128::BITS as usize).then(|| 1u128 << slot)
    }
}

impl std::fmt::Display for PhotonSourceId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Sun => f.write_str("sun"),
            Self::Environment => f.write_str("environment"),
            Self::AreaLight(index) => write!(f, "area:{index}"),
        }
    }
}

impl std::str::FromStr for PhotonSourceId {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "env" | "environment" => Ok(Self::Environment),
            "sun" => Ok(Self::Sun),
            s if s.starts_with("area:") => s[5..].parse()
                .map(Self::AreaLight)
                .map_err(|_| format!("invalid area source '{value}', expected area:N")),
            _ => Err(format!("unknown caustic source '{value}', use env, sun, or area:N")),
        }
    }
}

/// Balanced-kd-tree caustic photon map with surface-normal hemisphere filtering.
///
/// Photons are emitted from a light source and stored only when they reach a
/// diffuse surface after at least one specular/transmissive bounce (caustic
/// path — plain glass included, not just spectral materials).
/// `irradiance_scaled()` returns the Epanechnikov-filtered estimate
/// pre-divided by π, so the caller multiplies by albedo to get radiance.
/// Photons whose stored surface normal opposes the shading normal are
/// rejected, preventing caustic "leakage" through opaque surfaces.
pub struct PhotonMap {
    nodes:     Vec<KdPhoton>,
    emitted:   u32,
    gather_r2: f32,
    emitter:   PhotonEmitter,
    /// 2 / (π² R²) — Epanechnikov kernel normaliser pre-divided by π.
    norm:      f32,
}

impl PhotonMap {
    #[cfg(test)]
    pub fn is_empty(&self) -> bool { self.nodes.is_empty() }

    #[cfg(test)]
    pub fn photon_count(&self) -> usize { self.nodes.len() }

    pub fn source_id(&self) -> PhotonSourceId {
        match self.emitter {
            PhotonEmitter::Sun(_) => PhotonSourceId::Sun,
            PhotonEmitter::Environment => PhotonSourceId::Environment,
            PhotonEmitter::Quad { source_index, .. } => PhotonSourceId::AreaLight(source_index),
        }
    }

    #[cfg(test)]
    pub(crate) fn sun_photons_for_test(pos: Point3, normal: Vec3, power: Color, gather_radius: f32, sun_dir: Vec3, count: u32) -> Self {
        let mut nodes: Vec<_> = (0..count).map(|_| KdPhoton {
            pos: [pos.x, pos.y, pos.z],
            power: [power.x, power.y, power.z],
            nor: [normal.x, normal.y, normal.z],
            axis: 0,
        }).collect();
        kd_build(&mut nodes);
        Self::from_nodes(nodes, count, gather_radius, PhotonEmitter::Sun(sun_dir.unit()))
    }

    #[cfg(test)]
    fn single_area_photon_for_test(pos: Point3, normal: Vec3, power: Color, gather_radius: f32, source_index: usize, origin: Point3, u: Vec3, v: Vec3) -> Self {
        let mut nodes = vec![KdPhoton {
            pos: [pos.x, pos.y, pos.z],
            power: [power.x, power.y, power.z],
            nor: [normal.x, normal.y, normal.z],
            axis: 0,
        }];
        kd_build(&mut nodes);
        Self::from_nodes(nodes, 1, gather_radius, PhotonEmitter::Quad { source_index, origin, u, v })
    }

    #[cfg(test)]
    pub(crate) fn environment_photons_for_test(pos: Point3, normal: Vec3, power: Color, gather_radius: f32) -> Self {
        let mut nodes: Vec<_> = (0..5).map(|_| KdPhoton {
            pos: [pos.x, pos.y, pos.z],
            power: [power.x, power.y, power.z],
            nor: [normal.x, normal.y, normal.z],
            axis: 0,
        }).collect();
        kd_build(&mut nodes);
        Self::from_nodes(nodes, 5, gather_radius, PhotonEmitter::Environment)
    }

    /// Trace `num_photons` from a directional disk facing `sun_dir` and build
    /// the map. `sun_irradiance` is the direct-normal irradiance represented by
    /// the directional source; each photon receives `E * disk_area / N` power.
    /// Set `clamp_power` to false for an unclamped, higher-variance estimate.
    pub fn build_seeded(
        world:         &dyn Hittable,
        sun_dir:       Vec3,
        sun_irradiance: Color,
        num_photons:   u32,
        gather_radius: f32,
        clamp_power:   bool,
        seed:          u64,
    ) -> Self {
        let sun_down    = (-sun_dir).unit();
        let up          = if sun_down.x.abs() < 0.999 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
        let t           = sun_down.cross(up).unit();
        let b           = sun_down.cross(t);
        let scene_bounds = world.photon_bounds();
        let caster_bounds = world.caustic_caster_bounds().or(scene_bounds);
        let (center, disk_r) = distant_sampling_disk(caster_bounds);
        let launch_distance = if caster_bounds.is_some() {
            distant_launch_distance(center, disk_r, scene_bounds, -sun_down)
        } else {
            30.0 // fallback for scenes without finite bounds
        };
        let disk_center = center - sun_down * launch_distance;
        let disk_area   = PI * disk_r * disk_r;
        let power       = sun_irradiance * (disk_area / num_photons as f32);
        // Storage max-channel clamp proportional to the mean per-photon power: a
        // single photon may spike to 32x the mean, but never to an absolute value
        // that dwarfs the mean (with a caster-hugging disk the old fixed heuristic
        // was ~1000x the mean and produced visible single-photon dots).
        let power_clamp = clamp_power.then(|| 32.0 * peak(power));

        let mut photons: Vec<KdPhoton> = (0..num_photons)
            .into_par_iter()
            .filter_map(|i| {
                let mut rng = SmallRng::seed_from_u64(
                    (i as u64).wrapping_mul(6_364_136_223_846_793_005) ^ 0x9E3779B97F4A7C15 ^ seed,
                );
                let r   = disk_r * rng.gen::<f32>().sqrt();
                let phi = 2.0 * PI * rng.gen::<f32>();
                let origin = disk_center + t * (r * phi.cos()) + b * (r * phi.sin());
                trace_photon(world, origin, sun_down, power_clamp, power, &mut rng)
            })
            .collect();

        photons.shrink_to_fit();
        kd_build(&mut photons);
        Self::from_nodes(photons, num_photons, gather_radius, PhotonEmitter::Sun(sun_dir.unit()))
    }

    /// Trace `num_photons` emitted from an environment map — each photon's
    /// direction importance-sampled from the map's luminance CDF — and build
    /// the caustic map.  Unlike a fixed directional source, this concentrates
    /// photons on the map's real bright sources (softboxes, sun), so the stored
    /// power matches what the env actually lights the scene with. `clamp_power`
    /// disables the storage clamp for a higher-variance reference estimate.
    pub fn build_env_seeded(
        world:         &dyn Hittable,
        env:           &crate::renderer::EnvMapData,
        num_photons:   u32,
        gather_radius: f32,
        clamp_power:   bool,
        seed:          u64,
    ) -> Self {
        let scene_bounds = world.photon_bounds();
        let caster_bounds = world.caustic_caster_bounds().or(scene_bounds);
        let (center, disk_r) = distant_sampling_disk(caster_bounds);
        let disk_area = PI * disk_r * disk_r;
        // Estimate E[max(L)/p] with a deterministic pre-pass when clamping is
        // enabled. Reference renders can skip both this clamp and its pre-pass.
        let power_clamp = if clamp_power {
            let mut rng0 = SmallRng::seed_from_u64(0xC0FFEE ^ seed);
            let mut acc = 0.0f32;
            let pre = 4096u32;
            for _ in 0..pre {
                let (d, pdf) = env.sample_dir(&mut rng0);
                if pdf > 0.0 { acc += peak(env.sample(d)) / pdf; }
            }
            let mean_peak_over_p = acc / pre as f32;
            Some(32.0 * mean_peak_over_p * disk_area / num_photons as f32)
        } else {
            None
        };

        let mut photons: Vec<KdPhoton> = (0..num_photons)
            .into_par_iter()
            .filter_map(|i| {
                let mut rng = SmallRng::seed_from_u64(
                    (i as u64).wrapping_mul(6_364_136_223_846_793_005) ^ 0x9E3779B97F4A7C15 ^ seed,
                );
                let (to_env, pdf) = env.sample_dir(&mut rng);
                if pdf <= 0.0 { return None; }
                let to_env  = to_env.unit();
                let travel  = -to_env;
                let up      = if travel.x.abs() < 0.999 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
                let t       = travel.cross(up).unit();
                let b       = travel.cross(t);
                let r       = disk_r * rng.gen::<f32>().sqrt();
                let phi     = 2.0 * PI * rng.gen::<f32>();
                let distance = distant_launch_distance(center, disk_r, scene_bounds, to_env);
                let origin = center + to_env * distance + t * (r * phi.cos()) + b * (r * phi.sin());
                // Unbiased per-photon power for importance sampling: L(d)/p(d) * disk_area / n.
                let power   = env.sample(to_env) * (disk_area / (pdf * num_photons as f32));
                trace_photon(world, origin, travel, power_clamp, power, &mut rng)
            })
            .collect();

        photons.shrink_to_fit();
        kd_build(&mut photons);
        Self::from_nodes(photons, num_photons, gather_radius, PhotonEmitter::Environment)
    }

    /// Trace `num_photons` from both sides of a Lambertian quad and build the map.
    /// `clamp_power` disables the storage clamp for a higher-variance estimate.
    pub fn build_from_quad_seeded(
        world:         &dyn Hittable,
        source_index:  usize,
        light_origin:  Point3,
        light_u:       Vec3,
        light_v:       Vec3,
        light_color:   Color,
        num_photons:   u32,
        gather_radius: f32,
        clamp_power:   bool,
        seed:          u64,
    ) -> Self {
        let cross     = light_u.cross(light_v);
        let quad_area = cross.length();
        let normal    = cross / quad_area;
        let (t_axis, b_axis) = normal.onb();
        // Each face emits π L A. Choose either face with probability 1/2 and
        // carry the total flux divided by the number of emitted photons.
        let power = light_color * (2.0 * PI * quad_area / num_photons as f32);
        let power_clamp = clamp_power.then(|| 32.0 * peak(power));

        let mut photons: Vec<KdPhoton> = (0..num_photons)
            .into_par_iter()
            .filter_map(|i| {
                let mut rng = SmallRng::seed_from_u64(
                    (i as u64).wrapping_mul(6_364_136_223_846_793_005) ^ 0x9E3779B97F4A7C15 ^ seed,
                );
                let s = rng.gen::<f32>();
                let t = rng.gen::<f32>();
                let origin    = light_origin + light_u * s + light_v * t;
                let cos_theta = rng.gen::<f32>().sqrt();
                let sin_theta = (1.0 - cos_theta * cos_theta).sqrt();
                let phi       = 2.0 * PI * rng.gen::<f32>();
                // Camera hits and light sampling see the same radiance from
                // either face, so both hemispheres participate in the map.
                let side = if rng.gen::<bool>() { 1.0 } else { -1.0 };
                let dir = sin_theta * phi.cos() * t_axis
                        + sin_theta * phi.sin() * b_axis
                        + (side * cos_theta) * normal;
                trace_photon(world, origin, dir, power_clamp, power, &mut rng)
            })
            .collect();

        photons.shrink_to_fit();
        kd_build(&mut photons);
        Self::from_nodes(photons, num_photons, gather_radius, PhotonEmitter::Quad { source_index, origin: light_origin, u: light_u, v: light_v })
    }

    fn from_nodes(nodes: Vec<KdPhoton>, emitted: u32, gather_radius: f32, emitter: PhotonEmitter) -> Self {
        Self {
            nodes,
            emitted,
            gather_r2: gather_radius * gather_radius,
            emitter,
            norm:      2.0 / (PI * PI * gather_radius * gather_radius),
        }
    }

    /// Whether a background miss belongs to the light source represented by
    /// this map. The caller supplies the same sun-disc threshold used by NEE.
    pub fn maps_background(&self, has_environment: bool, sun_dir: Option<Vec3>, sun_cos_min: f32, dir: Vec3) -> bool {
        match self.emitter {
            PhotonEmitter::Sun(axis) => !has_environment
                && sun_dir.is_some_and(|sun| axis.dot(sun.unit()) > 0.999999)
                && axis.dot(dir.unit()) >= sun_cos_min,
            PhotonEmitter::Environment => has_environment,
            PhotonEmitter::Quad { .. } => false,
        }
    }

    /// Whether an emissive surface hit is the quad used to emit this map.
    pub fn maps_emitter_point(&self, p: Point3) -> bool {
        let PhotonEmitter::Quad { origin, u, v, .. } = self.emitter else { return false; };
        let n = u.cross(v);
        let n2 = n.length_squared();
        if n2 <= 1e-20 { return false; }
        let n_unit = n / n2.sqrt();
        let q = p - origin;
        let scale = (u.length() + v.length()).max(1.0);
        let tol = 1e-5 * scale;
        if q.dot(n_unit).abs() > tol { return false; }
        let uu = u.dot(u);
        let uv = u.dot(v);
        let vv = v.dot(v);
        let det = uu * vv - uv * uv;
        if det <= 1e-20 { return false; }
        let qu = q.dot(u);
        let qv = q.dot(v);
        let a = (qu * vv - qv * uv) / det;
        let b = (qv * uu - qu * uv) / det;
        let uv_tol = tol / u.length().min(v.length()).max(1e-6);
        (-uv_tol..=1.0 + uv_tol).contains(&a) && (-uv_tol..=1.0 + uv_tol).contains(&b)
    }

    /// Epanechnikov-filtered irradiance at `pos` on a surface with outward
    /// `normal`, pre-divided by π.  Photons on the opposite hemisphere
    /// (stored normal · shading normal ≤ 0) are silently skipped.
    /// `scale` adjusts the effective gather radius and its normaliser together.
    /// Keep it fixed when the photon map itself is not being replenished.
    pub fn irradiance_scaled(&self, pos: Point3, normal: Vec3, scale: f32) -> Color {
        self.gather(pos, normal, scale).0
    }

    fn gather(&self, pos: Point3, normal: Vec3, scale: f32) -> (Color, u32) {
        if self.nodes.is_empty() {
            return (Color::default(), 0);
        }
        let r2 = self.gather_r2 * scale * scale;
        let p = [pos.x, pos.y, pos.z];
        let n = [normal.x, normal.y, normal.z];
        let mut acc = Color::default();
        let mut hits = 0;
        kd_gather(&self.nodes, &p, r2, &n, &mut acc, &mut hits);
        // norm = 2/(π² R²); with effective radius R·scale the normaliser is
        // 2/(π² R² scale²) = norm / scale².
        (acc * (self.norm / (scale * scale)), hits)
    }
}

/// Weight the map and the camera suppression using the same support rule.
/// Each deposited photon's weight excludes that photon. For the camera
/// path, average the rule over omitting one uniformly chosen emission,
/// including emissions that did not deposit in this gather.
fn caustic_overlap_weights(hits: u32, emitted: u32) -> (f32, f32) {
    const SUPPORT_HITS: u32 = 4;
    if hits == 0 {
        return (0.0, 0.0);
    }
    if hits > SUPPORT_HITS {
        return (1.0, 1.0);
    }
    let weight = 1.0 / SUPPORT_HITS as f32;
    let omit_hit = hits as f32 / emitted as f32;
    ((hits - 1) as f32 * weight, (hits as f32 - omit_hit) * weight)
}

/// Collection of independent source maps. Keeping each emitter's deposits
/// separate lets the camera path suppress only the source whose caustic map
/// actually supports the current diffuse point.
pub struct PhotonMaps {
    maps: Vec<PhotonMap>,
    active: Vec<bool>,
}

impl PhotonMaps {
    pub fn new(maps: Vec<PhotonMap>) -> Self {
        let active = vec![true; maps.len()];
        Self { maps, active }
    }

    /// Restrict photon-map evaluation to one source without changing scene
    /// lighting or rebuilding the other source maps.
    pub fn select_only(&mut self, source: PhotonSourceId) -> bool {
        let found = self.maps.iter().any(|map| map.source_id() == source);
        if !found { return false; }
        for (map, active) in self.maps.iter().zip(&mut self.active) {
            *active = map.source_id() == source;
        }
        found
    }

    #[cfg(test)]
    pub fn photon_count(&self) -> usize { self.maps.iter().map(PhotonMap::photon_count).sum() }

    pub fn sources(&self) -> impl Iterator<Item = PhotonSourceId> + '_ {
        self.maps.iter().zip(&self.active).filter(|(_, active)| **active)
            .map(|(map, _)| map.source_id())
    }

    pub fn irradiance_by_source(&self, pos: Point3, normal: Vec3, scale: f32) -> impl Iterator<Item = (PhotonSourceId, Color)> + '_ {
        self.maps.iter().zip(&self.active).filter(|(_, active)| **active)
            .map(move |(map, _)| (map.source_id(), map.irradiance_scaled(pos, normal, scale)))
    }

    pub fn caustics_by_source(&self, pos: Point3, normal: Vec3, scale: f32) -> impl Iterator<Item = (PhotonSourceId, Color, f32)> + '_ {
        self.maps.iter().zip(&self.active).filter(|(_, active)| **active).map(move |(map, _)| {
            let (irradiance, hits) = map.gather(pos, normal, scale);
            let (map_weight, suppress_probability) = caustic_overlap_weights(hits, map.emitted);
            (map.source_id(), irradiance * map_weight, suppress_probability)
        })
    }

    pub fn maps_background(&self, source: PhotonSourceId, has_environment: bool, sun_dir: Option<Vec3>, sun_cos_min: f32, dir: Vec3) -> bool {
        self.maps.iter().zip(&self.active).any(|(map, active)| *active && map.source_id() == source
            && map.maps_background(has_environment, sun_dir, sun_cos_min, dir))
    }

    pub fn maps_emitter_point(&self, source: PhotonSourceId, p: Point3) -> bool {
        self.maps.iter().zip(&self.active).any(|(map, active)| *active && map.source_id() == source
            && map.maps_emitter_point(p))
    }

    #[cfg(test)]
    pub fn emitter_sources_at(&self, p: Point3) -> Vec<PhotonSourceId> {
        self.maps.iter().zip(&self.active)
            .filter(|(map, active)| **active && !map.is_empty() && map.maps_emitter_point(p))
            .map(|(map, _)| map.source_id()).collect()
    }

    #[cfg(test)]
    pub fn irradiance_scaled(&self, pos: Point3, normal: Vec3, scale: f32) -> Color {
        self.maps.iter().zip(&self.active).filter(|(_, active)| **active)
            .fold(Color::default(), |sum, (map, _)| sum + map.irradiance_scaled(pos, normal, scale))
    }

    #[cfg(test)]
    pub fn iter_maps(&self) -> impl Iterator<Item = &PhotonMap> { self.maps.iter() }
}

// ── kd-tree build ─────────────────────────────────────────────────────────────
// Internal nodes partition their slice at the median. Small slices remain
// contiguous leaves, scanned directly during a gather.
const KD_LEAF_SIZE: usize = 32;

fn kd_build(nodes: &mut [KdPhoton]) {
    let n = nodes.len();
    if n <= KD_LEAF_SIZE { return; }

    // Choose the axis with the widest spread across this subset.
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for nd in nodes.iter() {
        for k in 0..3 {
            if nd.pos[k] < min[k] { min[k] = nd.pos[k]; }
            if nd.pos[k] > max[k] { max[k] = nd.pos[k]; }
        }
    }
    let axis = (0..3)
        .max_by(|&a, &b| (max[a] - min[a]).partial_cmp(&(max[b] - min[b])).unwrap())
        .unwrap();

    // Partial-sort so the median lands at nodes[mid].
    let mid = n / 2;
    nodes.select_nth_unstable_by(mid, |a, b| {
        a.pos[axis].partial_cmp(&b.pos[axis]).unwrap_or(std::cmp::Ordering::Equal)
    });
    nodes[mid].axis = axis as u8;

    kd_build(&mut nodes[..mid]);
    kd_build(&mut nodes[mid + 1..]);
}

// ── kd-tree gather ────────────────────────────────────────────────────────────

fn kd_gather(nodes: &[KdPhoton], pos: &[f32; 3], r2: f32, normal: &[f32; 3], acc: &mut Color, hits: &mut u32) {
    let n = nodes.len();
    if n <= KD_LEAF_SIZE {
        for node in nodes {
            gather_photon(node, pos, r2, normal, acc, hits);
        }
        return;
    }

    let mid  = n / 2;
    let node = &nodes[mid];
    gather_photon(node, pos, r2, normal, acc, hits);

    // Prune subtrees using the split plane distance.
    let axis = node.axis as usize;
    let sq = pos[axis] - node.pos[axis];
    if sq <= 0.0 {
        kd_gather(&nodes[..mid], pos, r2, normal, acc, hits);
        if sq * sq < r2 { kd_gather(&nodes[mid + 1..], pos, r2, normal, acc, hits); }
    } else {
        kd_gather(&nodes[mid + 1..], pos, r2, normal, acc, hits);
        if sq * sq < r2 { kd_gather(&nodes[..mid], pos, r2, normal, acc, hits); }
    }
}

#[inline]
fn gather_photon(node: &KdPhoton, pos: &[f32; 3], r2: f32, normal: &[f32; 3], acc: &mut Color, hits: &mut u32) {
    let dx = node.pos[0] - pos[0];
    let dy = node.pos[1] - pos[1];
    let dz = node.pos[2] - pos[2];
    let d2 = dx * dx + dy * dy + dz * dz;

    if d2 < r2 {
        // Hemisphere check: skip photons stored on the opposite side of the surface.
        let dot = node.nor[0] * normal[0] + node.nor[1] * normal[1] + node.nor[2] * normal[2];
        if dot > 0.0 {
            *hits += 1;
            *acc += Color::new(node.power[0], node.power[1], node.power[2]) * (1.0 - d2 / r2);
        }
    }
}

// ── photon tracing ────────────────────────────────────────────────────────────

/// Max-channel peak: the firefly-clamp metric. Luminance is blind to saturated
/// spectral spikes (pure blue has luminance 0.0722*B), which are exactly the
/// colored dots seen in caustics.
#[inline]
fn peak(c: Color) -> f32 { c.x.max(c.y).max(c.z) }

fn trace_photon(
    world:     &dyn Hittable,
    origin:    Point3,
    dir:       Vec3,
    power_clamp: Option<f32>,
    power:  Color,
    rng:    &mut SmallRng,
) -> Option<KdPhoton> {
    let mut ray = Ray::new(origin, dir);
    ray.wavelength = rng.gen_range(380.0_f32..700.0);
    let mut power = power;
    let mut spec_depth = 0u32;

    for _ in 0..PHOTON_MAX_DEPTH {
        let rec = world.hit(&ray, 0.001, f32::INFINITY)?;
        let sr  = rec.mat.scatter(&ray, &rec, rng)?;

        if sr.skip_pdf {
            // Any specular/transmissive bounce counts toward the caustic path —
            // plain (non-spectral) glass included.  Spectral CMF spikes are handled
            // by the max-channel clamp at storage below.
            power     *= sr.attenuation;
            ray        = sr.ray;
            spec_depth += 1;
        } else {
            if spec_depth > 0 && rec.mat.can_receive_caustics() {
                // Clamp spectral spikes once at storage, not per bounce.
                // Max-channel metric: a luminance clamp lets saturated blue/violet
                // CMF spikes through (low luminance, huge peak).
                if let Some(power_clamp) = power_clamp {
                    let pk = peak(power);
                    if pk > power_clamp { power *= power_clamp / pk; }
                }
                // A mixed material only deposits on its selected diffuse
                // branch. Restore the incident flux in expectation.
                power *= rec.mat.caustic_deposit_weight(&ray, &rec);
                if power.x == 0.0 && power.y == 0.0 && power.z == 0.0 { return None; }
                let nor = rec.normal;
                return Some(KdPhoton {
                    pos:   [rec.p.x, rec.p.y, rec.p.z],
                    power: [power.x, power.y, power.z],
                    nor:   [nor.x,   nor.y,   nor.z],
                    axis:  0,
                });
            }
            return None;
        }
    }
    None
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::bvh::BvhTree;
    use crate::hittable::{HitRecord, HittableList, Material, ScatterRecord};
    use crate::material::{Dielectric, Lambertian, SpectralDielectric};
    use crate::plane::InfinitePlane;
    use crate::quad::Quad;
    use crate::ray::Ray;
    use crate::sphere::Sphere;
    use crate::texture::Texture;
    use crate::transform::{Translate, UniformScale};
    use rand::RngCore;
    use std::sync::Arc;

    fn diffuse() -> Arc<dyn Material> {
        Arc::new(Lambertian { texture: Texture::from(Color::new(0.7, 0.7, 0.7)) })
    }

    #[test]
    fn kd_leaves_match_brute_force_gather() {
        for count in [0, 1, KD_LEAF_SIZE, KD_LEAF_SIZE + 1, 257] {
            // Binary fractions put some deposits exactly on query radii.
            let make_photons = || (0..count).rev().map(|i| KdPhoton {
                pos: [
                    (i % 9) as f32 * 0.125,
                    ((i / 9) % 7) as f32 * 0.125,
                    (i / 63) as f32 * 0.125,
                ],
                power: [0.25, 0.5 + (i % 3) as f32 * 0.125, 1.0],
                nor: [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]][i % 3],
                axis: 0,
            }).collect::<Vec<_>>();
            let original = make_photons();
            let mut tree = make_photons();
            kd_build(&mut tree);

            for pos in [[0.0, 0.0, 0.0], [0.5, 0.25, 0.25], [4.0, 0.0, 0.0]] {
                for normal in [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]] {
                    let query = Vec3::new(pos[0], pos[1], pos[2]);
                    let query_normal = Vec3::new(normal[0], normal[1], normal[2]);
                    for r2 in [0.015625, 0.25, 4.0] {
                        let mut expected = Color::default();
                        let mut expected_hits = 0;
                        for photon in &original {
                            let offset = Vec3::new(photon.pos[0], photon.pos[1], photon.pos[2]) - query;
                            let d2 = offset.length_squared();
                            let facing = Vec3::new(photon.nor[0], photon.nor[1], photon.nor[2])
                                .dot(query_normal);
                            if d2 < r2 && facing > 0.0 {
                                expected_hits += 1;
                                expected += Color::new(photon.power[0], photon.power[1], photon.power[2]) * (1.0 - d2 / r2);
                            }
                        }
                        let mut actual = Color::default();
                        let mut hits = 0;
                        kd_gather(&tree, &pos, r2, &normal, &mut actual, &mut hits);
                        assert_eq!(hits, expected_hits, "{count} photons, query at {pos:?}");
                        for channel in 0..3 {
                            assert!((actual[channel] - expected[channel]).abs() <= 1e-5 * expected[channel].max(1.0),
                                "{count} photons, query at {pos:?}: {actual:?} vs {expected:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn overlap_weights_preserve_the_expected_caustic_in_sparse_gathers() {
        // Each of eight emissions independently hits with probability 1/8.
        // The map estimates the hit probability with hits / emitted and the
        // camera continuation has the same expected value.
        let emitted = 8;
        let expected = 0.125_f64;
        let mut old = 0.0;
        let mut corrected = 0.0;
        for mask in 0u32..(1 << emitted) {
            let hits = mask.count_ones();
            let probability = expected.powi(hits as i32) * (1.0 - expected).powi((emitted - hits) as i32);
            let estimate = f64::from(hits) / f64::from(emitted);
            let (map, suppress) = caustic_overlap_weights(hits, emitted);
            old += probability * (estimate + if hits == 0 { expected } else { 0.0 });
            corrected += probability * (estimate * f64::from(map) + expected * (1.0 - f64::from(suppress)));
        }
        assert!(old > 1.3 * expected);
        assert!((corrected - expected).abs() < 1e-9, "combined estimate {corrected}");
    }

    fn sphere_above_floor(sphere_material: Arc<dyn Material>) -> HittableList {
        let mut world = HittableList::new();
        world.add(InfinitePlane::new(
            Point3::default(), Vec3::new(0.0, 1.0, 0.0), 0.0, 0.0, diffuse(),
        ));
        world.add(Sphere::new(Point3::new(0.0, 1.0, 0.0), 0.3, sphere_material));
        world
    }

    #[test]
    fn transmitted_photon_applies_spectral_tint_once() {
        let world = sphere_above_floor(Arc::new(SpectralDielectric {
            cauchy_b: 1.0, cauchy_c: 0.0, absorption: Color::default(),
        }));
        // Unit IOR guarantees transmission through both interfaces.
        let mut rng = SmallRng::seed_from_u64(17);
        let wavelength = rng.clone().gen_range(380.0_f32..700.0);
        let expected = crate::spectrum::spectral_fire_rgb(wavelength);
        let deposit = trace_photon(
            &world, Point3::new(0.0, 2.0, 0.0), Vec3::new(0.0, -1.0, 0.0),
            None, Color::new(1.0, 1.0, 1.0), &mut rng,
        ).expect("transmitted photon reaches the floor");
        assert_eq!(deposit.power, [expected.x, expected.y, expected.z]);
    }

    #[test]
    fn distant_photons_hit_occluders_outside_caster_bounds() {
        let clear_glass = Arc::new(Dielectric { ir: 1.5 });
        let open = BvhTree::from_list(sphere_above_floor(clear_glass.clone()));
        let mut blocked = sphere_above_floor(clear_glass);
        blocked.add(Quad::new(
            Point3::new(-2.0, 3.0, -2.0), Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 4.0), diffuse(),
        ));
        let blocked = BvhTree::from_list(blocked);

        let sun_map = |world| PhotonMap::build_seeded(
            world, Vec3::new(0.0, 1.0, 0.0), Color::new(1.0, 1.0, 1.0), 20_000, 0.04, false, 7,
        );
        assert!(!sun_map(&open).is_empty());
        assert!(sun_map(&blocked).is_empty(), "the ceiling blocks every sun photon");

        // Light comes only from a small cap around zenith, including the
        // bilinear footprint, so the same quad blocks the entire HDRI source.
        let image = image::Rgb32FImage::from_fn(4, 16, |_, y| image::Rgb([f32::from(y == 0); 3]));
        let env = crate::renderer::EnvMapData::new(image);
        let env_map = |world| PhotonMap::build_env_seeded(world, &env, 20_000, 0.04, false, 7);
        assert!(env_map(&open).nodes.iter().any(|photon| photon.power[0] > 0.0));
        assert!(env_map(&blocked).nodes.iter().all(|photon| photon.power == [0.0; 3]),
            "the ceiling blocks every powered environment photon");
    }

    #[test]
    fn quad_photon_flux_is_normalized_on_both_sides() {
        let up = Vec3::new(0.0, 1.0, 0.0);
        let mut world = HittableList::new();
        world.add(InfinitePlane::new(Point3::default(), up, 0.0, 0.0, diffuse()));
        // Every downward photon crosses this unit-IOR interface without loss
        // and deposits on the floor. Every upward photon escapes.
        world.add(InfinitePlane::new(
            up, up, 0.0, 0.0, Arc::new(Dielectric { ir: 1.0 }),
        ));

        let origin = Point3::new(-1.0, 2.0, -1.0);
        let x = Vec3::new(2.0, 0.0, 0.0);
        let z = Vec3::new(0.0, 0.0, 2.0);
        let radiance = Color::new(1.0, 1.0, 1.0);
        let expected = f64::from(4.0 * PI);
        for (u, v) in [(x, z), (z, x)] {
            let map = PhotonMap::build_from_quad_seeded(
                &world, 0, origin, u, v, radiance, 40_000, 0.04, false, 7,
            );
            let deposited: f64 = map.nodes.iter().map(|node| f64::from(node.power[0])).sum();
            assert!((deposited / expected - 1.0).abs() < 0.03,
                "expected one face's flux ({expected}), got {deposited} for normal {:?}", u.cross(v));
        }
    }

    struct PerfectTestMirror { reflectance: f32 }

    impl Material for PerfectTestMirror {
        fn scatter(&self, incoming: &Ray, rec: &HitRecord<'_>, _rng: &mut dyn RngCore) -> Option<ScatterRecord> {
            let direction = incoming.direction.unit().reflect(rec.normal);
            Some(ScatterRecord {
                attenuation: Color::new(self.reflectance, self.reflectance, self.reflectance),
                ray: Ray::scatter_from(rec.p, direction, incoming),
                skip_pdf: true,
            })
        }

        fn casts_caustics(&self) -> bool { true }
    }

    fn planar_mirror_fixture(floor: Arc<dyn Material>) -> (BvhTree, Point3) {
        // A vertical sun beam hits a finite, ideal mirror and is redirected onto
        // a horizontal diffuse floor. Away from footprint edges, the expected
        // floor irradiance is E_sun * rho * cos(theta_floor) = 1 * 0.8 * 0.5.
        let reflectance = 0.8;
        let beta = 60.0_f32.to_radians();
        let center = Point3::new(0.0, 2.0, 0.0);
        let u = Vec3::new(4.0, 0.0, 0.0);
        let v = Vec3::new(0.0, 4.0 * beta.sin(), -4.0 * beta.cos());
        let mirror_corner = center - 0.5 * u - 0.5 * v;

        let mut objects = HittableList::new();
        objects.add(InfinitePlane::new(
            Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), 0.0, 0.0, floor,
        ));
        objects.add(Quad::new(
            mirror_corner, u, v, Arc::new(PerfectTestMirror { reflectance }),
        ));
        let probe = Point3::new(0.0, 0.0, center.y * 3.0_f32.sqrt());
        (BvhTree::from_list(objects), probe)
    }

    fn planar_mirror_map(world: &BvhTree) -> PhotonMap {
        PhotonMap::build_seeded(
            world,
            Vec3::new(0.0, 1.0, 0.0),
            Color::new(1.0, 1.0, 1.0),
            4_000_000,
            0.30,
            false,
            17,
        )
    }

    #[test]
    fn directional_photon_caustic_matches_planar_mirror_irradiance() {
        let (world, probe) = planar_mirror_fixture(diffuse());
        let map = planar_mirror_map(&world);

        // Reflection sends the mirror centre to z = y * sqrt(3) on the floor.
        // This probe is >1 unit from the footprint edge, much farther than the
        // 0.30 gather radius, so the finite support cannot darken the estimate.
        let normal = Vec3::new(0.0, 1.0, 0.0);
        let measured_irradiance = map.irradiance_scaled(probe, normal, 1.0) * std::f32::consts::PI;
        let expected_irradiance = 0.8 * 0.5;
        let relative_error = (measured_irradiance.x - expected_irradiance).abs() / expected_irradiance;
        println!("planar mirror caustic: measured {:.6}, expected {:.6}, relative error {:.2}%",
                 measured_irradiance.x, expected_irradiance, relative_error * 100.0);

        assert!(relative_error < 0.08,
            "mirror caustic irradiance {measured_irradiance:?}, expected {expected_irradiance} (relative error {:.1}%)",
            relative_error * 100.0);
        assert!((measured_irradiance.y - measured_irradiance.x).abs() < 1e-5);
        assert!((measured_irradiance.z - measured_irradiance.x).abs() < 1e-5);
    }

    #[test]
    fn planar_mirror_caustic_preserves_energy_at_a_mixed_pbr_receiver() {
        use crate::material::PbrMaterial;
        use crate::renderer::{ray_color, Background};

        let albedo = 0.8;
        let metallic = 0.5;
        let material = Arc::new(PbrMaterial {
            albedo: Color::new(albedo, albedo, albedo),
            metallic,
            clearcoat: 0.8,
            ..PbrMaterial::default()
        });
        let (world, probe) = planar_mirror_fixture(material.clone());
        let map = planar_mirror_map(&world);
        let normal = Vec3::new(0.0, 1.0, 0.0);
        let irradiance_over_pi = map.irradiance_scaled(probe, normal, 1.0).x;
        let expected_irradiance = 0.8 * 0.5;
        let irradiance = irradiance_over_pi * PI;
        println!("PBR floor incident irradiance: measured {irradiance:.6}, expected {expected_irradiance:.6}");
        assert!((irradiance / expected_irradiance - 1.0).abs() < 0.05,
            "mixed receiver incident irradiance {irradiance:.6}, expected {expected_irradiance:.6}");

        // Reuse the map with just the receiving plane to isolate the first
        // camera gather. There is no direct or indirect light in this fixture.
        let receiver = InfinitePlane::new(Vec3::default(), normal, 0.0, 0.0, material);
        let camera_ray = Ray::new(probe + normal, -normal);
        let lights = HittableList::new();
        let background = Background::Solid(Color::default());
        let maps = PhotonMaps::new(vec![map]);
        let mut rng = SmallRng::seed_from_u64(43);
        let samples = 20_000;
        let mut sum = 0.0;
        for _ in 0..samples {
            sum += f64::from(ray_color(&camera_ray, &receiver, &background, &lights, 1.0, Some(&maps), 1.0, 1, &mut rng).x);
        }
        let radiance = sum / f64::from(samples);
        let expected_radiance = f64::from(irradiance_over_pi * albedo * (1.0 - metallic));
        println!("PBR floor outgoing radiance: measured {radiance:.6}, expected {expected_radiance:.6}");
        assert!((radiance / expected_radiance - 1.0).abs() < 0.025,
            "mixed receiver outgoing radiance {radiance:.6}, expected {expected_radiance:.6}");
    }

    #[test]
    fn photon_maps_keep_environment_and_area_source_support_separate() {
        let point = Point3::new(0.0, 0.0, 0.0);
        let normal = Vec3::new(0.0, 1.0, 0.0);
        let env = PhotonMap::environment_photons_for_test(
            point, normal, Color::new(1.0, 2.0, 3.0), 0.5,
        );
        let quad_origin = Vec3::new(-1.0, 2.0, -1.0);
        let quad_u = Vec3::new(2.0, 0.0, 0.0);
        let quad_v = Vec3::new(0.0, 0.0, 2.0);
        let area = PhotonMap::single_area_photon_for_test(
            point, normal, Color::new(4.0, 5.0, 6.0), 0.5, 3,
            quad_origin, quad_u, quad_v,
        );
        let maps = PhotonMaps::new(vec![env, area]);

        let components: Vec<_> = maps.irradiance_by_source(point, normal, 1.0).collect();
        assert_eq!(components.len(), 2);
        assert_eq!(components[0].0, PhotonSourceId::Environment);
        assert_eq!(components[1].0, PhotonSourceId::AreaLight(3));
        let light_point = quad_origin + quad_u * 0.5 + quad_v * 0.5;
        assert_eq!(maps.emitter_sources_at(light_point), vec![PhotonSourceId::AreaLight(3)]);

        let sum = components.iter().fold(Color::default(), |acc, (_, c)| acc + *c);
        let combined = maps.irradiance_scaled(point, normal, 1.0);
        assert!((sum.x - combined.x).abs() < 1e-6);
        assert!((sum.y - combined.y).abs() < 1e-6);
        assert!((sum.z - combined.z).abs() < 1e-6);
    }

    #[test]
    fn photon_bounds_skip_proxy_and_forward_through_wrappers() {
        let plane = InfinitePlane::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), 0.0, 0.0, diffuse());
        assert!(plane.photon_bounds().is_none());
        assert!(plane.bounding_box().is_some()); // full bbox keeps the ±1e5 proxy

        // List: union of finite children only.
        let mut list = HittableList::new();
        list.add(plane);
        list.add(Sphere::new(Point3::new(3.0, 1.0, 0.0), 0.5, diffuse()));
        let bb = list.photon_bounds().unwrap();
        assert!((bb.min.x - 2.5).abs() < 1e-4 && (bb.max.x - 3.5).abs() < 1e-4);

        // Lone plane -> None (caller falls back to the DISK_R disk).
        let mut lone = HittableList::new();
        lone.add(InfinitePlane::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), 0.0, 0.0, diffuse()));
        assert!(lone.photon_bounds().is_none());

        // Wrappers forward the finite bounds.
        let t = Translate::new(Arc::new(Sphere::new(Point3::new(0.0, 1.0, 0.0), 0.5, diffuse())), Vec3::new(10.0, 0.0, 0.0));
        let bb = t.photon_bounds().unwrap();
        assert!((bb.min.x - 9.5).abs() < 1e-4 && (bb.max.x - 10.5).abs() < 1e-4);

        let s = UniformScale::new(Arc::new(Sphere::new(Point3::new(0.0, 1.0, 0.0), 0.5, diffuse())), 2.0);
        let bb = s.photon_bounds().unwrap();
        assert!((bb.max.x - 1.0).abs() < 1e-4 && (bb.min.y - 1.0).abs() < 1e-4); // centre y=1, r=0.5, x2
    }

    #[test]
    fn gem_scene_photon_map_is_populated_and_finite() {
        // Scene-level regression test: the tracked bench scene (checker floor +
        // two gem cuts, caustics on) must produce a populated, finite caustic map —
        // with the old plane-inclusive disk bounds it was essentially empty.
        let mut scene = crate::scene_file::load("scenes/bench.toml").unwrap();
        scene.rebuild_caustics();
        let pm = scene.photon_map.as_ref().expect("caustics enabled in bench.toml");
        // bench.toml: dusk sun through a window, small stones -> thousands of stored photons
        // (the regression this guards against was an essentially EMPTY map, ~0 nodes).
        assert!(pm.photon_count() > 1_000, "caustic map suspiciously empty: {}", pm.photon_count());
        for map in pm.iter_maps() {
            for nd in &map.nodes {
                assert!(nd.power[0].is_finite() && nd.power[1].is_finite() && nd.power[2].is_finite());
                assert!(nd.pos[0].is_finite() && nd.pos[1].is_finite() && nd.pos[2].is_finite());
            }
        }
        // Floor point right under the bench diamond (girdle centre [0, 1.30, 2.5]):
        // positive, finite irradiance.
        let irr = pm.irradiance_scaled(Point3::new(0.0, 0.0, 2.5), Vec3::new(0.0, 1.0, 0.0), 1.0);
        assert!(irr.x.is_finite() && irr.x > 0.0, "expected caustic light under the gem, got {irr:?}");
    }

    #[test]
    fn photon_disk_hugs_real_geometry_in_plane_scenes() {
        // Infinite floor + small glass sphere above it: the emission disk must be
        // sized from the sphere only, so ~all photons hit the sphere and, after one
        // specular bounce, land on the floor as stored caustic photons.  With the
        // old plane-inclusive bounds the disk radius was ~50 and the hit fraction
        // ~(0.87/50)^2 ~ 3e-4, i.e. an essentially empty caustic map.
        let mut list = HittableList::new();
        list.add(InfinitePlane::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), 0.0, 0.0, diffuse()));
        list.add(Sphere::new(Point3::new(0.0, 1.0, 0.0), 0.5, Arc::new(Dielectric { ir: 1.5 })));
        let world = BvhTree::from_list(list);

        let bb = world.photon_bounds().expect("finite geometry present");
        assert!(bb.max.x - bb.min.x < 2.0, "photon disk bounds must hug the sphere");
        assert!(world.bounding_box().unwrap().max.x > 1.0e4, "full bbox still has the plane proxy");

        let map = PhotonMap::build_seeded(&world, Vec3::new(0.0, 1.0, 0.0), Color::new(10.0, 10.0, 10.0), 20_000, 0.5, true, 0);
        assert!(map.nodes.len() > 2_000,
                "expected most photons to reach the floor via the glass sphere, got {}", map.nodes.len());
    }
}

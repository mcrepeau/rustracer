use std::sync::Arc;
use crate::animation::AnimationData;
use crate::camera::SceneCameraParams;
use crate::hittable::{Hittable, HittableList};
use crate::photon::{PhotonMap, PhotonMaps, PhotonSourceId};
use crate::renderer::{Background, sun_solid_angle};
use crate::vec3::{Color, Point3, Vec3};

#[inline]
fn physical_sun_irradiance(radiance: Color) -> Color {
    radiance * sun_solid_angle()
}

fn allocate_photons(
    total: u32,
    sources: &[PhotonSourceId],
    overrides: &[(PhotonSourceId, u32)],
) -> Result<Vec<u32>, String> {
    if total == 0 || sources.is_empty() {
        return if overrides.is_empty() { Ok(Vec::new()) }
               else { Err("photon weights require an enabled map with active sources and a positive budget".into()) };
    }

    let source_count = sources.len() as u32;
    if overrides.is_empty() {
        // Preserve the existing split, including its minimum of one photon
        // per source when the requested budget is smaller than the list.
        let total = total.max(source_count);
        return Ok((0..source_count)
            .map(|slot| total / source_count + u32::from(slot < total % source_count))
            .collect());
    }
    if total < source_count {
        return Err("weighted allocation needs at least one photon per active source".into());
    }
    let mut weights = vec![None; sources.len()];
    for &(source, weight) in overrides {
        let slot = sources.iter().position(|&candidate| candidate == source)
            .ok_or_else(|| format!("photon weight specified for inactive source '{source}'"))?;
        if weight == 0 {
            return Err(format!("photon weight for '{source}' must be positive"));
        }
        if weights[slot].replace(weight).is_some() {
            return Err(format!("multiple photon weights for source '{source}'"));
        }
    }

    // Reserve one photon per source, then distribute whole shares and give
    // the remaining photons to the largest fractional shares in source order.
    let available = u64::from(total - source_count);
    let sum: u64 = weights.iter().map(|weight| u64::from(weight.unwrap_or(1))).sum();
    let mut counts = Vec::with_capacity(sources.len());
    let mut remainders = Vec::with_capacity(sources.len());
    for (slot, weight) in weights.into_iter().enumerate() {
        let share = available * u64::from(weight.unwrap_or(1));
        counts.push(1 + (share / sum) as u32);
        remainders.push((slot, share % sum));
    }
    let left = total - counts.iter().sum::<u32>();
    remainders.sort_by_key(|&(slot, fraction)| (std::cmp::Reverse(fraction), slot));
    for (slot, _) in remainders.into_iter().take(left as usize) {
        counts[slot] += 1;
    }
    Ok(counts)
}

pub struct SceneData {
    pub world:          Arc<dyn Hittable>,
    pub lights:         HittableList,
    pub background:     Background,
    pub name:           &'static str,
    pub cam_init:       SceneCameraParams,
    pub max_samples:    u32,
    /// Enable caustic photon mapping for this scene.
    pub enable_caustics: bool,
    /// Configured quad area lights, retained as independent photon emitters.
    pub caustic_quads:         Vec<CausticQuad>,
    /// Photon gather radius in world units.  Must match the scene's spatial
    /// scale: ~0.15 for unit-scale scenes, ~10 for 0–555 coordinate scenes.
    pub caustic_gather_radius: f32,
    /// Total photon budget shared across active caustic emitters.
    pub caustic_num_photons: u32,
    /// Weights authored in the scene for its photon emitters.
    pub caustic_weights: Vec<(PhotonSourceId, u32)>,
    /// Caustic photon map, rebuilt after every sun-direction change when enabled.
    pub photon_map:      Option<Arc<PhotonMaps>>,
    /// Camera animation; `None` for static scenes.
    pub animation:       Option<AnimationData>,
}

#[derive(Clone, Copy)]
pub struct CausticQuad {
    pub source_index: usize,
    pub origin: Point3,
    pub u: Vec3,
    pub v: Vec3,
    pub color: Color,
}

impl SceneData {
    fn caustic_sun_direction(&self) -> Option<Vec3> {
        match &self.background {
            Background::Physical { sun_dir, .. } if sun_dir.y > 0.0 => Some(*sun_dir),
            _ => None,
        }
    }

    pub(crate) fn active_caustic_sources(&self) -> Vec<PhotonSourceId> {
        if !self.enable_caustics || self.caustic_num_photons == 0 {
            return Vec::new();
        }
        self.caustic_sources(self.caustic_sun_direction().is_some())
    }

    fn caustic_sources(&self, include_sun: bool) -> Vec<PhotonSourceId> {
        include_sun.then_some(PhotonSourceId::Sun).into_iter()
            .chain(self.background.env().map(|_| PhotonSourceId::Environment))
            .chain(self.caustic_quads.iter().map(|quad| PhotonSourceId::AreaLight(quad.source_index)))
            .collect()
    }

    pub(crate) fn validate_caustic_weights(&self) -> Result<(), String> {
        if self.caustic_weights.is_empty() {
            return Ok(());
        }
        // The authored sun can become active when its elevation changes.
        let sources = self.caustic_sources(matches!(&self.background, Background::Physical { .. }));
        let budget = if self.enable_caustics && self.caustic_num_photons > 0 {
            self.caustic_num_photons
        } else {
            sources.len() as u32
        };
        allocate_photons(budget, &sources, &self.caustic_weights).map(|_| ())
    }

    /// Rebuild only the photon map, reusing the current world BVH.
    /// Call this after sun-direction changes.
    pub fn rebuild_caustics(&mut self) {
        self.rebuild_caustics_with_power_clamp(true);
    }

    /// Rebuild with optional photon-power clipping. Disable clipping for a
    /// high-variance reference estimate of caustic energy.
    pub fn rebuild_caustics_with_power_clamp(&mut self, clamp_power: bool) {
        self.rebuild_caustics_with_power_clamp_and_seed(clamp_power, 0, None)
            .expect("scene photon allocation was validated at load");
    }

    /// Rebuild maps with an explicit random seed for convergence studies.
    pub fn rebuild_caustics_with_power_clamp_and_seed(
        &mut self, clamp_power: bool, seed: u64, override_weights: Option<&[(PhotonSourceId, u32)]>,
    ) -> Result<Vec<(PhotonSourceId, u32)>, String> {
        if !self.enable_caustics {
            self.photon_map = None;
            return if override_weights.is_none() { Ok(Vec::new()) }
                   else { Err("photon weights require caustics to be enabled in the scene".into()) };
        }
        let r   = self.caustic_gather_radius;
        let n   = self.caustic_num_photons;
        let world = Arc::clone(&self.world);
        let sun = self.caustic_sun_direction();
        let env = self.background.env();
        let sources = self.caustic_sources(sun.is_some());
        let authored_weights;
        let weights = match override_weights {
            Some(weights) => weights,
            None if n == 0 => &[],
            None => {
                authored_weights = self.caustic_weights.iter().copied()
                    .filter(|(source, _)| sources.contains(source)).collect::<Vec<_>>();
                &authored_weights
            }
        };
        let counts = allocate_photons(n, &sources, weights)?;
        if counts.is_empty() {
            self.photon_map = None;
            return Ok(Vec::new());
        }

        // Each source's photon power is normalized by its own allocated count.
        let mut budgets = counts.iter().copied();
        let mut source_budget = || budgets.next().expect("one budget per source");

        let mut maps = Vec::with_capacity(sources.len());
        if let Some(sun_dir) = sun {
            let sun_irradiance = physical_sun_irradiance(self.background.eval(sun_dir));
            maps.push(PhotonMap::build_seeded(
                world.as_ref(), sun_dir, sun_irradiance, source_budget(), r, clamp_power, seed,
            ));
        }
        if let Some(em) = env {
            maps.push(PhotonMap::build_env_seeded(
                world.as_ref(), em, source_budget(), r, clamp_power, seed,
            ));
        }
        for quad in &self.caustic_quads {
            maps.push(PhotonMap::build_from_quad_seeded(
                world.as_ref(), quad.source_index, quad.origin, quad.u, quad.v,
                quad.color, source_budget(), r, clamp_power, seed,
            ));
        }
        self.photon_map = Some(Arc::new(PhotonMaps::new(maps)));
        Ok(sources.into_iter().zip(counts).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photon_allocation_preserves_total_and_gives_each_source_support() {
        let env = PhotonSourceId::Environment;
        let key = PhotonSourceId::AreaLight(0);
        let fill = PhotonSourceId::AreaLight(1);
        let sources = [env, key, fill];
        assert_eq!(allocate_photons(8, &sources, &[]).unwrap(), vec![3, 3, 2]);
        assert_eq!(allocate_photons(15, &sources, &[(env, 4), (key, 3)]).unwrap(), vec![7, 6, 2]);
        assert_eq!(allocate_photons(3, &sources, &[(env, u32::MAX)]).unwrap(), vec![1, 1, 1]);
        let counts = allocate_photons(u32::MAX, &sources, &[(env, u32::MAX), (key, u32::MAX)]).unwrap();
        assert_eq!(counts.iter().sum::<u32>(), u32::MAX);
        assert!(counts.iter().all(|&count| count > 0));
    }

    #[test]
    fn photon_allocation_rejects_invalid_weights() {
        let env = PhotonSourceId::Environment;
        let key = PhotonSourceId::AreaLight(0);
        let sources = [env, key];
        assert!(allocate_photons(100, &sources, &[(env, 0)]).is_err());
        assert!(allocate_photons(100, &sources, &[(env, 1), (env, 2)]).is_err());
        assert!(allocate_photons(100, &sources, &[(PhotonSourceId::Sun, 2)]).is_err());
        assert!(allocate_photons(1, &sources, &[(env, 1)]).is_err());
    }

    #[test]
    fn solar_disc_power_is_radiance_integrated_over_its_solid_angle() {
        let omega = sun_solid_angle();
        assert!((omega - 6.77858e-5).abs() < 2.0e-10, "unexpected solar-disc solid angle: {omega}");

        let radiance = Color::new(2.0, 4.0, 8.0);
        let irradiance = physical_sun_irradiance(radiance);
        assert!((irradiance.x - 1.355716e-4).abs() < 1.0e-9, "red: {irradiance:?}");
        assert!((irradiance.y - 2.711432e-4).abs() < 2.0e-9, "green: {irradiance:?}");
        assert!((irradiance.z - 5.422862e-4).abs() < 4.0e-9, "blue: {irradiance:?}");
    }
}

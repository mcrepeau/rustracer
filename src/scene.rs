use std::sync::Arc;
use crate::animation::AnimationData;
use crate::camera::SceneCameraParams;
use crate::hittable::{Hittable, HittableList};
use crate::photon::{PhotonMap, PhotonMaps};
use crate::renderer::{Background, sun_solid_angle};
use crate::vec3::{Color, Point3, Vec3};

#[inline]
fn physical_sun_irradiance(radiance: Color) -> Color {
    radiance * sun_solid_angle()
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
    /// Rebuild only the photon map, reusing the current world BVH.
    /// Call this after sun-direction changes.
    pub fn rebuild_caustics(&mut self) {
        self.rebuild_caustics_with_power_clamp(true);
    }

    /// Rebuild with optional photon-power clipping. Disable clipping for a
    /// high-variance reference estimate of caustic energy.
    pub fn rebuild_caustics_with_power_clamp(&mut self, clamp_power: bool) {
        self.rebuild_caustics_with_power_clamp_and_seed(clamp_power, 0);
    }

    /// Rebuild maps with an explicit random seed for convergence studies.
    pub fn rebuild_caustics_with_power_clamp_and_seed(&mut self, clamp_power: bool, seed: u64) {
        if !self.enable_caustics {
            self.photon_map = None;
            return;
        }
        let r   = self.caustic_gather_radius;
        let n   = self.caustic_num_photons;
        let world = Arc::clone(&self.world);
        let sun = match &self.background {
            Background::Physical { sun_dir, .. } if sun_dir.y > 0.0 => {
                let radiance = self.background.eval(*sun_dir);
                Some((*sun_dir, physical_sun_irradiance(radiance)))
            }
            _ => None,
        };
        let env = self.background.env();
        let source_count = usize::from(sun.is_some())
            + usize::from(env.is_some())
            + self.caustic_quads.len();
        if n == 0 || source_count == 0 {
            self.photon_map = None;
            return;
        }

        // `num_photons` is the total scene budget. Split it evenly between
        // active emitters so adding lights does not multiply map-build cost.
        // Each source's photon power is normalized by its own allocated count.
        let budget = n.max(source_count as u32);
        let base_count = budget / source_count as u32;
        let remainder = budget % source_count as u32;
        let mut source_slot = 0u32;
        let mut source_budget = || {
            let count = base_count + u32::from(source_slot < remainder);
            source_slot += 1;
            count
        };

        let mut maps = Vec::with_capacity(source_count);
        if let Some((sun_dir, sun_irradiance)) = sun {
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

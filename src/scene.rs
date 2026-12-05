use std::sync::Arc;
use crate::animation::AnimationData;
use crate::camera::SceneCameraParams;
use crate::hittable::{Hittable, HittableList};
use crate::photon::PhotonMap;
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
    /// Area-light emitter for the photon map when `Background` is not
    /// `Physical` or `EnvMap` (sampled by luminance).  Fields: (origin, U-extent, V-extent, emission colour).
    pub caustic_quad:          Option<(Point3, Vec3, Vec3, Color)>,
    /// Photon gather radius in world units.  Must match the scene's spatial
    /// scale: ~0.15 for unit-scale scenes, ~10 for 0–555 coordinate scenes.
    pub caustic_gather_radius: f32,
    /// Number of photons to trace when building the caustic map.
    pub caustic_num_photons: u32,
    /// Caustic photon map, rebuilt after every sun-direction change when enabled.
    pub photon_map:      Option<Arc<PhotonMap>>,
    /// Camera animation; `None` for static scenes.
    pub animation:       Option<AnimationData>,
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
        if !self.enable_caustics { return; }
        let r   = self.caustic_gather_radius;
        let n   = self.caustic_num_photons;
        let world = Arc::clone(&self.world);
        if let Background::Physical { sun_dir, .. } = &self.background {
            let sun_dir = *sun_dir;
            if sun_dir.y <= 0.0 {
                // The physical sky's sun NEE is disabled below the horizon;
                // do not build a photon map from a non-solar sky sample.
                self.photon_map = None;
                return;
            }
            // The path tracer models the sun as a finite uniform-radiance disc.
            // Convert its center radiance to direct-normal irradiance so photon
            // power matches the integral used by sun NEE: E = L * solid_angle.
            // Photon directions still use the disc center, so this is a point-sun
            // approximation for caustic geometry, with the correct integrated power.
            let sun_radiance = self.background.eval(sun_dir);
            let sun_irradiance = physical_sun_irradiance(sun_radiance);
            self.photon_map = Some(Arc::new(
                PhotonMap::build(world.as_ref(), sun_dir, sun_irradiance, n, r, clamp_power)
            ));
        } else if let Some(em) = self.background.env() {
            // Env map is the only light source: emit photons with directions
            // importance-sampled from the env map's luminance CDF, so they
            // concentrate on the real bright sources (softboxes) with the right
            // per-photon power — a single fixed direction can land between
            // softboxes and carry almost no power.
            self.photon_map = Some(Arc::new(
                PhotonMap::build_env(world.as_ref(), em, n, r, clamp_power)
            ));
        } else if let Some((origin, u, v, color)) = self.caustic_quad {
            self.photon_map = Some(Arc::new(
                PhotonMap::build_from_quad(world.as_ref(), origin, u, v, color, n, r, clamp_power)
            ));
        }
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

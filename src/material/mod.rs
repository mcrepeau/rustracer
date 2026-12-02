//! Material families, split from the former single-file material.rs.
//!
//! `pub use` re-exports keep every `crate::material::...` path stable;
//! Lambertian (the basic diffuse BRDF) lives here.

mod shared;

mod dielectric;
mod lights;
mod metal;
mod pbr;
mod volumetric;

pub use dielectric::{Dielectric, SpectralDielectric};
pub use lights::{BlackbodyLight, DiffuseLight};
pub use metal::{SpectralMetal, SpectralMetalVariant};
pub use pbr::PbrMaterial;
pub use volumetric::{PearlMaterial, SSSMaterial, clear_pearl_sun_dir, set_pearl_sun_dir};
pub(crate) use shared::fresnel_dielectric;  // renderer: k-wavelength bundle split

use std::f32::consts::PI;
use rand::RngCore;
use crate::hittable::{HitRecord, Material, ScatterRecord};
use crate::ray::Ray;
use crate::texture::Texture;
use crate::vec3::{Color, Point3};

pub struct Lambertian {
    pub texture: Texture,
}

impl Material for Lambertian {
    fn scatter(&self, r_in: &Ray, rec: &HitRecord<'_>, _rng: &mut dyn RngCore) -> Option<ScatterRecord> {
        let albedo = self.texture.value(rec.u, rec.v, rec.p);
        // Direction is overridden by the PDF in ray_color; normal is a harmless placeholder.
        Some(ScatterRecord { attenuation: albedo, ray: Ray::scatter_from(rec.p, rec.normal, r_in), skip_pdf: false })
    }

    fn scattering_pdf(&self, _r_in: &Ray, rec: &HitRecord<'_>, scattered: &Ray) -> f32 {
        let cosine = rec.normal.dot(scattered.direction.unit());
        (cosine / PI).max(0.0)
    }
    fn albedo_hint(&self, u: f32, v: f32, p: Point3) -> Color { self.texture.value(u, v, p) }
    fn can_receive_caustics(&self) -> bool { true }
}



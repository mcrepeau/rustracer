//! Physically-based conductors: SpectralMetal with per-wavelength complex
//! IOR (Johnson & Christy data via crate::spectrum). Shares the GGX
//! microfacet sampling toolkit from shared.rs.

use rand::{Rng, RngCore};
use super::shared::*;
use crate::hittable::{HitRecord, Material, ScatterRecord};
use crate::ray::Ray;
use crate::spectrum::{copper_ior, fresnel_conductor, gold_ior, silver_ior, spectral_to_rgb};
use crate::vec3::{Color, Vec3};
#[cfg(feature = "denoise")]
use crate::vec3::Point3;

/// Which metal to use for `SpectralMetal`.
#[derive(Clone, Copy, Debug)]
pub enum SpectralMetalVariant { Gold, Copper, Silver }

impl SpectralMetalVariant {
    fn ior_at(self, lambda_nm: f32) -> (f32, f32) {
        match self {
            Self::Gold   => gold_ior(lambda_nm),
            Self::Copper => copper_ior(lambda_nm),
            Self::Silver => silver_ior(lambda_nm),
        }
    }
}

/// Physically-based conductor using spectral complex IOR (n + ik) sampled at
/// the hero wavelength.
///
/// On the first spectral bounce `spectral_to_rgb(λ)` is folded in (SpectralDielectric deliberately does not, to keep downstream diffuse white) so brightness encodes the full spectral Fresnel.
/// Subsequent bounces scale the RGB triple by the scalar F(λ), which is
/// equivalent to multiplying spectral power by F at the same wavelength.
///
/// Data: Johnson & Christy (1972), 380–680 nm, 25 nm grid.
pub struct SpectralMetal {
    pub variant:   SpectralMetalVariant,
    /// 0 = perfect mirror; higher values add a diffuse-sphere perturbation.
    pub roughness: f32,
    #[cfg(feature = "denoise")]
    avg_color:     Color,
}

impl SpectralMetal {
    pub fn new(variant: SpectralMetalVariant, roughness: f32) -> Self {
        #[cfg(feature = "denoise")]
        let avg_color = {
            const SAMPLES: usize = 13;
            let mut acc = Color::default();
            for i in 0..SAMPLES {
                let lam = 380.0 + i as f32 * 25.0;
                let (n, k) = variant.ior_at(lam);
                acc += spectral_to_rgb(lam) * fresnel_conductor(1.0, n, k);
            }
            acc / SAMPLES as f32
        };
        Self {
            variant,
            roughness,
            #[cfg(feature = "denoise")]
            avg_color,
        }
    }
}

impl Material for SpectralMetal {
    fn casts_caustics(&self) -> bool { true }
    fn scatter(&self, r_in: &Ray, rec: &HitRecord<'_>, rng: &mut dyn RngCore) -> Option<ScatterRecord> {
        let n     = rec.normal;
        let wo    = (-r_in.direction).unit();
        let cos_o = wo.dot(n);
        if cos_o <= 0.0 { return None; }

        let lambda = r_in.wavelength;

        // Sample outgoing direction and record cos(wo, h) for Fresnel.
        let (dir, cos_h) = if self.roughness == 0.0 {
            // Perfect mirror: half-vector = normal, so cos_h = cos_o.
            let wi = r_in.direction.unit().reflect(n);
            (wi, cos_o)
        } else {
            // GGX VNDF sampling (isotropic).
            let alpha  = (self.roughness * self.roughness).max(1e-4);
            let (t, b) = n.onb();
            let wo_ts  = Vec3::new(wo.dot(t), wo.dot(b), cos_o);
            let m_ts   = vndf_sample_aniso(wo_ts, alpha, alpha, rng.gen(), rng.gen());
            let m      = (t * m_ts.x + b * m_ts.y + n * m_ts.z).unit();
            let vo_h   = wo.dot(m).max(0.0);
            let wi     = (2.0 * vo_h * m - wo).unit();
            if wi.dot(n) <= 0.0 { return None; }
            (wi, vo_h)
        };

        if dir.dot(n) <= 0.0 { return None; }

        let (ior_n, ior_k) = self.variant.ior_at(lambda);
        let fresnel = fresnel_conductor(cos_h, ior_n, ior_k);

        // VNDF estimator weight: F x G2_hc/G1(wo) x energy compensation, where
        // G2_hc/G1(wo) = (1+Lam_o)/(1+Lam_o+Lam_i) <= 1.  Perfect mirror => 1.
        let weight = if self.roughness == 0.0 {
            1.0
        } else {
            let alpha = (self.roughness * self.roughness).max(1e-4);
            let lam_o = smith_lambda(cos_o, alpha);
            let lam_i = smith_lambda(dir.dot(n).max(0.0), alpha);
            ((1.0 + lam_o) / (1.0 + lam_o + lam_i)) * specular_energy_comp(cos_o, alpha)
        };

        let attenuation = if r_in.spectral_weighted {
            Color::new(fresnel * weight, fresnel * weight, fresnel * weight)
        } else {
            spectral_to_rgb(lambda) * (fresnel * weight)
        };
        let mut scattered = Ray::scatter_from(rec.p, dir, r_in);
        if !r_in.spectral_weighted { scattered.spectral_weighted = true; }

        Some(ScatterRecord { attenuation, ray: scattered, skip_pdf: true })
    }

    /// GGX BRDF × cos_i at direction `wi`, with spectral conductor Fresnel.
    /// Returns zero for smooth (roughness = 0) since the BRDF is a delta function.
    fn specular_brdf_cos(&self, r_in: &Ray, rec: &HitRecord<'_>, wi: Vec3) -> Color {
        if self.roughness == 0.0 { return Color::default(); }

        let n     = rec.normal;
        let wo    = (-r_in.direction).unit();
        let cos_o = wo.dot(n);
        let cos_i = wi.dot(n);
        if cos_o <= 0.0 || cos_i <= 0.0 { return Color::default(); }

        let h    = (wo + wi).unit();
        let wo_h = wo.dot(h).max(0.0);
        let h_n  = h.dot(n).max(0.0);

        let alpha = (self.roughness * self.roughness).max(1e-4);
        let d     = ggx_ndf(h_n, alpha);
        let lam_o = smith_lambda(cos_o, alpha);
        let lam_i = smith_lambda(cos_i, alpha);
        let g2    = smith_g2_height_correlated(lam_o, lam_i);

        let lambda = r_in.wavelength;
        let (ior_n, ior_k) = self.variant.ior_at(lambda);
        let fresnel = fresnel_conductor(wo_h, ior_n, ior_k);

        let val = d * fresnel * g2 / (4.0 * cos_o) * specular_energy_comp(cos_o, alpha);

        if r_in.spectral_weighted {
            Color::new(val, val, val)
        } else {
            spectral_to_rgb(lambda) * val
        }
    }

    /// VNDF sampling PDF for the scattered direction.
    /// Returns zero for smooth metals (delta function).
    fn specular_sampling_pdf(&self, r_in: &Ray, rec: &HitRecord<'_>, wi: Vec3) -> f32 {
        if self.roughness == 0.0 { return 0.0; }

        let n     = rec.normal;
        let wo    = (-r_in.direction).unit();
        let cos_o = wo.dot(n);
        if cos_o <= 0.0 || wi.dot(n) <= 0.0 { return 0.0; }

        let h   = (wo + wi).unit();
        let h_n = h.dot(n).max(0.0);

        let alpha = (self.roughness * self.roughness).max(1e-4);
        ggx_ndf(h_n, alpha) * smith_g1(cos_o, alpha) / (4.0 * cos_o)
    }

    #[cfg(feature = "denoise")]
    fn albedo_hint(&self, _u: f32, _v: f32, _p: Point3) -> Color { self.avg_color }
}


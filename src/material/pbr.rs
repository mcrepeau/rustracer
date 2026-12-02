//! Disney-style layered PBR material (GGX microfacets, clearcoat, sheen)
//! with image-map sampling; the GGX/Fresnel toolkit lives in shared.rs.

use std::f32::consts::PI;
use std::sync::Arc;
use image::RgbImage;
use rand::{Rng, RngCore};
use super::shared::*;
use crate::hittable::{HitRecord, Material, ScatterRecord, ShadingParams};
use crate::output::srgb_decode;
use crate::ray::Ray;
use crate::vec3::{Color, Point3, Vec3};

/// Returns the 2×2 bilinear neighbourhood for `(u, v)` in texel space.
/// Pixel centres are at half-integer positions; edges are clamped.
/// Output: `(x0, y0, x1, y1, tx, ty)` — blend weights `tx,ty ∈ [0,1]`.
fn bilinear_coords(img: &RgbImage, u: f32, v: f32) -> (u32, u32, u32, u32, f32, f32) {
    let u  = u.clamp(0.0, 1.0);
    let v  = 1.0 - v.clamp(0.0, 1.0);          // flip V: UV bottom-up, images top-down
    let fx = (u * img.width()  as f32 - 0.5).clamp(0.0, (img.width()  - 1) as f32);
    let fy = (v * img.height() as f32 - 0.5).clamp(0.0, (img.height() - 1) as f32);
    let x0 = fx as u32;
    let y0 = fy as u32;
    let x1 = (x0 + 1).min(img.width()  - 1);
    let y1 = (y0 + 1).min(img.height() - 1);
    (x0, y0, x1, y1, fx - x0 as f32, fy - y0 as f32)
}

fn sample_srgb(img: &RgbImage, u: f32, v: f32) -> Color {
    let (x0, y0, x1, y1, tx, ty) = bilinear_coords(img, u, v);
    let lin = srgb_decode;
    let px  = |x, y| { let p = img.get_pixel(x, y); Color::new(lin(p[0]), lin(p[1]), lin(p[2])) };
    let c0  = px(x0, y0) * (1.0 - tx) + px(x1, y0) * tx;
    let c1  = px(x0, y1) * (1.0 - tx) + px(x1, y1) * tx;
    c0 * (1.0 - ty) + c1 * ty
}

fn sample_linear(img: &RgbImage, u: f32, v: f32) -> f32 {
    let (x0, y0, x1, y1, tx, ty) = bilinear_coords(img, u, v);
    let px = |x, y| img.get_pixel(x, y)[0] as f32 / 255.0;
    let v0 = px(x0, y0) * (1.0 - tx) + px(x1, y0) * tx;
    let v1 = px(x0, y1) * (1.0 - tx) + px(x1, y1) * tx;
    v0 * (1.0 - ty) + v1 * ty
}

fn sample_rgb(img: &RgbImage, u: f32, v: f32) -> Color {
    let (x0, y0, x1, y1, tx, ty) = bilinear_coords(img, u, v);
    let px = |x, y| { let p = img.get_pixel(x, y); Color::new(p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0) };
    let c0 = px(x0, y0) * (1.0 - tx) + px(x1, y0) * tx;
    let c1 = px(x0, y1) * (1.0 - tx) + px(x1, y1) * tx;
    c0 * (1.0 - ty) + c1 * ty
}

/// Physically-based material using GGX microfacet specular + Lambertian diffuse.
///
/// All specular lobes are sampled from the Visible Normal Distribution Function
/// (VNDF, Heitz 2018).  At `anisotropy == 0`, ax = ay = α, which reduces exactly
/// to isotropic GGX — no branch needed.
///
/// Parameters:
/// - `albedo`: base colour — diffuse tint for dielectrics, F0 for metals.
/// - `roughness`: 0 = perfect mirror, 1 = fully diffuse specular (α = roughness²).
/// - `metallic`: 0 = dielectric (F0 ≈ 0.04, tinted diffuse), 1 = conductor (no diffuse).
/// - `anisotropy`: 0 = isotropic, 1 = maximum elongation (brushed-metal look).
/// - `anisotropy_angle`: rotates the highlight direction in the tangent plane (radians).
/// - `clearcoat`: weight of a smooth dielectric overcoat [0–1].
/// - `clearcoat_roughness`: roughness of the coat surface (default ~0.03).
/// - `film_thickness`: thin-film thickness in nm (0 = achromatic; 400–800 for vivid colours).
/// - `film_ior`: IOR of the thin film (default 1.5 for common dielectric coats).
/// - `sheen`: weight of the grazing-angle retroreflective lobe [0–1], for cloth and velvet.
/// - `sheen_tint`: 0 = white sheen, 1 = sheen tinted toward the base albedo (default 0.5).
/// - `emission`: RGB emission colour (linear); multiplied by `emission_strength`.
/// - `emission_strength`: scale factor for the emission (0 = dark, default).
/// - `albedo_tex / roughness_tex / metallic_tex / ao_tex`: optional image maps that override
///   the corresponding scalar fields when set. Albedo decoded sRGB→linear; others are linear.

/// Physically-based material using GGX microfacet specular + Lambertian diffuse.
///
/// All specular lobes are sampled from the Visible Normal Distribution Function
/// (VNDF, Heitz 2018).  At `anisotropy == 0`, ax = ay = α, which reduces exactly
/// to isotropic GGX — no branch needed.
///
/// Parameters:
/// - `albedo`: base colour — diffuse tint for dielectrics, F0 for metals.
/// - `roughness`: 0 = perfect mirror, 1 = fully diffuse specular (α = roughness²).
/// - `metallic`: 0 = dielectric (F0 ≈ 0.04, tinted diffuse), 1 = conductor (no diffuse).
/// - `anisotropy`: 0 = isotropic, 1 = maximum elongation (brushed-metal look).
/// - `anisotropy_angle`: rotates the highlight direction in the tangent plane (radians).
/// - `clearcoat`: weight of a smooth dielectric overcoat [0–1].
/// - `clearcoat_roughness`: roughness of the coat surface (default ~0.03).
/// - `film_thickness`: thin-film thickness in nm (0 = achromatic; 400–800 for vivid colours).
/// - `film_ior`: IOR of the thin film (default 1.5 for common dielectric coats).
/// - `sheen`: weight of the grazing-angle retroreflective lobe [0–1], for cloth and velvet.
/// - `sheen_tint`: 0 = white sheen, 1 = sheen tinted toward the base albedo (default 0.5).
/// - `emission`: RGB emission colour (linear); multiplied by `emission_strength`.
/// - `emission_strength`: scale factor for the emission (0 = dark, default).
/// - `albedo_tex / roughness_tex / metallic_tex / ao_tex`: optional image maps that override
///   the corresponding scalar fields when set. Albedo decoded sRGB→linear; others are linear.
pub struct PbrMaterial {
    pub albedo:              Color,
    pub roughness:           f32,
    pub metallic:            f32,
    pub anisotropy:          f32,
    pub anisotropy_angle:    f32,
    pub clearcoat:           f32,
    pub clearcoat_roughness: f32,
    pub film_thickness:      f32,
    pub film_ior:            f32,
    pub sheen:               f32,
    pub sheen_tint:          f32,
    pub emission:            Color,
    pub emission_strength:   f32,
    pub albedo_tex:          Option<Arc<RgbImage>>,
    pub roughness_tex:       Option<Arc<RgbImage>>,
    pub metallic_tex:        Option<Arc<RgbImage>>,
    pub ao_tex:              Option<Arc<RgbImage>>,
    pub normal_tex:          Option<Arc<RgbImage>>,
}

impl Default for PbrMaterial {
    fn default() -> Self {
        Self {
            albedo:              Color::new(0.8, 0.8, 0.8),
            roughness:           0.5,
            metallic:            0.0,
            anisotropy:          0.0,
            anisotropy_angle:    0.0,
            clearcoat:           0.0,
            clearcoat_roughness: 0.03,
            film_thickness:      0.0,
            film_ior:            1.5,
            sheen:               0.0,
            sheen_tint:          0.5,
            emission:            Color::default(),
            emission_strength:   0.0,
            albedo_tex:          None,
            roughness_tex:       None,
            metallic_tex:        None,
            ao_tex:              None,
            normal_tex:          None,
        }
    }
}

impl PbrMaterial {
    fn tbn_normal(&self, rec: &HitRecord<'_>) -> Vec3 {
        if let Some(tex) = &self.normal_tex {
            if rec.tangent.length_squared() > 1e-6 {
                let raw  = sample_rgb(tex, rec.u, rec.v);
                let ts_n = Vec3::new(raw.x * 2.0 - 1.0, raw.y * 2.0 - 1.0, raw.z * 2.0 - 1.0);
                let ng   = rec.normal;
                let t    = rec.tangent;
                let b    = ng.cross(t);
                let perturbed = t * ts_n.x + b * ts_n.y + ng * ts_n.z;
                // A texel of (0.5, 0.5, 0.5) maps to a zero tangent-space normal → 0/0 NaN.
                return if perturbed.length_squared() > 1e-12 { perturbed.unit() } else { rec.normal };
            }
        }
        rec.normal
    }

    fn albedo_at(&self, u: f32, v: f32) -> Color {
        let c = self.albedo_tex.as_ref().map_or(self.albedo, |t| sample_srgb(t, u, v));
        match &self.ao_tex {
            Some(ao) => c * sample_linear(ao, u, v),
            None     => c,
        }
    }
    fn roughness_at(&self, u: f32, v: f32) -> f32 {
        self.roughness_tex.as_ref().map_or(self.roughness, |t| sample_linear(t, u, v))
    }
    fn metallic_at(&self, u: f32, v: f32) -> f32 {
        self.metallic_tex.as_ref().map_or(self.metallic, |t| sample_linear(t, u, v))
    }

    /// Per-hit shading params, computed once and cached in the HitRecord.
    /// scatter / scattering_pdf / specular_* / shading_normal all read from here,
    /// so the texture maps are fetched once per hit instead of ~8-10 times per bounce.
    fn params<'a>(&self, rec: &'a HitRecord<'a>) -> &'a ShadingParams {
        rec.shading.get_or_init(|| ShadingParams {
            normal:    self.tbn_normal(rec),
            albedo:    self.albedo_at(rec.u, rec.v),
            roughness: self.roughness_at(rec.u, rec.v),
            metallic:  self.metallic_at(rec.u, rec.v),
        })
    }
}

impl Material for PbrMaterial {
    fn shading_normal(&self, rec: &HitRecord<'_>) -> Vec3 {
        self.params(rec).normal
    }

    fn scatter(&self, r_in: &Ray, rec: &HitRecord<'_>, rng: &mut dyn RngCore) -> Option<ScatterRecord> {
        let p     = self.params(rec);
        let n         = p.normal;
        let wo    = (-r_in.direction).unit();
        let cos_o = wo.dot(n);
        if cos_o <= 0.0 { return None; }

        let albedo    = p.albedo;
        let roughness = p.roughness;
        let metallic  = p.metallic;
        let alpha = (roughness * roughness).max(1e-4_f32);
        let f0    = Color::new(0.04, 0.04, 0.04) * (1.0 - metallic)
                  + albedo * metallic;

        // Clearcoat lobe: dielectric IOR 1.5 (F0 = 0.04), scaled by clearcoat weight.
        // The Fresnel at normal incidence is only ~4%, making the clearcoat very rarely
        // sampled and the individual contributions very bright — high variance.  We clamp
        // the sampling probability to a minimum of 12% × clearcoat while dividing the
        // weight by the same clamped value, so the mean is exactly preserved.
        let p_coat = if self.clearcoat > 1e-3 {
            (schlick(cos_o, 1.0 / 1.5_f32) * self.clearcoat).max(0.12 * self.clearcoat)
        } else {
            0.0
        };

        // Base specular probability from Fresnel at the view angle.
        let f_approx = schlick_color(cos_o, f0);
        let p_spec = if metallic > 0.999 {
            1.0_f32
        } else {
            f_approx.luminance().clamp(0.04, 0.9)
        };

        if rng.gen::<f32>() < p_coat {
            // ── Clearcoat specular (isotropic VNDF) ──────────────────────────
            let alpha_coat = (self.clearcoat_roughness * self.clearcoat_roughness).max(1e-4);
            let (t, b) = n.onb();
            let xi1: f32 = rng.gen();
            let xi2: f32 = rng.gen();

            let wo_ts = Vec3::new(wo.dot(t), wo.dot(b), cos_o);
            let m_ts  = vndf_sample_aniso(wo_ts, alpha_coat, alpha_coat, xi1, xi2);
            let m     = (t * m_ts.x + b * m_ts.y + n * m_ts.z).unit();

            let vo_h  = wo.dot(m).max(0.0);
            let wi    = (2.0 * vo_h * m - wo).unit();
            let cos_i = wi.dot(n);
            if cos_i <= 0.0 { return None; }

            let f_coat = schlick(vo_h, 1.0 / 1.5_f32) * self.clearcoat;
            let lam_o  = smith_lambda(cos_o, alpha_coat);
            let lam_i  = smith_lambda(cos_i, alpha_coat);
            let w_ggxc = ((1.0 + lam_o) / (1.0 + lam_o + lam_i)) * specular_energy_comp(cos_o, alpha_coat);

            let film = if self.film_thickness > 0.0 {
                nacre_color(vo_h, self.film_ior, self.film_thickness)
            } else {
                Color::new(1.0, 1.0, 1.0)
            };

            // VNDF weight: F_coat · film · (G2_hc/G1(wo) · comp) / p_coat
            Some(ScatterRecord {
                attenuation: film * (f_coat * w_ggxc / p_coat),
                ray:         Ray::scatter_from(rec.p, wi, r_in),
                skip_pdf:    true,
            })
        } else {
            // ── Base layer ────────────────────────────────────────────────────
            // All base weights divided by (1 − p_coat) for Russian-roulette correction.
            if rng.gen::<f32>() < p_spec {
                let xi1: f32 = rng.gen();
                let xi2: f32 = rng.gen();

                // Unified VNDF: ax = ay = α at anisotropy=0 is identical to isotropic GGX.
                // Disney convention: ax (tangent) = α/aspect (stretched), ay (bitangent) = α*aspect.
                let aspect = (1.0 - 0.9 * self.anisotropy.clamp(0.0, 1.0)).max(0.001_f32).sqrt();
                let ax = alpha / aspect;
                let ay = alpha * aspect;

                let (t0, b0) = n.onb();
                let (ca, sa) = (self.anisotropy_angle.cos(), self.anisotropy_angle.sin());
                let t = t0 * ca + b0 * sa;
                let b = b0 * ca - t0 * sa;

                let wo_ts = Vec3::new(wo.dot(t), wo.dot(b), cos_o);
                let m_ts  = vndf_sample_aniso(wo_ts, ax, ay, xi1, xi2);
                let m     = (t * m_ts.x + b * m_ts.y + n * m_ts.z).unit();

                let vo_h  = wo.dot(m).max(0.0);
                let wi    = (2.0 * vo_h * m - wo).unit();
                let cos_i = wi.dot(n);
                if cos_i <= 0.0 { return None; }

                let wi_ts = Vec3::new(wi.dot(t), wi.dot(b), cos_i);
                let lam_o = smith_lambda_aniso(cos_o, wo_ts.x, wo_ts.y, ax, ay);
                let lam_i = smith_lambda_aniso(cos_i, wi_ts.x, wi_ts.y, ax, ay);
                let w_ggx = ((1.0 + lam_o) / (1.0 + lam_o + lam_i)) * specular_energy_comp(cos_o, alpha);
                let f     = schlick_color(vo_h, f0);

                Some(ScatterRecord {
                    attenuation: f * w_ggx / (p_spec * (1.0 - p_coat)),
                    ray:         Ray::scatter_from(rec.p, wi, r_in),
                    skip_pdf:    true,
                })
            } else {
                // ── Diffuse Lambertian + Sheen ────────────────────────────────
                // skip_pdf: false — the integrator samples a cosine-weighted direction
                // and calls scattering_pdf(); rec.normal here is a throwaway placeholder.
                //
                // Sheen is a retroreflective grazing lobe for cloth/velvet (Disney 2012).
                // scattering_pdf() returns cos_i/π so attenuation must equal π × f_total:
                //   attenuation = albedo*(1−m) + π·sheen·C_sheen·F_H
                // where F_H = (1−cos_o)^5 uses the view angle as proxy for the half-angle,
                // correctly peaking at grazing incidence without requiring wi at scatter time.
                let sheen_attn = if self.sheen > 0.0 && metallic < 0.999 {
                    let luma = albedo.luminance();
                    let c_tint = if luma > 1e-6 { albedo / luma } else { Color::new(1.0, 1.0, 1.0) };
                    let sheen_color = Color::new(1.0, 1.0, 1.0) * (1.0 - self.sheen_tint) + c_tint * self.sheen_tint;
                    let f_h = (1.0 - cos_o).powi(5);
                    sheen_color * (self.sheen * (1.0 - metallic) * f_h * PI)
                } else {
                    Color::default()
                };
                Some(ScatterRecord {
                    attenuation: (albedo * (1.0 - metallic) + sheen_attn) / ((1.0 - p_spec) * (1.0 - p_coat)),
                    ray:         Ray::scatter_from(rec.p, rec.normal, r_in),
                    skip_pdf:    false,
                })
            }
        }
    }

    fn emitted(&self, _u: f32, _v: f32, _p: Point3) -> Color {
        self.emission * self.emission_strength
    }

    fn is_emissive(&self) -> bool {
        self.emission_strength > 0.0 && self.emission.luminance() > 0.0
    }

    fn scattering_pdf(&self, _r_in: &Ray, rec: &HitRecord<'_>, scattered: &Ray) -> f32 {
        let cosine = self.params(rec).normal.dot(scattered.direction.unit());
        (cosine / PI).max(0.0)
    }

    fn specular_brdf_cos(&self, r_in: &Ray, rec: &HitRecord<'_>, wi: Vec3) -> Color {
        let p     = self.params(rec);
        let n         = p.normal;
        let wo    = (-r_in.direction).unit();
        let cos_o = wo.dot(n);
        let cos_i = wi.dot(n);
        if cos_o <= 0.0 || cos_i <= 0.0 { return Color::default(); }

        let albedo    = p.albedo;
        let roughness = p.roughness;
        let metallic  = p.metallic;
        let h    = (wo + wi).unit();
        let wo_h = wo.dot(h).max(0.0);
        let h_n  = h.dot(n).max(0.0);
        let f0   = Color::new(0.04, 0.04, 0.04) * (1.0 - metallic)
                 + albedo * metallic;

        let mut result = Color::default();

        // Clearcoat lobe: film · D · F_coat · G2_hc / (4 · cos_o) · comp
        if self.clearcoat > 1e-3 {
            let alpha_coat = (self.clearcoat_roughness * self.clearcoat_roughness).max(1e-4);
            let d     = ggx_ndf(h_n, alpha_coat);
            let lam_o = smith_lambda(cos_o, alpha_coat);
            let lam_i = smith_lambda(cos_i, alpha_coat);
            let g2    = smith_g2_height_correlated(lam_o, lam_i);
            let f_c   = schlick(wo_h, 1.0 / 1.5_f32) * self.clearcoat;
            let film  = if self.film_thickness > 0.0 {
                nacre_color(wo_h, self.film_ior, self.film_thickness)
            } else {
                Color::new(1.0, 1.0, 1.0)
            };
            result += film * (d * f_c * g2 / (4.0 * cos_o) * specular_energy_comp(cos_o, alpha_coat));
        }

        // Base specular lobe: F · D · G2_hc / (4 · cos_o) · comp
        {
            let alpha  = (roughness * roughness).max(1e-4_f32);
            let aspect = (1.0 - 0.9 * self.anisotropy.clamp(0.0, 1.0)).max(0.001_f32).sqrt();
            let ax     = alpha / aspect;
            let ay     = alpha * aspect;
            let (t0, b0) = n.onb();
            let (ca, sa) = (self.anisotropy_angle.cos(), self.anisotropy_angle.sin());
            let t = t0 * ca + b0 * sa;
            let b = b0 * ca - t0 * sa;
            let h_ts  = Vec3::new(h.dot(t),  h.dot(b),  h_n);
            let wo_ts = Vec3::new(wo.dot(t), wo.dot(b), cos_o);
            let wi_ts = Vec3::new(wi.dot(t), wi.dot(b), cos_i);
            let d     = ggx_ndf_aniso(h_ts, ax, ay);
            let lam_o = smith_lambda_aniso(cos_o, wo_ts.x, wo_ts.y, ax, ay);
            let lam_i = smith_lambda_aniso(cos_i, wi_ts.x, wi_ts.y, ax, ay);
            let g2    = smith_g2_height_correlated(lam_o, lam_i);
            let f     = schlick_color(wo_h, f0);
            result += f * (d * g2 / (4.0 * cos_o) * specular_energy_comp(cos_o, alpha));
        }

        result
    }

    fn specular_sampling_pdf(&self, r_in: &Ray, rec: &HitRecord<'_>, wi: Vec3) -> f32 {
        let p     = self.params(rec);
        let n         = p.normal;
        let wo    = (-r_in.direction).unit();
        let cos_o = wo.dot(n);
        let cos_i = wi.dot(n);
        if cos_o <= 0.0 || cos_i <= 0.0 { return 0.0; }

        let albedo   = p.albedo;
        let roughness = p.roughness;
        let metallic  = p.metallic;
        let h   = (wo + wi).unit();
        let h_n = h.dot(n).max(0.0);
        let f0  = Color::new(0.04, 0.04, 0.04) * (1.0 - metallic)
                + albedo * metallic;

        let p_coat = if self.clearcoat > 1e-3 {
            (schlick(cos_o, 1.0 / 1.5_f32) * self.clearcoat).max(0.12 * self.clearcoat)
        } else { 0.0 };
        let f_approx = schlick_color(cos_o, f0);
        let p_spec   = if metallic > 0.999 { 1.0_f32 } else {
            f_approx.luminance().clamp(0.04, 0.9)
        };

        let mut pdf = 0.0;

        // Clearcoat VNDF pdf: p_coat · D · G1(wo) / (4 · cos_o)
        if self.clearcoat > 1e-3 {
            let alpha_coat = (self.clearcoat_roughness * self.clearcoat_roughness).max(1e-4);
            let d    = ggx_ndf(h_n, alpha_coat);
            let g1_o = smith_g1(cos_o, alpha_coat);
            pdf += p_coat * d * g1_o / (4.0 * cos_o);
        }

        // Base specular VNDF pdf: (1−p_coat)·p_spec · D · G1(wo) / (4 · cos_o)
        if (1.0 - p_coat) * p_spec > 1e-6 {
            let alpha  = (roughness * roughness).max(1e-4_f32);
            let aspect = (1.0 - 0.9 * self.anisotropy.clamp(0.0, 1.0)).max(0.001_f32).sqrt();
            let ax     = alpha / aspect;
            let ay     = alpha * aspect;
            let (t0, b0) = n.onb();
            let (ca, sa) = (self.anisotropy_angle.cos(), self.anisotropy_angle.sin());
            let t  = t0 * ca + b0 * sa;
            let b  = b0 * ca - t0 * sa;
            let h_ts  = Vec3::new(h.dot(t),  h.dot(b),  h_n);
            let wo_ts = Vec3::new(wo.dot(t), wo.dot(b), cos_o);
            let d     = ggx_ndf_aniso(h_ts, ax, ay);
            let g1_o  = smith_g1_aniso(cos_o, wo_ts.x, wo_ts.y, ax, ay);
            pdf += (1.0 - p_coat) * p_spec * d * g1_o / (4.0 * cos_o);
        }

        pdf
    }

    fn albedo_hint(&self, u: f32, v: f32, _p: Point3) -> Color { self.albedo_at(u, v) }
    fn can_receive_caustics(&self) -> bool { self.metallic < 0.999 }
}


#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::SmallRng;


    fn luma(c: Color) -> f32 { c.luminance() }

    // ── GGX NDF ──────────────────────────────────────────────────────────────

    #[test]
    fn ggx_ndf_integrates_to_one() {
        // ∫_hemisphere D(cos_h, α) · cos_h · dω = 1  for any α > 0.
        // Integrate analytically over φ (gives 2π) and numerically over θ ∈ [0, π/2].
        for &alpha in &[0.1f32, 0.3, 0.7, 1.0] {
            let n       = 1000usize;
            let d_theta = std::f32::consts::FRAC_PI_2 / n as f32;
            let mut sum = 0.0f64;
            for i in 0..n {
                let theta = (i as f32 + 0.5) * d_theta;
                let cos_h = theta.cos();
                let sin_h = theta.sin();
                sum += ggx_ndf(cos_h, alpha) as f64
                    * cos_h as f64
                    * sin_h as f64
                    * d_theta as f64
                    * 2.0 * std::f64::consts::PI;
            }
            assert!((sum - 1.0).abs() < 0.01,
                "GGX NDF integral at α={alpha} = {sum:.4} (expected 1.0)");
        }
    }

    // ── Smith G1 ─────────────────────────────────────────────────────────────

    #[test]
    fn smith_g1_is_in_unit_range() {
        for &alpha in &[0.01f32, 0.1, 0.3, 0.5, 0.8, 1.0] {
            for &cos_theta in &[0.01f32, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0] {
                let g = smith_g1(cos_theta, alpha);
                assert!(g >= 0.0 && g <= 1.0,
                    "smith_g1({cos_theta}, {alpha}) = {g:.4} is outside [0, 1]");
            }
        }
    }

    #[test]
    fn smith_g1_smooth_limit_is_one() {
        // At α→0 (perfectly smooth surface): G1 = 2cos / (cos + sqrt(α²+(1−α²)cos²)) → 1.
        for &cos_theta in &[0.1f32, 0.5, 0.9, 1.0] {
            let g = smith_g1(cos_theta, 1e-6);
            assert!((g - 1.0).abs() < 1e-4,
                "smooth G1(cos={cos_theta}, α≈0) = {g:.5} (expected 1.0)");
        }
    }

    // ── White furnace (PbrMaterial) ───────────────────────────────────────────

    // Calls scatter() n times at normal incidence and returns the mean attenuation luminance.
    // For metallic paths (skip_pdf=true), attenuation is already the full Monte Carlo weight.
    fn white_furnace_mean(mat: &PbrMaterial, n: usize, rng: &mut SmallRng) -> f64 {
        let ray = Ray::new(
            Point3::new(0.0, 0.0, -1.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        let rec = HitRecord {
            p:          Point3::new(0.0, 0.0, 0.0),
            normal:     Vec3::new(0.0, 0.0, -1.0), // outward normal faces toward ray origin
            mat,
            t: 1.0, u: 0.0, v: 0.0,
            front_face: true,
            tangent:    Vec3::default(),
            shading:    std::sync::OnceLock::new(),
        };
        let mut sum = 0.0f64;
        for _ in 0..n {
            // A None scatter terminates the path and contributes 0, so the furnace
            // albedo averages over ALL attempts (not just successful ones).
            if let Some(sr) = mat.scatter(&ray, &rec, rng) {
                sum += luma(sr.attenuation) as f64;
            }
        }
        sum / n as f64
    }

    #[test]
    fn white_furnace_metallic_no_energy_gain() {
        // Height-correlated G2 + 1/E_ss compensation should make the white furnace
        // return ~1 at every roughness (separable G2 gave ~0.5-0.65 at r=0.9).
        // MC noise + LUT error allow a few % either way, but never real gain.
        for &roughness in &[0.1f32, 0.5, 0.9] {
            let mat = PbrMaterial {
                albedo:    Color::new(1.0, 1.0, 1.0),
                metallic:  1.0,
                roughness,
                clearcoat: 0.0,
                sheen:     0.0,
                ..PbrMaterial::default()
            };
            let mut rng  = SmallRng::seed_from_u64(42);
            let mean = white_furnace_mean(&mat, 8000, &mut rng);
            assert!(mean > 0.85 && mean <= 1.0 + 0.05,
                "white metallic furnace (roughness={roughness}) mean={mean:.4} -- expected ~1.0");
        }
    }

    #[test]
    fn smith_lambda_equals_inverse_g1_minus_one() {
        for &alpha in &[0.01f32, 0.1, 0.5, 1.0] {
            for &c in &[0.05f32, 0.3, 0.7, 1.0] {
                let lam = smith_lambda(c, alpha);
                let g1  = smith_g1(c, alpha);
                assert!((lam - (1.0 / g1 - 1.0)).abs() < 1e-5,
                    "Lambda != 1/G1 - 1 at c={c}, a={alpha}: {lam} vs {}", 1.0 / g1 - 1.0);
            }
        }
    }

    #[test]
    fn g2_height_correlated_dominates_separable() {
        // 1/(1+Lo+Li) >= 1/((1+Lo)(1+Li)) = G1o*G1i  since Lo*Li >= 0.
        for &alpha in &[0.05f32, 0.3, 1.0] {
            for &co in &[0.2f32, 0.6, 1.0] {
                for &ci in &[0.2f32, 0.6, 1.0] {
                    let lo = smith_lambda(co, alpha);
                    let li = smith_lambda(ci, alpha);
                    let g2_hc = smith_g2_height_correlated(lo, li);
                    let g2_sep = smith_g1(co, alpha) * smith_g1(ci, alpha);
                    assert!(g2_hc >= g2_sep - 1e-6 && g2_hc <= 1.0 + 1e-6,
                        "G2_hc={g2_hc} vs G2_sep={g2_sep} at a={alpha} co={co} ci={ci}");
                }
            }
        }
    }

    #[test]
    fn e_lut_is_unit_interval_and_comp_bounded() {
        for &mu in &[0.02f32, 0.25, 0.5, 0.9, 1.0] {
            for &alpha in &[0.01f32, 0.25, 0.7, 1.0] {
                let e = e_ss_lut(mu, alpha);
                assert!(e > 0.0 && e <= 1.0 + 1e-4, "E_ss({mu},{alpha}) = {e}");
                let c = specular_energy_comp(mu, alpha);
                assert!(c >= 1.0 - 1e-6 && c <= 10.0, "comp({mu},{alpha}) = {c}");
            }
        }
        // smooth limit: E -> 1 as alpha -> 0
        assert!(e_ss_lut(1.0, 0.001) > 0.99, "E_ss(1, tiny alpha) should be ~1");
    }

    #[test]
    fn rough_white_metal_recovers_energy_via_compensation() {
        // r=0.9 white metal in a furnace: separable Smith gave ~0.55; with
        // height-correlated G2 + 1/E_ss compensation it must be near 1.
        let mat = PbrMaterial {
            albedo:    Color::new(1.0, 1.0, 1.0),
            metallic:  1.0,
            roughness: 0.9,
            clearcoat: 0.0,
            sheen:     0.0,
            ..PbrMaterial::default()
        };
        let mut rng = SmallRng::seed_from_u64(7);
        let mean = white_furnace_mean(&mat, 20000, &mut rng);
        assert!(mean > 0.9, "rough white metal furnace mean={mean:.4} -- energy not recovered");
    }

    #[test]
    fn white_furnace_smooth_metallic_is_nearly_lossless() {
        // At low roughness and normal incidence, G1(wi)≈1, so E[F·G1]≈1.
        // A mirror-like white metal should return almost all incident energy.
        let mat = PbrMaterial {
            albedo:    Color::new(1.0, 1.0, 1.0),
            metallic:  1.0,
            roughness: 0.05,
            clearcoat: 0.0,
            sheen:     0.0,
            ..PbrMaterial::default()
        };
        let mut rng  = SmallRng::seed_from_u64(123);
        let mean = white_furnace_mean(&mat, 8000, &mut rng);
        assert!(mean > 0.95, "smooth white metallic furnace mean={mean:.4} -- too lossy");
        assert!(mean <= 1.0 + 0.05, "smooth white metallic furnace mean={mean:.4} -- energy gain");
    }

}

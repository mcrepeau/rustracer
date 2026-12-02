//! Shared optics toolkit used across material families: exact Fresnel and
//! the dielectric boundary sampler, the GGX/microfacet sampling and
//! energy-compensation helpers, and the thin-film nacre spectral integral.

use std::f32::consts::PI;
use std::sync::{LazyLock, OnceLock};
use rand::{Rng, RngCore};
use crate::hittable::HitRecord;
use crate::ray::Ray;
use crate::spectrum::spectral_to_rgb;
use crate::vec3::{Color, Vec3};


#[inline]
pub(crate) fn schlick(cosine: f32, ref_idx: f32) -> f32 {
    let b  = (1.0 - ref_idx) / (1.0 + ref_idx);
    let r0 = b * b;
    let u  = 1.0 - cosine;
    r0 + (1.0 - r0) * (u * u * u * u * u)
}

/// Exact unpolarised Fresnel reflectance for a dielectric boundary.
/// `eta` = η_i/η_t (IOR ratio, incident over transmitted) and `cos_theta_i` is the
/// cosine of the incident angle measured in the *incident* medium — correct on
/// both sides of the boundary, unlike Schlick applied with the ratio.
/// Returns 1.0 when the transmitted angle is beyond the critical angle (TIR).
#[inline]
pub(crate) fn fresnel_dielectric(cos_theta_i: f32, eta: f32) -> f32 {
    let sin2_i = (1.0 - cos_theta_i * cos_theta_i).max(0.0);
    let sin2_t = eta * eta * sin2_i;
    if sin2_t >= 1.0 { return 1.0; } // total internal reflection
    let cos_t = (1.0 - sin2_t).sqrt();
    let rs = (eta * cos_theta_i - cos_t) / (eta * cos_theta_i + cos_t);
    let rp = (eta * cos_t - cos_theta_i) / (eta * cos_t + cos_theta_i);
    (rs * rs + rp * rp) * 0.5
}

/// Dielectric boundary scatter shared by all glass-like materials.
/// Returns `(exit_direction, reflected)` where `reflected` is true for TIR
/// or Fresnel reflection and false for refraction.
#[inline]
pub(crate) fn dielectric_boundary(ior: f32, r_in: &Ray, rec: &HitRecord<'_>, rng: &mut dyn RngCore) -> (Vec3, bool) {
    let ratio     = if rec.front_face { 1.0 / ior } else { ior };
    let unit      = r_in.direction.unit();
    let cos_theta = (-unit).dot(rec.normal).min(1.0);
    let sin_theta = (1.0 - cos_theta * cos_theta).sqrt();
    // Exact Fresnel (Rs/Rp) instead of Schlick: Schlick with the IOR ratio used the
    // wrong-side angle on exit and is off by up to ~0.04 near grazing incidence.
    let reflected = ratio * sin_theta > 1.0 || fresnel_dielectric(cos_theta, ratio) > rng.gen::<f32>();
    let direction = if reflected {
        unit.reflect(rec.normal)
    } else {
        // TIR already ruled out above; unwrap_or_else handles floating-point
        // edge cases where sin_theta rounds just under the TIR threshold.
        unit.refract(rec.normal, ratio).unwrap_or_else(|| unit.reflect(rec.normal))
    };
    (direction, reflected)
}

// ── GGX / PBR helpers ─────────────────────────────────────────────────────────

/// Schlick Fresnel with a colored F0 (supports metal tints).
#[inline]
pub(crate) fn schlick_color(cos_theta: f32, f0: Color) -> Color {
    let u = (1.0 - cos_theta).max(0.0);
    let t = u * u * u * u * u;
    f0 + (Color::new(1.0, 1.0, 1.0) - f0) * t
}

/// Smith G1 term for isotropic GGX.
#[inline]
pub(crate) fn smith_g1(cos_theta: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let c2 = cos_theta * cos_theta;
    2.0 * cos_theta / (cos_theta + (a2 + (1.0 - a2) * c2).sqrt())
}

/// Smith G1 for anisotropic GGX.
/// `tx` / `ty` are dot(v, tangent) / dot(v, bitangent); `cos_theta` = dot(v, normal).
#[inline]
pub(crate) fn smith_g1_aniso(cos_theta: f32, tx: f32, ty: f32, ax: f32, ay: f32) -> f32 {
    let denom = cos_theta + (cos_theta*cos_theta + ax*ax*tx*tx + ay*ay*ty*ty).sqrt();
    (2.0 * cos_theta / denom.max(1e-6)).clamp(0.0, 1.0)
}

/// Smith Lambda for isotropic GGX: Lambda = 1/G1 - 1 = (sqrt(1 + a^2 tan^2(th)) - 1) / 2.
#[inline]
pub(crate) fn smith_lambda(cos_theta: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let c2 = cos_theta * cos_theta;
    ((a2 + (1.0 - a2) * c2).sqrt() - cos_theta) / (2.0 * cos_theta)
}

/// Smith Lambda for anisotropic GGX.
#[inline]
pub(crate) fn smith_lambda_aniso(cos_theta: f32, tx: f32, ty: f32, ax: f32, ay: f32) -> f32 {
    ((cos_theta*cos_theta + ax*ax*tx*tx + ay*ay*ty*ty).sqrt() - cos_theta) / (2.0 * cos_theta)
}

/// Height-correlated Smith G2 (Heitz 2014): G2(wo, wi) = 1 / (1 + Lambda(wo) + Lambda(wi)).
/// Unlike the separable G1(wo)*G1(wi), this does not double-count masking-shadowing,
/// which is where most of the high-roughness energy loss comes from.
#[inline]
pub(crate) fn smith_g2_height_correlated(lam_o: f32, lam_i: f32) -> f32 {
    1.0 / (1.0 + lam_o + lam_i)
}

// -- Single-scattering energy LUT -------------------------------------------------
// E_ss(mu, alpha) = directional albedo of WHITE GGX with height-correlated G2,
// estimated once by deterministic VNDF Monte Carlo and bilinearly sampled.
// The specular lobe is multiplied by 1/E_ss (Kulla-Conty-style energy
// compensation, applied identically in the BRDF and the VNDF weight so MIS
// stays consistent) so a white furnace returns ~1 at every roughness.

const E_N_MU: usize = 64;
const E_N_ALPHA: usize = 64;

fn build_e_lut() -> [[f32; E_N_ALPHA]; E_N_MU] {
    use rand::SeedableRng;
    use rand::rngs::SmallRng;
    let mut lut = [[1.0f32; E_N_ALPHA]; E_N_MU];
    // 64x64 jittered (stratified) VNDF samples per texel: far lower variance than
    // pure MC at the same sample count, so the compensation factor stays accurate.
    const G: usize = 64;
    for i in 0..E_N_MU {
        let mu = (i as f32 + 0.5) / E_N_MU as f32;
        for j in 0..E_N_ALPHA {
            let alpha = ((j as f32 + 0.5) / E_N_ALPHA as f32).max(1e-3);
            let mut rng = SmallRng::seed_from_u64((i * E_N_ALPHA + j) as u64 + 0x9E3779B9);
            let wo_ts = Vec3::new(0.0, 0.0, mu);
            let lam_o = smith_lambda(mu, alpha);
            let mut sum = 0.0f64;
            for k in 0..G {
                for l in 0..G {
                    let xi1 = (k as f32 + rng.gen::<f32>()) / G as f32;
                    let xi2 = (l as f32 + rng.gen::<f32>()) / G as f32;
                    let m_ts  = vndf_sample_aniso(wo_ts, alpha, alpha, xi1, xi2);
                    let vo_h  = wo_ts.dot(m_ts).max(0.0);
                    let wi_ts = 2.0 * vo_h * m_ts - wo_ts;
                    if wi_ts.z <= 0.0 { continue; }
                    let lam_i = smith_lambda(wi_ts.z, alpha);
                    // VNDF estimator weight at F = 1: G2_hc/G1(wo) = (1+lam_o)/(1+lam_o+lam_i)
                    sum += ((1.0 + lam_o) / (1.0 + lam_o + lam_i)) as f64;
                }
            }
            lut[i][j] = (sum / (G * G) as f64) as f32;
        }
    }
    lut
}

static E_LUT: LazyLock<[[f32; E_N_ALPHA]; E_N_MU]> = LazyLock::new(build_e_lut);

/// Bilinear sample of E_ss(mu_o, alpha).
pub(crate) fn e_ss_lut(mu_o: f32, alpha: f32) -> f32 {
    let x = (mu_o.clamp(0.0, 1.0) * E_N_MU as f32 - 0.5).clamp(0.0, (E_N_MU - 1) as f32);
    let y = (alpha.clamp(0.0, 1.0) * E_N_ALPHA as f32 - 0.5).clamp(0.0, (E_N_ALPHA - 1) as f32);
    let i0 = x as usize;
    let j0 = y as usize;
    let i1 = (i0 + 1).min(E_N_MU - 1);
    let j1 = (j0 + 1).min(E_N_ALPHA - 1);
    let fx = x - i0 as f32;
    let fy = y - j0 as f32;
    let e00 = E_LUT[i0][j0];
    let e10 = E_LUT[i1][j0];
    let e01 = E_LUT[i0][j1];
    let e11 = E_LUT[i1][j1];
    (e00 * (1.0 - fx) + e10 * fx) * (1.0 - fy) + (e01 * (1.0 - fx) + e11 * fx) * fy
}

/// Multi-scatter energy-compensation factor for the GGX lobe: 1/E_ss(mu_o, alpha),
/// clamped so grazing angles cannot blow up the VNDF weight.
#[inline]
pub(crate) fn specular_energy_comp(mu_o: f32, alpha: f32) -> f32 {
    (1.0 / e_ss_lut(mu_o, alpha).max(0.05)).min(10.0)
}

/// Sample a microfacet normal from the anisotropic GGX VNDF (Heitz 2018).
/// `wo_ts` is the outgoing direction in tangent space (z = dot(wo, n) > 0).
/// Returns the microfacet normal in tangent space.
#[inline]
pub(crate) fn vndf_sample_aniso(wo_ts: Vec3, ax: f32, ay: f32, xi1: f32, xi2: f32) -> Vec3 {
    // Stretch wo into an isotropic hemisphere
    let wh = Vec3::new(ax * wo_ts.x, ay * wo_ts.y, wo_ts.z).unit();

    // Orthonormal basis around wh (T1 perpendicular to wh in the xy-plane)
    let len = (wh.x * wh.x + wh.y * wh.y).sqrt();
    let t1 = if len > 1e-6 {
        Vec3::new(-wh.y / len, wh.x / len, 0.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let t2 = wh.cross(t1);

    // Sample the projected area of the hemisphere cap (Heitz 2018, Algorithm 2)
    let a  = 1.0 / (1.0 + wh.z);
    let r  = xi1.sqrt();
    let (p1, p2) = if xi2 < a {
        let phi = xi2 / a * PI;
        (r * phi.cos(), r * phi.sin())
    } else {
        let phi = PI + (xi2 - a) / (1.0 - a) * PI;
        (r * phi.cos(), r * phi.sin() * wh.z)
    };

    // Compose sample on the unit hemisphere
    let p3 = (1.0 - p1*p1 - p2*p2).max(0.0).sqrt();
    let nh  = t1 * p1 + t2 * p2 + wh * p3;

    // Unstretch → microfacet normal in tangent space
    Vec3::new(ax * nh.x, ay * nh.y, nh.z.max(0.0)).unit()
}


/// Isotropic GGX NDF: D(cos_h, α) = α² / (π · (1 + cos²_h · (α²−1))²).
#[inline]
pub(crate) fn ggx_ndf(cos_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = 1.0 + cos_h * cos_h * (a2 - 1.0);
    a2 / (PI * denom * denom).max(1e-12)
}

/// Anisotropic GGX NDF in tangent space.
#[inline]
pub(crate) fn ggx_ndf_aniso(h_ts: Vec3, ax: f32, ay: f32) -> f32 {
    let hx = h_ts.x / ax;
    let hy = h_ts.y / ay;
    let d  = hx * hx + hy * hy + h_ts.z * h_ts.z;
    1.0 / (PI * ax * ay * d * d).max(1e-12)
}


// Precomputed LUT for the nacre spectral integral over OPD.
//
// nacre_color's raw output (before the grazing blend) depends only on the
// optical path difference OPD = 2·n·d·cos(θ_t), not on the individual
// (film_ior, film_thickness, cos_theta) parameters.  We table-ise that
// 65-iteration integral once over OPD ∈ [0, 2500 nm] at 256 steps (~10 nm
// per step, far finer than the ~800 nm colour-beat period) and look it up
// with linear interpolation.  Cost drops from ~65 trig ops to 1 lerp.

const NACRE_LUT_SIZE: usize  = 256;
const NACRE_OPD_MAX:  f32    = 2500.0; // nm — covers film thicknesses up to ~850 nm

static NACRE_LUT: OnceLock<Vec<Color>> = OnceLock::new();

pub(crate) fn nacre_lut() -> &'static [Color] {
    NACRE_LUT.get_or_init(|| {
        (0..NACRE_LUT_SIZE).map(|i| {
            let opd = i as f32 / (NACRE_LUT_SIZE - 1) as f32 * NACRE_OPD_MAX;
            let mut color = Color::default();
            let mut lambda = 380.0_f32;
            while lambda <= 700.01 {
                let irid = 0.5 * (1.0 + (2.0 * PI * opd / lambda).cos());
                color += spectral_to_rgb(lambda) * irid;
                lambda += 5.0;
            }
            color / 65.0
        }).collect()
    })
}

/// Thin-film interference colour evaluated via the precomputed OPD LUT.
///
/// OPD = 2·n·d·cos(θ_t) is computed from the parameters, then looked up in
/// `NACRE_LUT` with linear interpolation.  A grazing blend toward (0.5,0.5,0.5)
/// mimics the many-beam suppression of real nacre at oblique angles.
#[inline]
pub(crate) fn nacre_color(cos_theta: f32, film_ior: f32, film_thickness_nm: f32) -> Color {
    let sin_sq = (1.0 - cos_theta * cos_theta).max(0.0);
    let cos_t  = (1.0 - sin_sq / (film_ior * film_ior)).max(0.0).sqrt();
    let opd    = 2.0 * film_ior * film_thickness_nm * cos_t;

    // LUT lookup with linear interpolation.
    let lut = nacre_lut();
    let t   = (opd / NACRE_OPD_MAX).clamp(0.0, 1.0) * (NACRE_LUT_SIZE - 1) as f32;
    let lo  = t as usize;
    let hi  = (lo + 1).min(NACRE_LUT_SIZE - 1);
    let raw = lut[lo] * (1.0 - (t - lo as f32)) + lut[hi] * (t - lo as f32);

    // Grazing blend: suppress saturation toward white luster at oblique angles.
    let blend = cos_theta.powf(0.5);
    raw * blend + Color::new(0.5, 0.5, 0.5) * (1.0 - blend)
}


//! Participating-media materials: subsurface scattering (SSS) and the
//! thin-film nacre PearlMaterial with its pearl sun-direction context.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::f32::consts::PI;
use rand::{Rng, RngCore};
use super::shared::*;
use crate::hittable::{HitRecord, Material, ScatterRecord};
use crate::ray::Ray;
use crate::vec3::{Color, Point3, Vec3};
use crate::volume::hg_sample;

/// Translucent marble: glass boundary with volumetric multiple scattering inside.
///
/// Entering rays refract normally (IOR).  While inside, each path segment samples
/// a free-path distance from `Exp(density)`.  If a scatter occurs before the exit
/// surface, the path deflects via the Henyey-Greenstein phase function and the
/// throughput is tinted by `albedo` (one event's worth of colour absorption).
/// Otherwise the ray refracts out through the far surface.
///
/// This produces the characteristic soft glow of jade and glass marbles: light
/// enters from a wide cone, diffuses over a few scattering lengths, and exits
/// smoothly from a spread of surface points.
///
/// - `albedo` — per-scatter albedo (single-scatter tint, also the RR survival colour).
/// - `sigma_a` — Beer-Lambert absorption coefficient (per unit length, per channel).
///   Applied exponentially to every free path: `T = exp(-σ_a · L)`.  Zero = no
///   absorption beyond per-scatter tinting.  For r=0.15 marbles a value around 2–4
///   gives T ≈ 0.4–0.6 over a full diameter, producing rich saturated glass colour.
/// - `density` — σ_t (events per unit length).  For radius-0.15 marbles,
///   `density ≈ 7` gives ≈2 scatters per diameter traversal.
/// - `g` — anisotropy (0 = isotropic; ~0.3 suits glass inclusions).
pub struct SSSMaterial {
    pub albedo:   Color,
    pub sigma_a:  Color,
    pub ior:      f32,
    pub density:  f32,
    pub g:        f32,
}

/// Per-channel Beer-Lambert transmittance over path length `t`.
#[inline]
fn beer_lambert(sigma_a: Color, t: f32) -> Color {
    Color::new(
        (-sigma_a.x * t).exp(),
        (-sigma_a.y * t).exp(),
        (-sigma_a.z * t).exp(),
    )
}

impl Material for SSSMaterial {
    fn scatter(&self, r_in: &Ray, rec: &HitRecord<'_>, rng: &mut dyn RngCore) -> Option<ScatterRecord> {
        let unit = r_in.direction.unit();

        // Inside the medium: check for scatter before the exit surface.
        if !rec.front_face && self.density > 0.0 {
            let path_length = (rec.p - r_in.origin).length();
            let t_scat      = -(rng.gen::<f32>().max(1e-9).ln()) / self.density;
            if t_scat < path_length {
                // Scatter event: tint by albedo + Beer-Lambert absorption up to scatter point.
                let p_scat  = r_in.origin + unit * t_scat;
                let new_dir = hg_sample(unit, self.g, rng);
                return Some(ScatterRecord {
                    attenuation: self.albedo * beer_lambert(self.sigma_a, t_scat),
                    ray:         Ray::scatter_from(p_scat, new_dir, r_in),
                    skip_pdf:    true,
                });
            }
            // Unscattered exit: apply Beer-Lambert over the full traversed path.
            let (direction, _) = dielectric_boundary(self.ior, r_in, rec, rng);
            return Some(ScatterRecord {
                attenuation: beer_lambert(self.sigma_a, path_length),
                ray:         Ray::scatter_from(rec.p, direction, r_in),
                skip_pdf:    true,
            });
        }

        // Entry boundary (or density == 0): standard Fresnel, no absorption yet.
        let (direction, _) = dielectric_boundary(self.ior, r_in, rec, rng);
        Some(ScatterRecord {
            attenuation: Color::new(1.0, 1.0, 1.0),
            ray:         Ray::scatter_from(rec.p, direction, r_in),
            skip_pdf:    true,
        })
    }

    fn albedo_hint(&self, _u: f32, _v: f32, _p: Point3) -> Color { self.albedo }
}

/// Returns the 2×2 bilinear neighbourhood for `(u, v)` in texel space.
/// Pixel centres are at half-integer positions; edges are clamped.

// ── Pearl sun-direction context ───────────────────────────────────────────────
// The renderer sets this once per frame (before the parallel tile pass) so that
// PearlMaterial::scatter can add a nacre highlight from the sun's incident angle.
// PEARL_SUN_ACTIVE gates all reads: any call path that doesn't set the direction
// first (photon tracing, unit tests) receives None from pearl_sun_dir() and the
// sun highlight is simply omitted — no stale data is used.
// Relaxed ordering is correct: the write happens-before par_iter_mut fires, and
// a one-frame lag on the read side is imperceptible.

static PEARL_SUN_X: AtomicU32 = AtomicU32::new(0);
static PEARL_SUN_Y: AtomicU32 = AtomicU32::new(0x3F80_0000); // f32 1.0
static PEARL_SUN_Z: AtomicU32 = AtomicU32::new(0);
static PEARL_SUN_ACTIVE: AtomicBool = AtomicBool::new(false);

pub fn set_pearl_sun_dir(dir: Vec3) {
    PEARL_SUN_X.store(dir.x.to_bits(), Ordering::Relaxed);
    PEARL_SUN_Y.store(dir.y.to_bits(), Ordering::Relaxed);
    PEARL_SUN_Z.store(dir.z.to_bits(), Ordering::Relaxed);
    // Release: ensures X/Y/Z writes are visible to any thread that observes ACTIVE=true.
    PEARL_SUN_ACTIVE.store(true, Ordering::Release);
}

pub fn clear_pearl_sun_dir() {
    PEARL_SUN_ACTIVE.store(false, Ordering::Relaxed);
}

#[inline]
fn pearl_sun_dir() -> Option<Vec3> {
    // Acquire: pairs with the Release store in set_pearl_sun_dir, guaranteeing X/Y/Z are visible.
    if PEARL_SUN_ACTIVE.load(Ordering::Acquire) {
        Some(Vec3::new(
            f32::from_bits(PEARL_SUN_X.load(Ordering::Relaxed)),
            f32::from_bits(PEARL_SUN_Y.load(Ordering::Relaxed)),
            f32::from_bits(PEARL_SUN_Z.load(Ordering::Relaxed)),
        ))
    } else {
        None
    }
}

/// Smooth, aperiodic noise in [−1, 1] — three sine waves at golden-ratio
/// spaced frequencies so the pattern never visibly tiles.
/// Caller scales `p` by `film_scale` to control patch size.
#[inline]
fn oil_noise(p: Point3) -> f32 {
    let a = (p.x * 1.618_f32 + p.z).sin();
    let b = (p.z * 1.618_f32 - p.x).sin();
    let c = (p.x * 0.618_f32 + p.y + p.z).sin();
    (a + b + c) * (1.0 / 3.0)
}

/// Pearl surface material: thin-film nacre iridescence over a Lambertian body.
///
/// Fresnel reflection at the air-nacre interface is tinted by thin-film
/// interference (the "orient") whose colour shifts through the spectrum as the
/// viewing angle changes — rose-pink at perpendicular, cycling through blue and
/// green at oblique angles.  The transmitted fraction scatters diffusely with
/// the pearl's body colour.
pub struct PearlMaterial {
    /// Body colour (cream/white for Akoya, golden for South Sea, black for Tahitian).
    pub base_color:       Color,
    /// Effective nacre IOR.  Average of aragonite (~1.68) and organic (~1.44)
    /// layers; ~1.56 gives a typical Akoya orient cycle.
    pub ior:              f32,
    /// Nacre platelet thickness in **nanometres** (natural pearls: 380–600 nm).
    pub film_thickness:   f32,
    /// How strongly the orient tints the diffuse body colour [0–1].
    pub orient_strength:  f32,
    /// Spatial frequency of the thickness variation (oil-spill pattern).
    pub film_scale:       f32,
    /// GGX roughness of the pearl luster (0 = mirror, 0.05 = soft Akoya sheen).
    pub luster_roughness: f32,
}

impl PearlMaterial {
    fn luster_probability(&self, cos_o: f32) -> f32 {
        schlick(cos_o, 1.0 / self.ior).max(0.10)
    }
}

impl Material for PearlMaterial {
    fn scatter(&self, r_in: &Ray, rec: &HitRecord<'_>, rng: &mut dyn RngCore) -> Option<ScatterRecord> {
        let n         = rec.normal;
        let wo        = (-r_in.direction).unit();
        let cos_theta = wo.dot(n).clamp(0.0, 1.0);

        let varied = self.film_thickness + oil_noise(rec.p * self.film_scale) * 150.0;
        // Boost the luster sampling probability to a minimum of 10% to reduce the
        // variance caused by near-zero Fresnel at normal incidence (~5% for IOR 1.56).
        // The weight (f_h / f) adjusts inversely, so the mean is exactly preserved.
        let f = self.luster_probability(cos_theta);

        // Illumination angle: governs the nacre glow on the diffuse path.
        // OPD is set when light enters the aragonite platelet stack, so this
        // component shifts with the sun position, not the camera angle.
        let cos_illumin = match pearl_sun_dir() {
            Some(sun) => n.dot(sun).clamp(0.0, 1.0),
            None      => cos_theta,
        };

        if rng.gen::<f32>() < f {
            // ── GGX luster: view-dependent thin-film iridescence (VNDF) ──────
            let (t, b)    = n.onb();
            let alpha_l   = (self.luster_roughness * self.luster_roughness).max(1e-4);
            let xi1: f32  = rng.gen();
            let xi2: f32  = rng.gen();

            let wo_ts = Vec3::new(wo.dot(t), wo.dot(b), cos_theta);
            let m_ts  = vndf_sample_aniso(wo_ts, alpha_l, alpha_l, xi1, xi2);
            let m     = (t * m_ts.x + b * m_ts.y + n * m_ts.z).unit();

            let vo_h  = wo.dot(m).max(0.0);
            let wi    = (2.0 * vo_h * m - wo).unit();
            let cos_i = wi.dot(n);
            if cos_i <= 0.0 { return None; }

            let f_h    = schlick(vo_h, 1.0 / self.ior);
            let g1_wi  = smith_g1(cos_i, alpha_l);
            let orient = nacre_color(vo_h, self.ior, varied);

            // VNDF weight: orient · F · G1(wi), divided by RR probability f.
            let attenuation = orient * (f_h * g1_wi / f);
            Some(ScatterRecord {
                attenuation,
                ray:      Ray::scatter_from(rec.p, wi, r_in),
                skip_pdf: true,
            })
        } else {
            // ── Diffuse nacre glow: illumination-angle thin film ──────────────
            // Colour is set by how light enters the platelet stack → shifts with
            // sun movement, not camera orbit.  Existing behaviour preserved.
            let orient = nacre_color(cos_illumin, self.ior, varied);
            let s      = self.orient_strength;
            let tinted = self.base_color * (orient * s + Color::new(1.0, 1.0, 1.0) * (1.0 - s));
            Some(ScatterRecord {
                // Divide by (1−f): the diffuse path is selected with probability (1−f),
                // so we must weight up to compensate for Russian roulette.
                attenuation: tinted * (1.0 / (1.0 - f)),
                ray:         Ray::scatter_from(rec.p, n, r_in),
                skip_pdf:    false,
            })
        }
    }

    fn scattering_pdf(&self, _r_in: &Ray, rec: &HitRecord<'_>, scattered: &Ray) -> f32 {
        (rec.normal.dot(scattered.direction.unit()) / PI).max(0.0)
    }

    fn specular_brdf_cos(&self, r_in: &Ray, rec: &HitRecord<'_>, wi: Vec3) -> Color {
        let n     = rec.normal;
        let wo    = (-r_in.direction).unit();
        let cos_o = wo.dot(n).clamp(0.0, 1.0);
        let cos_i = wi.dot(n);
        if cos_i <= 0.0 { return Color::default(); }

        let h     = (wo + wi).unit();
        let wo_h  = wo.dot(h).max(0.0);
        let h_n   = h.dot(n).max(0.0);
        let alpha = (self.luster_roughness * self.luster_roughness).max(1e-4);
        let d     = ggx_ndf(h_n, alpha);
        let g1_o  = smith_g1(cos_o, alpha);
        let g1_i  = smith_g1(cos_i, alpha);
        let f_h   = schlick(wo_h, 1.0 / self.ior);
        let varied = self.film_thickness + oil_noise(rec.p * self.film_scale) * 150.0;
        let orient = nacre_color(wo_h, self.ior, varied);
        orient * (d * f_h * g1_o * g1_i / (4.0 * cos_o))
    }

    fn specular_sampling_pdf(&self, r_in: &Ray, rec: &HitRecord<'_>, wi: Vec3) -> f32 {
        let n     = rec.normal;
        let wo    = (-r_in.direction).unit();
        let cos_o = wo.dot(n).clamp(0.0, 1.0);
        let cos_i = wi.dot(n);
        if cos_i <= 0.0 { return 0.0; }

        let h     = (wo + wi).unit();
        let h_n   = h.dot(n).max(0.0);
        let f     = self.luster_probability(cos_o);
        let alpha = (self.luster_roughness * self.luster_roughness).max(1e-4);
        let d     = ggx_ndf(h_n, alpha);
        let g1_o  = smith_g1(cos_o, alpha);
        f * d * g1_o / (4.0 * cos_o)
    }

    fn albedo_hint(&self, _u: f32, _v: f32, _p: Point3) -> Color { self.base_color }
    fn can_receive_caustics(&self) -> bool { true }

    fn caustic_deposit_weight(&self, ray: &Ray, rec: &HitRecord<'_>) -> f32 {
        let cos_o = (-ray.direction).unit().dot(rec.normal).clamp(0.0, 1.0);
        1.0 / (1.0 - self.luster_probability(cos_o))
    }
}


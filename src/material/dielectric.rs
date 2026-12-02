//! Dielectrics: constant-IOR glass and the dispersive hero-wavelength
//! SpectralDielectric (gems). Exact Fresnel and boundary sampling live
//! in shared.rs.

use rand::RngCore;
use super::shared::*;
use crate::hittable::{HitRecord, Material, ScatterRecord};
use crate::ray::Ray;
use crate::spectrum::{cauchy_ior, spectral_fire_rgb};
use crate::vec3::Color;


pub struct Dielectric {
    pub ir: f32,
}

impl Material for Dielectric {
    fn casts_caustics(&self) -> bool { true }
    fn scatter(&self, r_in: &Ray, rec: &HitRecord<'_>, rng: &mut dyn RngCore) -> Option<ScatterRecord> {
        let (direction, _) = dielectric_boundary(self.ir, r_in, rec, rng);
        Some(ScatterRecord { attenuation: Color::new(1.0, 1.0, 1.0), ray: Ray::scatter_from(rec.p, direction, r_in), skip_pdf: true })
    }
}

/// Dispersive dielectric using a continuous hero-wavelength model.
///
/// The ray carries a wavelength λ ∈ [380, 700] nm sampled once per path.
/// At each boundary event the IOR is evaluated via the Cauchy equation
/// n(λ) = B + C/λ² (λ in μm), so refracted rays bend by a
/// wavelength-dependent angle -- smooth spectral dispersion (rainbows, diamond
/// fire) without the coarse R/G/B bands of a 3-channel approach.  On the first
/// spectral bounce the luminance-weighted CMF tint `spectral_fire_rgb(λ)` is
/// folded into the throughput (then `spectral_weighted` stays set), so
/// transmitted light carries the hero wavelength's colour: the gem shows fire
/// and its caustics are rainbow.  Averaged over λ the tint is white (per-channel
/// normalised), so energy is conserved.  External Fresnel reflection keeps
/// weight (1,1,1) — Fresnel is nearly achromatic and carries no dispersion.
///
/// Cauchy parameters for common materials (B, C in μm²):
/// - Crown glass:  cauchy_b ≈ 1.507, cauchy_c ≈ 0.00375
/// - Dense flint:  cauchy_b ≈ 1.612, cauchy_c ≈ 0.00950
/// - Diamond:      cauchy_b ≈ 2.395, cauchy_c ≈ 0.00585
///
/// `absorption` is a per-unit-length Beer-Lambert coefficient (RGB, scene units).
/// Applied once per interior segment — accumulates correctly across TIR bounces.
/// `[0,0,0]` = clear glass. Example: `[0.05, 0.01, 0.0]` gives an amber tint
/// that deepens with thickness.
pub struct SpectralDielectric {
    pub cauchy_b:   f32,
    pub cauchy_c:   f32,
    pub absorption: Color,
}

impl Default for SpectralDielectric {
    fn default() -> Self {
        Self { cauchy_b: 1.5, cauchy_c: 0.0, absorption: Color::new(0.0, 0.0, 0.0) }
    }
}

impl Material for SpectralDielectric {
    fn casts_caustics(&self) -> bool { true }
    fn dispersive_cauchy(&self) -> Option<(f32, f32)> { Some((self.cauchy_b, self.cauchy_c)) }
    fn scatter(&self, r_in: &Ray, rec: &HitRecord<'_>, rng: &mut dyn RngCore) -> Option<ScatterRecord> {
        let ior = cauchy_ior(r_in.wavelength, self.cauchy_b, self.cauchy_c);
        let (direction, reflected) = dielectric_boundary(ior, r_in, rec, rng);

        // Dispersion is directional (Cauchy) and chromatic: on the first *refracted*
        // bounce, fold the luminance-weighted CMF tint spectral_fire_rgb(λ) into the
        // throughput — that is what makes the hero wavelength visible as fire (the
        // photon map picks up the same attenuation, so caustics through the gem are
        // rainbow too).  External reflection stays white: Fresnel is nearly
        // achromatic and a reflected ray is not dispersed.  The flag is set only
        // when the tint was applied, so the weight lands exactly once per path
        // (SpectralMetal pattern).
        let mut attenuation = Color::new(1.0, 1.0, 1.0);
        let mut tinted = false;
        if !r_in.spectral_weighted && !reflected {
            attenuation = spectral_fire_rgb(r_in.wavelength);
            tinted = true;
        }

        // Beer-Lambert absorption: applied on every interior segment (exit or TIR).
        // rec.t is the chord length since the last boundary event, so absorption
        // accumulates correctly across multiple TIR bounces inside the medium.
        if !rec.front_face {
            let d = rec.t;
            attenuation.x *= (-self.absorption.x * d).exp();
            attenuation.y *= (-self.absorption.y * d).exp();
            attenuation.z *= (-self.absorption.z * d).exp();
        }

        let mut scattered = Ray::scatter_from(rec.p, direction, r_in);
        if tinted { scattered.spectral_weighted = true; }
        Some(ScatterRecord { attenuation, ray: scattered, skip_pdf: true })
    }
}



#[cfg(test)]
mod tests {
    use super::*;
    use crate::vec3::{Point3, Vec3};
    use rand::SeedableRng;
    use rand::rngs::SmallRng;

    // ── Dielectric ────────────────────────────────────────────────────────────

    // HitRecord for a front-face hit at normal incidence (ray going +z, normal −z).
    fn front_hit_normal_incidence(mat: &dyn Material) -> HitRecord<'_> {
        HitRecord {
            p:          Point3::new(0.0, 0.0, 0.0),
            normal:     Vec3::new(0.0, 0.0, -1.0),
            mat,
            t: 1.0, u: 0.0, v: 0.0,
            front_face: true,
            tangent:    Vec3::default(),
            shading:    std::sync::OnceLock::new(),
        }
    }

    #[test]
    fn dielectric_attenuation_is_always_white() {
        // Glass must be perfectly clear regardless of angle or Fresnel outcome.
        let glass = Dielectric { ir: 1.5 };
        let r   = Ray::new(Point3::new(0.0, 0.0, -5.0), Vec3::new(0.0, 0.0, 1.0));
        let rec = front_hit_normal_incidence(&glass);
        let mut rng = SmallRng::seed_from_u64(0);
        for _ in 0..200 {
            let sr = glass.scatter(&r, &rec, &mut rng).expect("glass always scatters");
            assert!((sr.attenuation.x - 1.0).abs() < 1e-6
                &&  (sr.attenuation.y - 1.0).abs() < 1e-6
                &&  (sr.attenuation.z - 1.0).abs() < 1e-6,
                "attenuation must be white, got {:?}", sr.attenuation);
        }
    }

    #[test]
    fn spectral_dielectric_reflection_white_refraction_tinted() {
        // Diamond-like spectral glass: external Fresnel reflection must stay
        // achromatic white (reflection is not dispersed), while refraction folds
        // in the luminance-weighted CMF tint exactly once per path.
        let gem = SpectralDielectric { cauchy_b: 2.395, cauchy_c: 0.023, absorption: Color::new(0.0, 0.0, 0.0) };
        let mut r = Ray::new(Point3::new(0.0, 0.0, -5.0), Vec3::new(0.0, 0.0, 1.0));
        r.wavelength = 450.0;
        let rec = front_hit_normal_incidence(&gem);

        // Grazing incidence: Fresnel → 1, guaranteed reflection for any seed.
        let mut grazing = Ray::new(Point3::new(0.0, -5.0, -0.01), Vec3::new(0.0, 1.0, 0.01).unit());
        grazing.wavelength = 450.0;
        let grec = HitRecord {
            p: Point3::new(0.0, 0.0, 0.0),
            normal: Vec3::new(0.0, 0.0, -1.0),
            mat: &gem,
            t: 1.0, u: 0.0, v: 0.0,
            front_face: true,
            tangent: Vec3::default(),
            shading: std::sync::OnceLock::new(),
        };
        // Fresnel ≈ 0.94 at grazing: search seeds for a guaranteed reflection
        // (reflected direction has z < 0 against normal (0,0,-1)).
        let mut rng = SmallRng::seed_from_u64(7);
        let mut sr = None;
        for _ in 0..200 {
            let cand = gem.scatter(&grazing, &grec, &mut rng).expect("always scatters");
            if cand.ray.direction.z < 0.0 { sr = Some(cand); break; }
        }
        let sr = sr.expect("some seed must reflect at grazing incidence");
        assert!((sr.attenuation.x - 1.0).abs() < 1e-6
            && (sr.attenuation.y - 1.0).abs() < 1e-6
            && (sr.attenuation.z - 1.0).abs() < 1e-6,
            "external reflection must stay white, got {:?}", sr.attenuation);
        assert!(!sr.ray.spectral_weighted, "reflection must not set the spectral flag");

        // Normal incidence: find a seed that transmits (Fresnel ≈ 0.17 for n ≈ 2.4).
        let mut rng = SmallRng::seed_from_u64(0);
        let mut transmitted = None;
        for _ in 0..200 {
            let sr = gem.scatter(&r, &rec, &mut rng).expect("always scatters");
            if sr.ray.direction.z > 0.0 { transmitted = Some(sr); break; }
        }
        let sr = transmitted.expect("some seed must transmit at normal incidence");
        let want = spectral_fire_rgb(450.0);
        assert!((sr.attenuation.x - want.x).abs() < 1e-6
            && (sr.attenuation.y - want.y).abs() < 1e-6
            && (sr.attenuation.z - want.z).abs() < 1e-6,
            "refraction must carry the CMF fire tint, got {:?} want {:?}", sr.attenuation, want);
        assert!(sr.ray.spectral_weighted, "refraction must set the spectral flag");

        // Second bounce: flag set → attenuation white again (tint applied once).
        let sr2 = gem.scatter(&sr.ray, &rec, &mut rng).expect("always scatters");
        assert!((sr2.attenuation.x - 1.0).abs() < 1e-6
            && (sr2.attenuation.y - 1.0).abs() < 1e-6
            && (sr2.attenuation.z - 1.0).abs() < 1e-6,
            "second bounce must be white, got {:?}", sr2.attenuation);
    }

    #[test]
    fn dielectric_is_always_specular() {
        // skip_pdf=true so the renderer uses the scattered direction directly.
        let glass = Dielectric { ir: 1.5 };
        let r   = Ray::new(Point3::new(0.0, 0.0, -5.0), Vec3::new(0.0, 0.0, 1.0));
        let rec = front_hit_normal_incidence(&glass);
        let mut rng = SmallRng::seed_from_u64(42);
        for _ in 0..100 {
            let sr = glass.scatter(&r, &rec, &mut rng).expect("glass always scatters");
            assert!(sr.skip_pdf, "dielectric scatter must be specular (skip_pdf=true)");
        }
    }

    #[test]
    fn dielectric_tir_always_reflects_at_steep_internal_angle() {
        // From inside glass (n=1.5) at 50° from the surface normal:
        // ratio × sin(50°) ≈ 1.15 > 1 → TIR is guaranteed, no RNG involved.
        // The reflected ray must flip its z-component (going back into the medium).
        let s50 = 50f32.to_radians().sin();
        let c50 = 50f32.to_radians().cos();
        let glass = Dielectric { ir: 1.5 };
        let r = Ray::new(Point3::new(0.0, 0.0, -1.0), Vec3::new(s50, 0.0, c50));
        // back face: outward normal (0,0,1) dotted with direction = c50 > 0 → front_face=false.
        // HitRecord::new would flip to (0,0,−1); we set that directly.
        let rec = HitRecord {
            p: Point3::new(0.0, 0.0, 0.0),
            normal: Vec3::new(0.0, 0.0, -1.0),
            mat: &glass,
            t: 1.0, u: 0.0, v: 0.0,
            front_face: false,
            tangent:    Vec3::default(),
            shading:    std::sync::OnceLock::new(),
        };
        let mut rng = SmallRng::seed_from_u64(0);
        for _ in 0..50 {
            let sr = glass.scatter(&r, &rec, &mut rng).expect("must scatter");
            assert!(sr.ray.direction.z < 0.0,
                "TIR must reflect back (z < 0), got z={:.4}", sr.ray.direction.z);
        }
    }

    #[test]
    fn dielectric_mostly_transmits_at_normal_incidence() {
        // Schlick r₀ = ((1−n)/(1+n))² ≈ 0.04 for n=1.5.
        // Over 500 samples, > 90% should transmit (z > 0, same direction as input).
        let glass = Dielectric { ir: 1.5 };
        let r   = Ray::new(Point3::new(0.0, 0.0, -5.0), Vec3::new(0.0, 0.0, 1.0));
        let rec = front_hit_normal_incidence(&glass);
        let mut rng = SmallRng::seed_from_u64(7);
        let n = 500usize;
        let transmitted = (0..n)
            .filter(|_| glass.scatter(&r, &rec, &mut rng).expect("must scatter").ray.direction.z > 0.0)
            .count();
        let frac = transmitted as f32 / n as f32;
        assert!(frac > 0.90,
            "≥90% should transmit at normal incidence (Schlick r₀≈4%), got {:.1}%", frac * 100.0);
    }

    #[test]
    fn fresnel_dielectric_normal_incidence_is_r0() {
        // F(0°) = ((n−1)/(n+1))² = 0.04 for n = 1.5, entering or exiting.
        assert!((fresnel_dielectric(1.0, 1.0 / 1.5) - 0.04).abs() < 1e-6);
        assert!((fresnel_dielectric(1.0, 1.5) - 0.04).abs() < 1e-6);
    }

    #[test]
    fn fresnel_dielectric_grazing_is_one_and_tir_is_one() {
        assert!((fresnel_dielectric(0.0, 1.0 / 1.5) - 1.0).abs() < 1e-6, "grazing must be total reflection");
        // Exiting glass at cos=0.5 (sin=0.866 > 1/1.5): beyond critical angle → TIR.
        assert_eq!(fresnel_dielectric(0.5, 1.5), 1.0);
        // Monotone increasing in the incident angle.
        let f30 = fresnel_dielectric(30f32.to_radians().cos(), 1.0 / 1.5);
        let f60 = fresnel_dielectric(60f32.to_radians().cos(), 1.0 / 1.5);
        let f85 = fresnel_dielectric(85f32.to_radians().cos(), 1.0 / 1.5);
        assert!(f30 < f60 && f60 < f85, "Fresnel must increase with angle: {f30} < {f60} < {f85}");
    }
}
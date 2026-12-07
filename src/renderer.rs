use std::sync::Arc;
use image::Rgb32FImage;
use crate::camera::Camera;
use crate::hittable::{Hittable, HittableList};
use crate::material::{clear_pearl_sun_dir, fresnel_dielectric, set_pearl_sun_dir};
use crate::spectrum::{cauchy_ior, spectral_fire_rgb, shifted_lambdas};
use crate::pdf::{CosinePdf, HittablePdf, Pdf};
use crate::photon::{PhotonMaps, PhotonSourceId};
use crate::ray::Ray;
use crate::vec3::{Color, Vec3};
use rand::Rng;
use rand::rngs::SmallRng;
use rand::SeedableRng;
use rayon::prelude::*;


const MAX_DEPTH:   i32 = 50;
/// True solar angular radius ≈ 0.265° → cos(0.265° * π/180) ≈ 0.9999892.
pub(crate) const COS_SUN_MAX: f32 = 0.9999892;

/// Solid angle of the modeled uniform-radiance solar disc.
#[inline]
pub(crate) fn sun_solid_angle() -> f32 {
    2.0 * std::f32::consts::PI * (1.0 - COS_SUN_MAX)
}

/// Small uniform-sphere component keeps the environment proposal nonzero
/// wherever bilinear radiance filtering can return energy.
const ENV_UNIFORM_MIX: f32 = 0.01;

// ── Background ────────────────────────────────────────────────────────────────

/// Equirectangular HDR environment map loaded from an EXR file.
pub struct EnvMapData {
    image:        Rgb32FImage,
    marginal_cdf: Vec<f32>,  // len = H; CDF over image rows
    cond_cdf:     Vec<f32>,  // len = H*W, row-major; conditional CDF over columns per row
    inv_total:    f32,
    rot_y:        f32,       // yaw rotation (radians) applied to sampled/queried dirs       // reciprocal of Σ(luminance × sinθ), used in PDF evaluation
}

impl EnvMapData {
    pub fn new(image: Rgb32FImage) -> Self {
        use std::f32::consts::PI;
        let w = image.width()  as usize;
        let h = image.height() as usize;
        // Build per-row conditional CDFs and collect the row marginal weights.
        // Each pixel is weighted by luminance × sin(θ) — the solid-angle element
        // for an equirectangular map — so bright, equator-facing pixels are sampled
        // more often than equally bright pixels near the poles.
        let mut row_weights = vec![0.0f32; h];
        let mut cond_cdf    = vec![0.0f32; h * w];
        for j in 0..h {
            let sin_j   = (PI * (j as f32 + 0.5) / h as f32).sin();
            let mut sum = 0.0f32;
            for i in 0..w {
                let px = image.get_pixel(i as u32, j as u32);
                sum += Color::new(px[0], px[1], px[2]).luminance() * sin_j;
                cond_cdf[j * w + i] = sum;
            }
            if sum > 0.0 {
                for i in 0..w { cond_cdf[j * w + i] /= sum; }
            } else {
                for i in 0..w { cond_cdf[j * w + i] = (i + 1) as f32 / w as f32; }
            }
            row_weights[j] = sum;
        }

        // Build the 1-D marginal CDF over rows.
        let total: f32 = row_weights.iter().sum();
        let mut marginal_cdf = vec![0.0f32; h];
        let mut cum = 0.0f32;
        for j in 0..h {
            cum += row_weights[j];
            marginal_cdf[j] = if total > 0.0 { cum / total } else { (j + 1) as f32 / h as f32 };
        }

        Self {
            inv_total: if total > 0.0 { 1.0 / total } else { 0.0 },
            image,
            marginal_cdf,
            cond_cdf,
            rot_y: 0.0,
        }
    }

    /// Builder: yaw-rotate the map around +Y by `deg` degrees, so a scene can
    /// place the env's key light (e.g. overhead) regardless of map orientation.
    pub fn with_rotation(mut self, deg: f32) -> Self {
        self.rot_y = deg.to_radians();
        self
    }

    #[inline]
    fn rot_y(&self, d: Vec3) -> Vec3 {
        let (s, c) = self.rot_y.sin_cos();
        Vec3::new(d.x * c + d.z * s, d.y, -d.x * s + d.z * c)
    }

    #[inline]
    fn unrot_y(&self, d: Vec3) -> Vec3 {
        let (s, c) = self.rot_y.sin_cos();
        Vec3::new(d.x * c - d.z * s, d.y, d.x * s + d.z * c)
    }

    /// Bilinear sample (u wraps around the seam, v clamps at the poles) so a
    /// low-res (e.g. 2k) env map renders smoothly instead of nearest-neighbour blocks.
    pub fn sample(&self, dir: Vec3) -> Color {
        use std::f32::consts::PI;
        let d  = self.unrot_y(dir.unit());
        let u  = (0.5 + d.x.atan2(d.z) / (2.0 * PI)).rem_euclid(1.0);
        let v  = d.y.clamp(-1.0, 1.0).acos() / PI;
        let w  = self.image.width()  as f32;
        let h  = self.image.height() as f32;
        let x  = u * w - 0.5;
        let y  = v * h - 0.5;
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let wi = self.image.width()  as i32;
        let hi = self.image.height() as i32;
        let get = |ix: i32, iy: i32| {
            let p = self.image.get_pixel(ix.rem_euclid(wi) as u32, iy.clamp(0, hi - 1) as u32);
            Color::new(p[0], p[1], p[2])
        };
        let c00 = get(x0,     y0);
        let c10 = get(x0 + 1, y0);
        let c01 = get(x0,     y0 + 1);
        let c11 = get(x0 + 1, y0 + 1);
        (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy
    }


    /// Importance-sample a world-space direction proportional to luminance × solid angle.
    /// A small uniform-sphere component guarantees support under bilinear lookup.
    /// Returns (direction, full mixture solid-angle PDF).
    pub fn sample_dir(&self, rng: &mut impl rand::Rng) -> (Vec3, f32) {
        use std::f32::consts::PI;
        let w = self.image.width()  as usize;
        let h = self.image.height() as usize;

        // The all-black map has no luminance proposal; use a pure uniform sphere.
        if self.inv_total == 0.0 {
            let dir = sample_uniform_sphere(rng);
            return (dir, 1.0 / (4.0 * PI));
        }

        // Mix in uniform solid-angle sampling so filtered radiance near dark
        // texels and sharp boundaries always has nonzero proposal probability.
        if rng.gen::<f32>() < ENV_UNIFORM_MIX {
            let dir = sample_uniform_sphere(rng);
            return (dir, self.dir_pdf(dir));
        }

        // Two-stage inversion: first pick a row, then a column within that row.
        let j = {
            let xi: f32 = rng.gen();
            self.marginal_cdf.partition_point(|&v| v < xi).min(h - 1)
        };
        let i = {
            let xi: f32 = rng.gen();
            self.cond_cdf[j * w .. (j + 1) * w].partition_point(|&v| v < xi).min(w - 1)
        };

        // Uniform azimuth within the selected column and uniform cos(theta)
        // within the selected row make the conditional direction density
        // constant in solid angle inside each texel, including near the poles.
        let u = (i as f32 + rng.gen::<f32>()) / w as f32;
        let theta0 = PI * j as f32 / h as f32;
        let theta1 = PI * (j + 1) as f32 / h as f32;
        let cos_theta = theta0.cos() + rng.gen::<f32>() * (theta1.cos() - theta0.cos());
        let theta = cos_theta.clamp(-1.0, 1.0).acos();

        // Invert the equirectangular projection used in sample():
        //   u = 0.5 + atan2(x, z) / (2π)  →  φ = 2π(u − 0.5)
        //   v = acos(y) / π                →  θ = πv
        let phi   = 2.0 * PI * (u - 0.5);
        let sin_t = theta.sin();
        let dir   = self.rot_y(Vec3::new(sin_t * phi.sin(), theta.cos(), sin_t * phi.cos()));

        (dir, self.dir_pdf(dir))
    }

    /// Solid-angle PDF for a given world-space direction.
    pub fn dir_pdf(&self, dir: Vec3) -> f32 {
        use std::f32::consts::PI;
        if self.inv_total == 0.0 {
            return 1.0 / (4.0 * PI);
        }
        let w = self.image.width()  as usize;
        let h = self.image.height() as usize;
        let d = self.unrot_y(dir.unit());
        let u = (0.5 + d.x.atan2(d.z) / (2.0 * PI)).rem_euclid(1.0);
        let v = d.y.clamp(-1.0, 1.0).acos() / PI;
        let i = ((u * w as f32) as usize).min(w - 1);
        let j = ((v * h as f32) as usize).min(h - 1);
        (1.0 - ENV_UNIFORM_MIX) * self.dir_pdf_at(i, j)
            + ENV_UNIFORM_MIX / (4.0 * PI)
    }

    fn dir_pdf_at(&self, i: usize, j: usize) -> f32 {
        use std::f32::consts::PI;
        let w   = self.image.width()  as usize;
        let h   = self.image.height() as usize;
        let px  = self.image.get_pixel(i as u32, j as u32);
        let lum = Color::new(px[0], px[1], px[2]).luminance();
        // Texel probability from the CDF is L(i,j) sin(theta_center) / Z.
        // Divide by the exact texel solid angle to get its solid-angle PDF.
        let theta_center = PI * (j as f32 + 0.5) / h as f32;
        let theta0 = PI * j as f32 / h as f32;
        let theta1 = PI * (j + 1) as f32 / h as f32;
        let texel_solid_angle = (2.0 * PI / w as f32) * (theta0.cos() - theta1.cos());
        lum * theta_center.sin() * self.inv_total / texel_solid_angle
    }
}

fn sample_uniform_sphere(rng: &mut impl rand::Rng) -> Vec3 {
    use std::f32::consts::PI;
    let y = 1.0 - 2.0 * rng.gen::<f32>();
    let phi = 2.0 * PI * rng.gen::<f32>();
    let radial = (1.0 - y * y).max(0.0).sqrt();
    Vec3::new(radial * phi.sin(), y, radial * phi.cos())
}

#[derive(Clone)]
pub enum Background {
    Solid(Color),
    /// Vertical seamless-paper sweep: `bottom` at nadir, `top` at zenith,
    /// linear in dir.y.
    Gradient { top: Color, bottom: Color },
    Physical { sun_dir: Vec3, turbidity: f32 },
    EnvMap(Arc<EnvMapData>),
    /// Env map provides ALL lighting (NEE, indirect sampling, photon power);
    /// `visible` is what rays actually see on a miss (e.g. a white seamless
    /// product backdrop while the env map still lights the scene).
    EnvMapSplit { env: Arc<EnvMapData>, visible: Box<Background> },
}

impl Background {
    pub fn eval(&self, dir: Vec3) -> Color {
        match self {
            Background::Solid(c)                           => *c,
            Background::Gradient { top, bottom }           => {
                let t = (dir.y.clamp(-1.0, 1.0) + 1.0) * 0.5;
                *bottom * (1.0 - t) + *top * t
            }
            Background::Physical { sun_dir, turbidity }    => preetham_sky(dir, *sun_dir, *turbidity),
            Background::EnvMap(em)                         => em.sample(dir),
            Background::EnvMapSplit { visible, .. }       => visible.eval(dir),
        }
    }

    /// The env map used for lighting (NEE, indirect, photon power), if any.
    pub fn env(&self) -> Option<&EnvMapData> {
        match self {
            Background::EnvMap(em)                 => Some(em),
            Background::EnvMapSplit { env, .. }    => Some(env),
            _                                      => None,
        }
    }

    /// Radiance the lighting env map emits in `dir` (black if none).
    pub fn env_eval(&self, dir: Vec3) -> Color {
        match self.env() { Some(em) => em.sample(dir), None => Color::new(0.0, 0.0, 0.0) }
    }
}

/// Preetham (1999) analytic sky model.
///
/// Computes CIE Yxy from the Perez luminance distribution, converts to
/// linear sRGB.  Turbidity T ∈ [1, 20]: 2 = very clear, 3 = clear,
/// 5 = light haze, 10 = heavy haze.  Output is scaled so a midday
/// zenith sits around 0.7 in linear before ACES tone mapping.
fn preetham_sky(dir: Vec3, sun_dir: Vec3, turbidity: f32) -> Color {
    use std::f32::consts::PI;

    let d   = dir.unit();
    let sun = sun_dir.unit();

    // Angle between sky sample and sun
    let cos_gamma = d.dot(sun).clamp(-1.0, 1.0);
    let gamma     = cos_gamma.acos();

    // Preetham Perez coefficients become non-physical below T≈1.7 (normalization
    // factor goes negative, zeroing the whole sky).  Clamp to the valid range.
    let t = turbidity.clamp(1.7, 20.0);

    // Sun zenith angle (floor at 1° above horizon; model invalid for θ_s > 90°)
    let cos_theta_s = sun.y.max(0.0175);   // sin(1°) ≈ 0.0175
    let theta_s     = cos_theta_s.acos();

    // Perez distribution F(θ,γ; A–E) = (1+A·exp(B/cosθ))·(1+C·exp(D·γ)+E·cos²γ)
    let perez = |a: f32, b: f32, c: f32, dp: f32, e: f32,
                 ct: f32, g: f32, cg: f32| -> f32 {
        (1.0 + a * (b / ct).exp()) * (1.0 + c * (dp * g).exp() + e * cg * cg)
    };

    // Coefficients A–E (each linearly dependent on turbidity)
    let (ay, by_, cy, dy, ey) = (
         0.1787*t - 1.4630, -0.3554*t + 0.4275,
         0.0227*t + 5.3251,  0.1206*t - 2.5771, -0.0670*t + 0.3703,
    );
    let (ax, bx, cx, dx, ex) = (
        -0.0193*t - 0.2592, -0.0665*t + 0.0008,
        -0.0004*t + 0.2125, -0.0641*t - 0.8989, -0.0033*t + 0.0452,
    );
    let (acy, bcy, ccy, dcy, ecy) = (
        -0.0167*t - 0.2608, -0.0950*t + 0.0092,
        -0.0079*t + 0.2102, -0.0441*t - 1.6537, -0.0109*t + 0.0529,
    );

    // Normalization: F at zenith (cosθ=1) looking toward sun (γ=θ_s)
    let fn_y  = perez(ay,  by_,  cy,  dy,  ey,  1.0, theta_s, cos_theta_s);
    let fn_x  = perez(ax,  bx,   cx,  dx,  ex,  1.0, theta_s, cos_theta_s);
    let fn_cy = perez(acy, bcy,  ccy, dcy, ecy, 1.0, theta_s, cos_theta_s);

    // Zenith luminance Y_z (kcd/m²), Preetham eq. 7
    let yz = ((4.0453*t - 4.9710) * ((4.0/9.0 - t/120.0) * (PI - 2.0*theta_s)).tan()
             - 0.2155*t + 2.4192).max(0.0);

    // Solar disc: rays within ~1.3° of sun and above horizon get a bright warm-white return
    if cos_gamma > COS_SUN_MAX && sun.y > 0.0 && d.y > 0.0 {
        // The disc solid angle is Omega = 2*pi*(1 - COS_SUN_MAX) ~= 6.79e-5 sr;
        // the 111x factor boosts per-steradian radiance so the disc irradiance
        // (yz * Omega * 111 ~= 7.5e-3 * yz) matches the original wide-disc sun.
        let disc = yz * 111.0;
        return Color::new(disc, disc * 0.95, disc * 0.85);
    }

    // Zenith chromaticity x_z, y_z (Preetham table 2 polynomial, θ_s in radians)
    let ts  = theta_s;
    let ts2 = ts * ts;
    let ts3 = ts2 * ts;
    let xz = t*t * ( 0.00166*ts3 - 0.00375*ts2 + 0.00209*ts)
           + t   * (-0.02903*ts3 + 0.06377*ts2 - 0.03202*ts + 0.00394)
           +       ( 0.11693*ts3 - 0.21196*ts2 + 0.06052*ts + 0.25886);
    let yzc = t*t * ( 0.00275*ts3 - 0.00610*ts2 + 0.00317*ts)
            + t   * (-0.04214*ts3 + 0.08970*ts2 - 0.04153*ts + 0.00516)
            +       ( 0.15346*ts3 - 0.26756*ts2 + 0.06670*ts + 0.26688);

    // Evaluate Perez distribution at sky sample (clamp cosθ to avoid horizon singularity)
    let ct  = d.y.max(0.001);
    let fy  = perez(ay,  by_,  cy,  dy,  ey,  ct, gamma, cos_gamma);
    let fx  = perez(ax,  bx,   cx,  dx,  ex,  ct, gamma, cos_gamma);
    let fcy = perez(acy, bcy,  ccy, dcy, ecy, ct, gamma, cos_gamma);

    // Sky Yxy
    let cap_y  = (yz  * fy  / fn_y).max(0.0);
    let cap_x  = (xz  * fx  / fn_x).clamp(0.001, 0.998);
    let cap_yc = (yzc * fcy / fn_cy).clamp(0.001, 0.998);

    // xyY → XYZ
    // Scale kcd/m² → renderer linear units (0.05 maps midday zenith to ~0.7 linear)
    let lum   = cap_y * 0.05;
    let big_x = cap_x / cap_yc * lum;
    let big_y = lum;
    let big_z = ((1.0 - cap_x - cap_yc) / cap_yc * lum).max(0.0);

    // XYZ → linear sRGB (D65)
    let r = ( 3.2406*big_x - 1.5372*big_y - 0.4986*big_z).max(0.0);
    let g = (-0.9689*big_x + 1.8758*big_y + 0.0415*big_z).max(0.0);
    let b = ( 0.0557*big_x - 0.2040*big_y + 1.0570*big_z).max(0.0);

    let sky = Color::new(r, g, b);

    // Below horizon: blend from the Preetham horizon colour (ct was clamped to 0.001
    // above, so every below-horizon ray evaluates the horizon slice) toward a warm
    // dim ground tone.  This ensures scenes whose ground geometry misses near-
    // horizontal rays (e.g. a finite ground sphere) never show a black band.
    if d.y < 0.0 {
        let t = (-d.y * 8.0).min(1.0);
        let ground = Color::new(0.07, 0.06, 0.05);
        sky * (1.0 - t) + ground * t
    } else {
        sky
    }
}

// ── Sun sampling helpers ──────────────────────────────────────────────────────

/// Uniform solid-angle PDF for the solar disc cone; returns 0 outside the disc.
/// The disc half-angle matches the `cos_gamma > COS_SUN_MAX` (0.9999892) threshold in preetham_sky.
fn sun_pdf_value(dir: Vec3, background: &Background) -> f32 {
    if let Background::Physical { sun_dir, .. } = background {
        if sun_dir.y > 0.0 && dir.unit().dot(sun_dir.unit()) > COS_SUN_MAX {
            return 1.0 / sun_solid_angle();
        }
    }
    0.0
}

/// Sample a direction uniformly within the solar disc cone around `axis` (unit).
fn sample_sun_cone(axis: Vec3, cos_theta_max: f32, rng: &mut impl Rng) -> Vec3 {
    use std::f32::consts::PI;
    let r1: f32 = rng.gen();
    let r2: f32 = rng.gen();
    let cos_theta = 1.0 - r1 * (1.0 - cos_theta_max);
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let phi = 2.0 * PI * r2;
    let up = if axis.x.abs() < 0.999 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
    let t  = axis.cross(up).unit();
    let b  = axis.cross(t);
    t * (sin_theta * phi.cos()) + b * (sin_theta * phi.sin()) + axis * cos_theta
}

fn env_pdf_value(dir: Vec3, background: &Background) -> f32 {
    if let Some(em) = background.env() { em.dir_pdf(dir) } else { 0.0 }
}

fn power_heuristic(pdf: f32, competing_pdf: f32) -> f32 {
    let ratio = competing_pdf / pdf;
    1.0 / (1.0 + ratio * ratio)
}

fn area_light_pdf_for_hit(lights: &HittableList, ray: &Ray, hit: &crate::hittable::HitRecord<'_>) -> f32 {
    // The area-light proposal traces to the nearest light in its list.
    // Require that endpoint to match the surface reached by the BSDF ray.
    let sampled_endpoint = lights.hit(ray, 0.001, f32::INFINITY);
    if sampled_endpoint.is_some_and(|light_hit| {
        light_hit.t == hit.t && std::ptr::addr_eq(light_hit.mat, hit.mat)
    }) {
        lights.pdf_value(ray.origin, ray.direction, ray.time)
    } else {
        0.0
    }
}

#[inline]
fn source_is_map_owned(caustic_path: &CausticPathState, source: PhotonSourceId) -> bool {
    caustic_path.specular_after_diffuse && caustic_path.supports(source)
}

fn sun_nee_enabled_after_caustic_merge(caustic_path: &CausticPathState, map_covers_sun: bool) -> bool {
    !(source_is_map_owned(caustic_path, PhotonSourceId::Sun) && map_covers_sun)
}

#[cfg(test)]
mod mixed_light_mis_tests {
    use super::*;
    use crate::material::{DiffuseLight, Lambertian};
    use crate::plane::InfinitePlane;
    use crate::quad::Quad;
    use crate::texture::Texture;
    use image::Rgb;

    #[test]
    fn mixed_light_mis_matches_unoccluded_and_quad_illumination() {
        let white = Color::new(1.0, 1.0, 1.0);
        let environment = Rgb32FImage::from_pixel(16, 8, Rgb([1.0; 3]));
        let background = Background::EnvMap(Arc::new(EnvMapData::new(environment)));
        let mut world = HittableList::new();
        world.add(InfinitePlane::new(
            Vec3::default(), Vec3::new(0.0, 1.0, 0.0), 0.0, 0.0,
            Arc::new(Lambertian { texture: Texture::from(white) }),
        ));
        let quad = Arc::new(Quad::new(
            Vec3::new(-1.5, 1.0, -1.5), Vec3::new(3.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 3.0),
            Arc::new(DiffuseLight { emit: Texture::from(Color::new(4.0, 0.0, 1.0)) }),
        ));
        world.add_shared(quad.clone());
        let mut lights = HittableList::new();
        lights.add_shared(quad);

        // The quad replaces unit environment radiance on the directions it
        // covers. Integrate its cosine-weighted projected area on the floor.
        let steps = 200;
        let dx = 3.0 / f64::from(steps);
        let mut fraction = 0.0;
        for iz in 0..steps {
            for ix in 0..steps {
                let x = -1.5 + (f64::from(ix) + 0.5) * dx;
                let z = -1.5 + (f64::from(iz) + 0.5) * dx;
                fraction += dx * dx / (std::f64::consts::PI * (1.0 + x * x + z * z).powi(2));
            }
        }
        let expected = [1.0 + 3.0 * fraction, 1.0 - fraction, 1.0];
        let ray = Ray::new(Vec3::new(0.0, 0.5, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let mut rng = SmallRng::seed_from_u64(43);
        let mut sum = [0.0; 3];
        const SAMPLES: u32 = 100_000;
        for _ in 0..SAMPLES {
            let c = ray_color(&ray, &world, &background, &lights, 1.0, None, 1.0, 1, &mut rng);
            for (sum, channel) in sum.iter_mut().zip([c.x, c.y, c.z]) {
                *sum += f64::from(channel);
            }
        }
        for (sum, expected) in sum.into_iter().zip(expected) {
            let actual = sum / f64::from(SAMPLES);
            println!("Mixed-light floor radiance: measured {actual:.6}, expected {expected:.6}");
            assert!((actual - expected).abs() < 0.006, "mixed-light radiance {actual:.6}, expected {expected:.6}");
        }
    }
}

#[cfg(test)]
mod caustic_sun_nee_tests {
    use super::*;
    use crate::aabb::Aabb;
    use crate::hittable::{HitRecord, Hittable, Material, ScatterRecord};
    use crate::photon::{PhotonMap, PhotonMaps};
    use crate::ray::Ray;
    use rand::RngCore;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct ScriptWorld {
        diffuse: TestDiffuse,
        specular: TestSpecular,
    }

    impl Hittable for ScriptWorld {
        fn hit(&self, ray: &Ray, _t_min: f32, _t_max: f32) -> Option<HitRecord<'_>> {
            if ray.origin.z < -1.0 {
                Some(HitRecord::new(
                    Vec3::new(0.0, 0.0, 0.0), 1.0, &self.diffuse, ray, Vec3::new(0.0, 0.0, -1.0),
                ))
            } else if ray.origin.y < 0.5 {
                Some(HitRecord::new(
                    Vec3::new(0.0, 1.0, 0.0), 1.0, &self.specular, ray, Vec3::new(0.0, 0.0, 1.0),
                ))
            } else {
                None
            }
        }

        fn bounding_box(&self) -> Option<Aabb> {
            Some(Aabb::new(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 2.0, 1.0)))
        }

        fn transmittance(&self, _ray: &Ray, _t_min: f32, _t_max: f32) -> f32 { 1.0 }
    }

    struct TestDiffuse;

    impl Material for TestDiffuse {
        fn scatter(&self, _ray: &Ray, rec: &HitRecord<'_>, _rng: &mut dyn RngCore) -> Option<ScatterRecord> {
            Some(ScatterRecord {
                attenuation: Color::new(0.5, 0.5, 0.5),
                ray: Ray::scatter_from(rec.p, rec.normal, _ray),
                skip_pdf: false,
            })
        }

        fn scattering_pdf(&self, _ray: &Ray, _rec: &HitRecord<'_>, scattered: &Ray) -> f32 {
            // Disable direct-sun NEE at this receiver; only its photon-map
            // caustic injection is under test. The direct-sun sample points up;
            // the sampled diffuse continuation lies in the receiver hemisphere.
            if scattered.direction.y > 0.99 {
                0.0
            } else {
                1.0 / std::f32::consts::PI
            }
        }

        fn albedo_hint(&self, _u: f32, _v: f32, _p: Vec3) -> Color { Color::new(0.5, 0.5, 0.5) }
        fn can_receive_caustics(&self) -> bool { true }
    }

    struct TestSpecular {
        sun_nee_evaluations: AtomicUsize,
    }

    impl Material for TestSpecular {
        fn scatter(&self, ray: &Ray, rec: &HitRecord<'_>, _rng: &mut dyn RngCore) -> Option<ScatterRecord> {
            Some(ScatterRecord {
                attenuation: Color::new(1.0, 1.0, 1.0),
                ray: Ray::scatter_from(rec.p, Vec3::new(0.0, 1.0, 0.0), ray),
                skip_pdf: true,
            })
        }

        fn specular_brdf_cos(&self, _ray: &Ray, _rec: &HitRecord<'_>, _wi: Vec3) -> Color {
            self.sun_nee_evaluations.fetch_add(1, Ordering::Relaxed);
            Color::new(1.0, 1.0, 1.0)
        }

        fn specular_sampling_pdf(&self, _ray: &Ray, _rec: &HitRecord<'_>, _wi: Vec3) -> f32 { 1.0 }
    }

    fn scripted_world() -> ScriptWorld {
        ScriptWorld {
            diffuse: TestDiffuse,
            specular: TestSpecular { sun_nee_evaluations: AtomicUsize::new(0) },
        }
    }

    fn camera_ray() -> Ray {
        Ray::new(Vec3::new(0.0, 0.0, -3.0), Vec3::new(0.0, 0.0, 1.0))
    }

    #[test]
    fn mapped_caustic_path_counts_map_and_skips_sun_nee_and_terminal_sun() {
        let world = scripted_world();
        let sun_dir = Vec3::new(0.0, 1.0, 0.0);
        let background = Background::Physical { sun_dir, turbidity: 4.5 };
        let lights = HittableList::new();
        let map = PhotonMap::sun_photons_for_test(
            Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0),
            Color::new(2.0, 2.0, 2.0), 0.5, sun_dir, 5,
        );
        let expected = map.irradiance_scaled(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0), 1.0)
            * Color::new(0.5, 0.5, 0.5);
        let maps = PhotonMaps::new(vec![map]);
        let mut rng = SmallRng::seed_from_u64(7);
        let result = ray_color(&camera_ray(), &world, &background, &lights, 1.0, Some(&maps), 1.0, 1, &mut rng);
        assert_eq!(world.specular.sun_nee_evaluations.load(Ordering::Relaxed), 0,
                   "sun NEE duplicated a caustic already injected by the map");
        for (actual, expected) in [(result.x, expected.x), (result.y, expected.y), (result.z, expected.z)] {
            assert!((actual - expected).abs() < 1e-6,
                    "expected only the photon-map caustic (terminal sun path should be suppressed): {result:?} vs {expected:?}");
        }
    }

    #[test]
    fn unsupported_diffuse_point_keeps_specular_sun_nee_enabled() {
        let world = scripted_world();
        let background = Background::Physical { sun_dir: Vec3::new(0.0, 1.0, 0.0), turbidity: 4.5 };
        let lights = HittableList::new();
        let mut rng = SmallRng::seed_from_u64(7);
        let result = ray_color(&camera_ray(), &world, &background, &lights, 1.0, None, 1.0, 1, &mut rng);

        assert_eq!(world.specular.sun_nee_evaluations.load(Ordering::Relaxed), 1,
                   "without map support, path tracing must retain its sun NEE fallback");
        assert!(result.x > 0.0 || result.y > 0.0 || result.z > 0.0);
    }

    #[test]
    fn lone_sun_photon_cannot_claim_its_own_path() {
        let sun_dir = Vec3::new(0.0, 1.0, 0.0);
        let background = Background::Physical { sun_dir, turbidity: 4.5 };
        let lights = HittableList::new();
        let map = PhotonMap::sun_photons_for_test(
            Vec3::default(), Vec3::new(0.0, 0.0, -1.0),
            Color::new(2.0, 2.0, 2.0), 0.5, sun_dir, 1,
        );
        let maps = PhotonMaps::new(vec![map]);
        let trace = |world: &ScriptWorld, map| {
            let mut rng = SmallRng::seed_from_u64(7);
            ray_color(&camera_ray(), world, &background, &lights, 1.0, map, 1.0, 1, &mut rng)
        };
        let expected = trace(&scripted_world(), None);
        let world = scripted_world();
        let actual = trace(&world, Some(&maps));
        assert_eq!(world.specular.sun_nee_evaluations.load(Ordering::Relaxed), 1);
        assert_eq!([actual.x, actual.y, actual.z], [expected.x, expected.y, expected.z]);
    }

    #[test]
    fn caustic_ownership_is_limited_to_sources_with_local_map_support() {
        let path = CausticPathState {
            specular_after_diffuse: true,
            supported_mask: PhotonSourceId::AreaLight(1).inline_bit().unwrap(),
            overflow_sources: Vec::new(),
        };
        assert!(source_is_map_owned(&path, PhotonSourceId::AreaLight(1)));
        assert!(!source_is_map_owned(&path, PhotonSourceId::AreaLight(0)));
        assert!(!source_is_map_owned(&path, PhotonSourceId::Environment));
        assert!(sun_nee_enabled_after_caustic_merge(&path, true),
                "sun NEE should remain enabled when only an area-light map supports the point");
    }
}

// ── Path tracer ───────────────────────────────────────────────────────────────

/// `bg_scale` is multiplied into the background sample only (not scene hits).
///
/// `bundle_k` is the k-wavelength spectral bundle size (1 = classic hero
/// wavelength).  At the FIRST refraction into a dispersive medium the path
/// splits into `bundle_k` sub-paths, one per wavelength of the shifted hero
/// bundle; the accumulated contribution is
///
///   (1/k) * [ tint(λh) * L(λh)                      hero, weight 1
///            + Σ_i T(λ_i)/T(λh) * tint(λ_i) * L(λ_i) ]   satellites, i=1..k-1
///
/// with T = Fresnel transmittance of the refracted branch at each wavelength.
/// The hero sub-path keeps the branch-sampled weight 1 (its expectation is the
/// full per-λ boundary term); each satellite deterministically evaluates the
/// transmitted branch at λ_i, importance-corrected by the branch probability
/// T(λh) it did not get to sample.  Summed over both Fresnel-outcome
/// populations of paths the estimator is unbiased: reflected paths contribute
/// R(λh)·L_rf(λh) at full weight exactly as with k=1, so external reflections
/// are unaffected.  Sub-paths carry `spectral_weighted = true`, so they cannot
/// re-split (recursion depth is bounded at 1) and their interior
/// reflection/refraction decisions are sampled at their own wavelength.
#[derive(Clone, Default)]
struct CausticPathState {
    specular_after_diffuse: bool,
    supported_mask: u128,
    overflow_sources: Vec<PhotonSourceId>,
}

impl CausticPathState {
    fn supports(&self, source: PhotonSourceId) -> bool {
        source.inline_bit().is_some_and(|bit| self.supported_mask & bit != 0)
            || self.overflow_sources.contains(&source)
    }

    fn record_support(&mut self, source: PhotonSourceId) {
        if let Some(bit) = source.inline_bit() {
            self.supported_mask |= bit;
        } else if !self.overflow_sources.contains(&source) {
            self.overflow_sources.push(source);
        }
    }

    fn clear_support(&mut self) {
        self.supported_mask = 0;
        self.overflow_sources.clear();
    }

    fn has_support(&self) -> bool {
        self.supported_mask != 0 || !self.overflow_sources.is_empty()
    }
}

pub fn ray_color(r: &Ray, world: &dyn Hittable, background: &Background, lights: &HittableList, bg_scale: f32, photon_map: Option<&PhotonMaps>, pm_scale: f32, bundle_k: u32, rng: &mut impl Rng) -> Color {
    ray_color_with_state::<false>(r, world, background, lights, bg_scale, photon_map, pm_scale,
                                  bundle_k, rng, CausticPathState::default()).beauty
}

struct PathRadiance {
    beauty: Color,
    mapped_caustics: Color,
}

fn ray_color_with_state<const RECORD_CAUSTICS: bool>(r: &Ray, world: &dyn Hittable, background: &Background, lights: &HittableList, bg_scale: f32, photon_map: Option<&PhotonMaps>, pm_scale: f32, bundle_k: u32, rng: &mut impl Rng, mut caustic_path: CausticPathState) -> PathRadiance {
    let mut throughput           = Color::new(1.0, 1.0, 1.0);
    let mut color                = Color::default();
    let mut mapped_caustics      = Color::default();
    let mut ray                  = *r;
    let mut prev_diffuse_pdf     = None;   // defer MIS until we know which emitter the ray reached
    let mut prev_spec_sun_weight = 1.0f32; // MIS weight for specular-bounce sun disc hit

    for depth in 0..MAX_DEPTH {
        match world.hit(&ray, 0.001, f32::INFINITY) {
            None => {
                let sun_pdf = sun_pdf_value(ray.direction, background);
                let env_pdf = env_pdf_value(ray.direction, background);
                let sun_dir = match background {
                    Background::Physical { sun_dir, .. } => Some(*sun_dir),
                    _ => None,
                };
                let maps_this_miss = photon_map.is_some_and(|pm| pm.sources().any(|source| {
                    source_is_map_owned(&caustic_path, source)
                        && pm.maps_background(source, background.env().is_some(), sun_dir, COS_SUN_MAX, ray.direction)
                }));
                let emit_w = if maps_this_miss {
                    0.0
                } else if let Some(bsdf_pdf) = prev_diffuse_pdf {
                    // The environment map and physical sky are mutually exclusive.
                    power_heuristic(bsdf_pdf, sun_pdf + env_pdf)
                } else if sun_pdf > 0.0 {
                    prev_spec_sun_weight
                } else {
                    1.0
                };
                // Primary (camera) rays see the visible backdrop of a split background;
                // rays escaping after a bounce still see the lighting env map, so
                // reflections keep the softbox highlights (MIS weights above stay
                // consistent with env NEE, which samples the env map).
                let bg = if depth == 0 || background.env().is_none() {
                    background.eval(ray.direction)
                } else {
                    background.env_eval(ray.direction)
                };
                color += throughput * bg * bg_scale * emit_w;
                break;
            }
            Some(rec) => {
                let emitted = rec.mat.emitted_at(rec.u, rec.v, rec.p, ray.wavelength, ray.spectral_weighted);
                if emitted.x != 0.0 || emitted.y != 0.0 || emitted.z != 0.0 {
                    let suppress_caustic_path = caustic_path.specular_after_diffuse
                        && photon_map.is_some_and(|pm| pm.sources().any(|source| {
                            source_is_map_owned(&caustic_path, source) && pm.maps_emitter_point(source, rec.p)
                        }));
                    let emit_w = if suppress_caustic_path {
                        0.0
                    } else if let Some(bsdf_pdf) = prev_diffuse_pdf {
                        power_heuristic(bsdf_pdf, area_light_pdf_for_hit(lights, &ray, &rec))
                    } else {
                        1.0
                    };
                    color += throughput * emitted * emit_w;
                }

                let Some(sr) = rec.mat.scatter(&ray, &rec, rng) else { break; };

                if sr.skip_pdf {
                    if caustic_path.has_support() {
                        caustic_path.specular_after_diffuse = true;
                    }
                    // ── Specular sun NEE ─────────────────────────────────────────
                    // For smooth specular surfaces the BRDF-sampled ray almost never
                    // hits the tiny solar disc.  We importance-sample the sun directly,
                    // evaluate the specular BRDF in that direction, and MIS-weight both
                    // the NEE contribution and the continuing BRDF-sample path.
                    prev_spec_sun_weight = 1.0; // reset; updated below if NEE fires
                    if let Background::Physical { sun_dir, .. } = background {
                        let map_covers_sun = photon_map.is_some_and(|pm| {
                            pm.maps_background(PhotonSourceId::Sun, false, Some(*sun_dir), COS_SUN_MAX, *sun_dir)
                        });
                        let sun_nee_enabled = sun_nee_enabled_after_caustic_merge(&caustic_path, map_covers_sun);
                        if sun_dir.y > 0.0 && sun_nee_enabled {
                            let p_sun      = 1.0 / sun_solid_angle();
                            let sun_u      = sun_dir.unit();
                            let sun_sample = sample_sun_cone(sun_u, COS_SUN_MAX, rng);
                            let sun_shadow = Ray::new_at_time(rec.p, sun_sample, ray.time);
                            let tr = world.transmittance(&sun_shadow, 0.001, f32::INFINITY);
                            if tr > 0.0 {
                                let brdf_cos = rec.mat.specular_brdf_cos(&ray, &rec, sun_sample);
                                if brdf_cos.x > 0.0 || brdf_cos.y > 0.0 || brdf_cos.z > 0.0 {
                                    let p_mat     = rec.mat.specular_sampling_pdf(&ray, &rec, sun_sample);
                                    let sun_color = background.eval(sun_sample);
                                    let mis_d = p_sun * p_sun + p_mat * p_mat;
                                    if mis_d > 0.0 {
                                        color += throughput * tr * brdf_cos * sun_color * p_sun / mis_d;
                                    }
                                }
                            }
                            let p_mat_brdf = rec.mat.specular_sampling_pdf(&ray, &rec, sr.ray.direction);
                            if p_mat_brdf > 0.0 {
                                prev_spec_sun_weight = (p_mat_brdf * p_mat_brdf) / (p_mat_brdf * p_mat_brdf + p_sun * p_sun).max(1e-8);
                            }
                        }
                    }
                    // ── k-wavelength spectral bundle split ─────────────────────
                    // Fires once per path, at the first refraction into a dispersive
                    // medium: `spectral_weighted` flips false -> true exactly there,
                    // and only SpectralDielectric offers Cauchy coefficients (metals
                    // flip the flag too but tint achromatically — no split).
                    // The path ends here; each bundle wavelength contributes a full
                    // sub-path. See ray_color doc for the (unbiased) weights.
                    if bundle_k > 1 && !ray.spectral_weighted && sr.ray.spectral_weighted {
                        if let Some((cb, cc)) = rec.mat.dispersive_cauchy() {
                            let unit  = ray.direction.unit();
                            let cos_i = (-unit).dot(rec.normal).min(1.0);
                            let ior_h = cauchy_ior(ray.wavelength, cb, cc);
                            let ratio_h = if rec.front_face { 1.0 / ior_h } else { ior_h };
                            let t_h = 1.0 - fresnel_dielectric(cos_i, ratio_h);
                            if t_h > 1e-6 {
                                // Hero sub-path: branch-sampled at λh, weight 1;
                                // sr.attenuation already carries tint(λh).
                                let hero_weight = throughput * sr.attenuation;
                                let hero = ray_color_with_state::<RECORD_CAUSTICS>(
                                    &sr.ray, world, background, lights, bg_scale,
                                    photon_map, pm_scale, bundle_k, rng, caustic_path.clone(),
                                );
                                let mut sum = hero_weight * hero.beauty;
                                let mut caustic_sum = if RECORD_CAUSTICS {
                                    hero_weight * hero.mapped_caustics
                                } else {
                                    Color::default()
                                };
                                for i in 1..bundle_k {
                                    let lam    = shifted_lambdas(ray.wavelength, i, bundle_k);
                                    let ior_i  = cauchy_ior(lam, cb, cc);
                                    let ratio_i = if rec.front_face { 1.0 / ior_i } else { ior_i };
                                    let t_i    = 1.0 - fresnel_dielectric(cos_i, ratio_i);
                                    // Satellite follows the hero's refracted branch.
                                    // TIR at λ_i means the transmitted term is zero
                                    // there — skip (unbiased).
                                    if let Some(dir_i) = unit.refract(rec.normal, ratio_i) {
                                        let mut sub = Ray::scatter_from(rec.p, dir_i, &ray);
                                        sub.wavelength = lam;
                                        sub.spectral_weighted = true;
                                        let weight = throughput * (t_i / t_h) * spectral_fire_rgb(lam);
                                        let satellite = ray_color_with_state::<RECORD_CAUSTICS>(
                                            &sub, world, background, lights, bg_scale,
                                            photon_map, pm_scale, bundle_k, rng, caustic_path.clone(),
                                        );
                                        sum += weight * satellite.beauty;
                                        if RECORD_CAUSTICS {
                                            caustic_sum += weight * satellite.mapped_caustics;
                                        }
                                    }
                                }
                                color += sum / bundle_k as f32;
                                if RECORD_CAUSTICS {
                                    mapped_caustics += caustic_sum / bundle_k as f32;
                                }
                                break;
                            }
                        }
                    }
                    throughput      *= sr.attenuation;
                    ray              = sr.ray;
                    prev_diffuse_pdf = None;
                } else {
                    // Caustic injection: add photon-map irradiance at this diffuse
                    // surface. The map stores paths with a prior specular bounce;
                    // source-matched path-traced caustic emission is filtered below.
                    caustic_path.clear_support();
                    if rec.mat.can_receive_caustics() {
                        if let Some(pm) = photon_map {
                            for (source, irr, suppress_probability) in pm.caustics_by_source(rec.p, rec.normal, pm_scale) {
                                if irr.x > 0.0 || irr.y > 0.0 || irr.z > 0.0 {
                                    // The sampled diffuse weight includes the
                                    // response and inverse lobe probability.
                                    let contribution = throughput * sr.attenuation * irr;
                                    color += contribution;
                                    if RECORD_CAUSTICS {
                                        mapped_caustics += contribution;
                                    }
                                }
                                // Use the same ownership decision for the terminal
                                // emitter and both sides of specular sun MIS.
                                if suppress_probability >= 1.0
                                    || (suppress_probability > 0.0 && rng.gen::<f32>() < suppress_probability)
                                {
                                    caustic_path.record_support(source);
                                }
                            }
                        }
                    }
                    // A new diffuse vertex records support separately for each
                    // emitter. Unmapped sources retain the path-tracing fallback.
                    caustic_path.specular_after_diffuse = false;

                    // Each direct-light sample competes with the diffuse BSDF
                    // proposal for its own endpoint.
                    let cpdf = CosinePdf::new(rec.mat.shading_normal(&rec));
                    if !lights.objects.is_empty() {
                        let lpdf      = HittablePdf::new(lights, rec.p, ray.time);
                        let light_dir = lpdf.generate(rng);
                        let shadow    = Ray::new_at_time(rec.p, light_dir, ray.time);
                        if let Some(lrec) = lights.hit(&shadow, 0.001, f32::INFINITY) {
                            let tr = world.transmittance(&shadow, 0.001, lrec.t * (1.0 - 1e-4));
                            if tr > 0.0 && light_dir.dot(rec.normal) > 0.0 {
                                let l_pdf = lpdf.value(light_dir);
                                let brdf  = rec.mat.scattering_pdf(&ray, &rec, &shadow);
                                if l_pdf > 0.0 && brdf > 0.0 {
                                    let weight = power_heuristic(l_pdf, cpdf.value(light_dir));
                                    let nee_emit = lrec.mat.emitted_at(lrec.u, lrec.v, lrec.p, ray.wavelength, ray.spectral_weighted);
                                    color += throughput * tr * sr.attenuation * nee_emit * (brdf * weight / l_pdf);
                                }
                            }
                        }
                    }

                    // ── Sun NEE: directly sample the solar disc ──────────────────
                    // Independent of area lights — the sun is a directional source
                    // at infinity, not part of `lights`.  Shadow test with t_max=∞
                    // correctly occludes finite geometry between the surface and sky.
                    if let Background::Physical { sun_dir, .. } = background {
                        if sun_dir.y > 0.0 {
                            let sun_u      = sun_dir.unit();
                            let sun_sample = sample_sun_cone(sun_u, COS_SUN_MAX, rng);
                            let sun_shadow = Ray::new_at_time(rec.p, sun_sample, ray.time);
                            let tr = world.transmittance(&sun_shadow, 0.001, f32::INFINITY);
                            if tr > 0.0 && sun_sample.dot(rec.normal) > 0.0 {
                                let brdf = rec.mat.scattering_pdf(&ray, &rec, &sun_shadow);
                                if brdf > 0.0 {
                                    let sun_pdf   = 1.0 / sun_solid_angle();
                                    let sun_color = background.eval(sun_sample);
                                    let weight    = power_heuristic(sun_pdf, cpdf.value(sun_sample));
                                    color += throughput * tr * sr.attenuation * sun_color * (brdf * weight / sun_pdf);
                                }
                            }
                        }
                    }

                    // ── Env-map NEE: importance-sample bright env map regions ───────
                    // Mirrors the sun NEE block above.  A direction is drawn from the
                    // luminance-weighted 2-D CDF built at load time; if the shadow ray
                    // is unoccluded the env radiance is added with MIS weighting.
                    if let Some(em) = background.env() {
                        let (env_dir, env_pdf) = em.sample_dir(rng);
                        if env_pdf > 0.0 {
                            let shadow = Ray::new_at_time(rec.p, env_dir, ray.time);
                            let tr = world.transmittance(&shadow, 0.001, f32::INFINITY);
                            if tr > 0.0 && env_dir.dot(rec.normal) > 0.0 {
                                let brdf = rec.mat.scattering_pdf(&ray, &rec, &shadow);
                                if brdf > 0.0 {
                                    let env_color = background.env_eval(env_dir);
                                    let weight = power_heuristic(env_pdf, cpdf.value(env_dir));
                                    color += throughput * tr * sr.attenuation * env_color * (brdf * weight / env_pdf);
                                }
                            }
                        }
                    }

                    // ── Indirect lighting: cosine-weighted BRDF sample ────────────
                    let ind_dir  = cpdf.generate(rng);
                    let pdf_val  = cpdf.value(ind_dir);
                    if pdf_val <= 0.0 { break; }
                    let scattered = Ray::scatter_from(rec.p, ind_dir, &ray);
                    let scat_pdf  = rec.mat.scattering_pdf(&ray, &rec, &scattered);
                    if scat_pdf <= 0.0 { break; }
                    // A normal-mapped shading normal can tilt the cosine sample below the
                    // geometric surface; such a ray would start under the surface and leak
                    // through — absorb it instead.
                    if ind_dir.dot(rec.normal) <= 0.0 { break; }

                    throughput    *= sr.attenuation * (scat_pdf / pdf_val);
                    ray            = scattered;
                    prev_diffuse_pdf = Some(pdf_val);
                }

                if depth >= 2 {
                    let survive = throughput.x.max(throughput.y).max(throughput.z);
                    let p = survive.min(1.0);
                    if survive <= 0.0 || rng.gen::<f32>() >= p { break; }
                    throughput /= p;
                }
            }
        }
    }

    PathRadiance { beauty: color, mapped_caustics }
}

// ── Auxiliary pass (albedo + normal) for OIDN ────────────────────────────────

/// Render a single first-hit pass and return flat `f32` buffers suitable for
/// passing to OIDN as the albedo and normal auxiliary inputs.
///
/// Each buffer has `width * height * 3` elements.  The albedo is the material's
/// unlit base colour (clamped to [0, 1]); the normal is the world-space shading
/// normal.  Background pixels carry the sky colour as albedo and a zero normal.
/// Using pixel centres (no jitter) keeps the buffers essentially noise-free so
/// OIDN can apply `clean_aux` quality internally.
#[cfg(feature = "denoise")]
pub fn render_aux_pass(
    width:      u32,
    height:     u32,
    camera:     &Camera,
    world:      &dyn Hittable,
    background: &Background,
) -> (Vec<f32>, Vec<f32>) {
    let w       = width  as usize;
    let n       = w * height as usize;
    let w_denom = width.max(1) as f32;
    let h_denom = height.max(1) as f32;

    let pairs: Vec<([f32; 3], [f32; 3])> = (0..n)
        .into_par_iter()
        .map(|i| {
            let row   = i / w;
            let col   = i % w;
            let mut rng = SmallRng::seed_from_u64(i as u64 ^ 0x9E3779B97F4A7C15);
            // Pixel centre in the same [0, 1) image domain as render_tiles.
            // Matching the main pass keeps OIDN's auxiliary features aligned.
            let u = (col as f32 + 0.5) / w_denom;
            let v = ((height - 1 - row as u32) as f32 + 0.5) / h_denom;
            let ray = camera.get_ray(u, v, &mut rng);

            match world.hit(&ray, 0.001, f32::INFINITY) {
                None => {
                    let bg = background.eval(ray.direction);
                    ([bg.x, bg.y, bg.z], [0.0f32; 3])
                }
                Some(rec) => {
                    let alb = rec.mat.albedo_hint(rec.u, rec.v, rec.p);
                    let n   = rec.normal;
                    (
                        [alb.x.clamp(0.0, 1.0), alb.y.clamp(0.0, 1.0), alb.z.clamp(0.0, 1.0)],
                        [n.x, n.y, n.z],
                    )
                }
            }
        })
        .collect();

    let mut albedo = Vec::with_capacity(n * 3);
    let mut normal = Vec::with_capacity(n * 3);
    for (a, n) in pairs {
        albedo.extend_from_slice(&a);
        normal.extend_from_slice(&n);
    }
    (albedo, normal)
}

// ── Tile renderer ─────────────────────────────────────────────────────────────

/// First two Sobol dimensions in Gray-code order. Every power-of-two prefix
/// covers the pixel, independently of the render's eventual sample count.
fn sobol_pixel_sample(index: u32) -> (u32, u32) {
    let gray = index ^ (index >> 1);
    let mut bits = gray;
    let mut direction = 1u32 << 31;
    let mut y = 0;
    while bits != 0 {
        if bits & 1 != 0 {
            y ^= direction;
        }
        bits >>= 1;
        // Direction numbers for the second dimension (polynomial x + 1).
        direction ^= direction >> 1;
    }
    (gray.reverse_bits(), y)
}

fn adaptive_pixel_jitter((x, y): (u32, u32), pixel: usize, seed: u64) -> (f32, f32) {
    // A fixed digital shift per pixel preserves the prefix stratification.
    // SplitMix64's finalizer decorrelates neighbouring pixels and seeds.
    let mut shift = (pixel as u64)
        .wrapping_add(seed.wrapping_add(1).wrapping_mul(0x9E3779B97F4A7C15));
    shift = (shift ^ (shift >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    shift = (shift ^ (shift >> 27)).wrapping_mul(0x94D049BB133111EB);
    shift ^= shift >> 31;
    let unit = |bits: u32| ((bits >> 9) as f32 + 0.5) * (1.0 / 8_388_608.0);
    (unit(x ^ shift as u32), unit(y ^ (shift >> 32) as u32))
}

#[derive(Clone, Copy)]
pub(crate) enum PixelSampling<'a> {
    Fixed(u32),
    Progressive,
    Gem {
        gem_strata: u32,
        surroundings_strata: u32,
        gem_mask: &'a [bool],
    },
}

/// Find pixels that directly see dispersive geometry in a pinhole still.
pub(crate) fn gem_sampling_mask(
    width: u32,
    height: u32,
    camera: &Camera,
    world: &dyn Hittable,
) -> Vec<bool> {
    let w = width as usize;
    let h = height as usize;
    let mask: Vec<bool> = (0..w * h).into_par_iter().map(|i| {
        let row = i / w;
        let col = i % w;
        let mut rng = SmallRng::seed_from_u64(i as u64);
        let ray = camera.get_ray(
            (col as f32 + 0.5) / width as f32,
            (height as f32 - row as f32 - 0.5) / height as f32,
            &mut rng,
        );
        world.hit(&ray, 0.001, f32::INFINITY)
            .is_some_and(|hit| hit.mat.dispersive_cauchy().is_some())
    }).collect();

    // Also give pixels along the silhouette the larger budget for antialiasing.
    (0..mask.len()).into_par_iter().map(|i| {
        let row = i / w;
        let col = i % w;
        let left = col.saturating_sub(2);
        let right = (col + 2).min(w - 1);
        (row.saturating_sub(2)..=(row + 2).min(h - 1))
            .any(|y| mask[y * w + left..=y * w + right].iter().any(|&hit| hit))
    }).collect()
}

/// Render one sample pass into `scratch` in parallel.
/// `done` marks pixels that already reached their sample budget or converged.
/// `frame_time`: animation time window [t0, t1) for this frame's motion blur;
/// `None` keeps the previous behaviour (uniform time over [0, 1)).
#[allow(clippy::too_many_arguments)]
pub fn render_tiles(
    scratch:     &mut [Color],
    done:        Option<&[bool]>,
    sample_idx:  u32,
    sampling:    PixelSampling<'_>,
    width:       u32,
    height:      u32,
    camera:      &Camera,
    world:       &dyn Hittable,
    background:  &Background,
    lights:      &HittableList,
    bg_scale:    f32,
    photon_map:  Option<&PhotonMaps>,
    frame_time:  Option<(f32, f32)>,
    bundle_k:    u32,
    seed:        u64,
    caustic_scratch: Option<&mut [Color]>,
) {
    let w        = width  as usize;
    let w_denom  = width.max(1) as f32;
    let h_denom  = height.max(1) as f32;
    let progressive_sample = matches!(sampling, PixelSampling::Progressive)
        .then(|| sobol_pixel_sample(sample_idx));

    match background {
        Background::Physical { sun_dir, .. } => set_pearl_sun_dir(*sun_dir),
        _                                    => clear_pearl_sun_dir(),
    }

    // One row per Rayon task: gives ~height tasks (800 for 1200×800), which is
    // enough for good load-balancing across cores.  par_chunks_mut(w) gives
    // each task exclusive ownership of its row — no unsafe pointer arithmetic.
    let render_row = |row: usize, row_buf: &mut [Color], mut caustic_row: Option<&mut [Color]>| {
        // One RNG per row (seeded by row + sample), not per pixel: re-seeding a
        // SmallRng for every pixel of every sample was measurable overhead.
        // Still fully deterministic — each row's stream depends only on (row, sample).
        let mut rng = SmallRng::seed_from_u64(
            (row as u64).wrapping_mul(0x9E3779B97F4A7C15)
                ^ (sample_idx as u64).wrapping_mul(6364136223846793005)
                ^ seed.wrapping_mul(0xD1B54A32D192ED03),
        );
        for (col, out) in row_buf.iter_mut().enumerate() {
            let i = row * w + col;

            if done.is_some_and(|done| done[i]) {
                *out = Color::default();
                if let Some(row) = caustic_row.as_deref_mut() {
                    row[col] = Color::default();
                }
                continue;
            }

            let ray_y = height - 1 - row as u32;

            let (u_jitter, v_jitter) = if let Some(sample) = progressive_sample {
                adaptive_pixel_jitter(sample, i, seed)
            } else {
                let strata = match sampling {
                    PixelSampling::Fixed(strata) => strata,
                    PixelSampling::Gem { gem_strata, surroundings_strata, gem_mask } => {
                        if gem_mask[i] { gem_strata } else { surroundings_strata }
                    }
                    PixelSampling::Progressive => unreachable!(),
                };
                let strata2 = strata * strata;
                if strata2 == 0 {
                    (rng.gen::<f32>(), rng.gen::<f32>())
                } else {
                    // Offset the fixed grid order to vary it across neighbouring pixels.
                    let offset = (i as u32).wrapping_mul(0x9E3779B9) % strata2;
                    let s  = (sample_idx + offset) % strata2;
                    let sx = s % strata;
                    let sy = s / strata;
                    (
                        (sx as f32 + rng.gen::<f32>()) / strata as f32,
                        (sy as f32 + rng.gen::<f32>()) / strata as f32,
                    )
                }
            };

            // Jitter spans each pixel's [index, index + 1) interval. Divide
            // by the full image dimensions so the image domain is [0, 1),
            // rather than extending the last row and column beyond the view.
            let u = (col as f32 + u_jitter) / w_denom;
            let v = (ray_y as f32 + v_jitter) / h_denom;
            // The photon map is built once with a fixed number of photons, so
            // keep its gather radius fixed across camera samples. Shrinking it
            // without adding photons only increases caustic variance.
            let pm_scale = 1.0;
            let mut cam_ray = camera.get_ray(u, v, &mut rng);
            // Animation frames blur over their own time slice [t0, t1), not [0, 1).
            if let Some((t0, t1)) = frame_time {
                cam_ray.time = t0 + rng.gen::<f32>() * (t1 - t0);
            }
            // Sample a hero wavelength uniformly over the visible spectrum.
            cam_ray.wavelength = rng.gen_range(380.0_f32..700.0);
            if let Some(row) = caustic_row.as_deref_mut() {
                let sample = ray_color_with_state::<true>(
                    &cam_ray, world, background, lights, bg_scale, photon_map, pm_scale,
                    bundle_k, &mut rng, CausticPathState::default(),
                );
                *out = sample.beauty;
                row[col] = sample.mapped_caustics;
            } else {
                *out = ray_color(&cam_ray, world, background, lights, bg_scale, photon_map, pm_scale, bundle_k, &mut rng);
            }
        }
    };

    if let Some(caustics) = caustic_scratch {
        debug_assert_eq!(caustics.len(), scratch.len());
        scratch.par_chunks_mut(w).zip(caustics.par_chunks_mut(w)).enumerate()
            .for_each(|(row, (beauty, caustic))| render_row(row, beauty, Some(caustic)));
    } else {
        scratch.par_chunks_mut(w).enumerate()
            .for_each(|(row, beauty)| render_row(row, beauty, None));
    }
}

#[cfg(test)]
mod adaptive_sampling_tests {
    use super::*;
    use crate::material::DiffuseLight;
    use crate::quad::Quad;
    use crate::texture::Texture;
    use crate::{accumulate_sample, mark_converged, FireflyConfig};

    #[test]
    fn adaptive_prefix_covers_the_two_dimensional_pixel() {
        for (pixel, seed) in [(0, 0), (17, 7), (100_021, 17)] {
            for grid in [2u32, 4, 8] {
                let mut visits = vec![0; (grid * grid) as usize];
                for index in 0..grid * grid {
                    let (x, y) = adaptive_pixel_jitter(sobol_pixel_sample(index), pixel, seed);
                    let col = (x * grid as f32) as usize;
                    let row = (y * grid as f32) as usize;
                    visits[row * grid as usize + col] += 1;
                }
                assert!(visits.into_iter().all(|count| count == 1));
            }
        }
    }

    #[test]
    fn adaptive_pixel_does_not_miss_its_bright_half() {
        let camera = Camera::new(
            Vec3::default(), Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 1.0, 0.0),
            40.0, 1.0, 0.0, 1.0, 0,
        );
        let bright = Color::new(2.0, 2.0, 2.0);
        let mut world = HittableList::new();
        world.add(Quad::new(
            Vec3::new(-2.0, 0.0, -1.0), Vec3::new(4.0, 0.0, 0.0), Vec3::new(0.0, 2.0, 0.0),
            Arc::new(DiffuseLight { emit: Texture::from(bright) }),
        ));
        let background = Background::Solid(Color::default());
        let lights = HittableList::new();
        let mut scratch = [Color::default()];
        let mut acc = [Color::default()];
        let mut variance = [Color::default()];
        let mut count = [0];
        let mut converged = [false];
        let firefly = FireflyConfig { clamp: 0.0, ..FireflyConfig::default() };
        for i in 0..128 {
            // The old 64×64 row-major grid sampled only the dark half here.
            render_tiles(
                &mut scratch, Some(&converged), i, PixelSampling::Progressive, 1, 1, &camera, &world,
                &background, &lights, 1.0, None, None, 1, 7, None,
            );
            accumulate_sample(&mut acc, &scratch, &mut count, &mut variance, &converged, &firefly, None);
        }
        assert_eq!(acc[0].x / count[0] as f32, 1.0);
        assert_eq!(mark_converged(&mut converged, &count, &variance, &acc, 128), 0);
    }
}

#[cfg(test)]
mod bundle_tests {
    //! Statistical validation of the k-wavelength spectral bundle split.
    //!
    //! A camera stares through a SpectralDielectric sphere at an emissive
    //! sphere, with a black background: every ray refracts (or reflects off)
    //! the gem, so `bundle_k > 1` exercises the split on essentially every
    //! path.  With a clear gem (cauchy_c = 0) satellites follow the hero's
    //! geometry exactly; with a dispersive one (diamond-like C) they refract
    //! at their own IOR.  In both cases the k=1 and k=4 estimators must agree
    //! in expectation — the tests compare fixed-seed Monte Carlo means.
    use super::*;
    use crate::camera::Camera;
    use crate::hittable::HittableList;
    use crate::material::{DiffuseLight, SpectralDielectric};
    use crate::material::Lambertian;
    use crate::photon::PhotonMap;
    use crate::plane::InfinitePlane;
    use crate::sphere::Sphere;
    use crate::texture::Texture;
    use crate::vec3::{Color, Point3, Vec3};
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    #[test]
    fn caustic_output_tracks_spectral_subpaths_without_changing_beauty() {
        let normal = Vec3::new(0.0, 1.0, 0.0);
        let point = Point3::default();
        let maps = PhotonMaps::new(vec![PhotonMap::environment_photons_for_test(
            point, normal, Color::new(0.5, 0.25, 0.75), 0.5,
        )]);
        let mut world = HittableList::new();
        world.add(InfinitePlane::new(
            point, normal, 0.0, 0.0,
            Arc::new(Lambertian { texture: Texture::from(Color::new(0.7, 0.7, 0.7)) }),
        ));
        world.add(Sphere::new(
            Point3::new(0.0, 1.5, 0.0), 0.5,
            Arc::new(SpectralDielectric { cauchy_b: 1.5, ..SpectralDielectric::default() }),
        ));
        let ray = Ray::new(Point3::new(0.0, 3.0, 0.0), -normal);
        let background = Background::Solid(Color::default());
        let lights = HittableList::new();
        let mut saw_caustic = false;
        for seed in 0..32 {
            let mut rng = SmallRng::seed_from_u64(seed);
            let ordinary = ray_color(&ray, &world, &background, &lights, 1.0, Some(&maps), 1.0, 4, &mut rng);
            let mut rng = SmallRng::seed_from_u64(seed);
            let recorded = ray_color_with_state::<true>(
                &ray, &world, &background, &lights, 1.0, Some(&maps), 1.0, 4, &mut rng,
                CausticPathState::default(),
            );
            for (want, beauty, caustic) in [
                (ordinary.x, recorded.beauty.x, recorded.mapped_caustics.x),
                (ordinary.y, recorded.beauty.y, recorded.mapped_caustics.y),
                (ordinary.z, recorded.beauty.z, recorded.mapped_caustics.z),
            ] {
                assert_eq!(want.to_bits(), beauty.to_bits());
                assert!((caustic - beauty).abs() < 1e-6);
                saw_caustic |= caustic > 0.0;
            }
        }
        assert!(saw_caustic);
    }

    fn render_mean(cauchy_c: f32, bundle_k: u32, samples: u32) -> Color {
        let gem = Sphere::new(
            Point3::new(0.0, 0.0, 0.0), 1.0,
            std::sync::Arc::new(SpectralDielectric {
                cauchy_b: 2.395, cauchy_c, absorption: Color::new(0.0, 0.0, 0.0),
            }),
        );
        let lamp = Sphere::new(
            Point3::new(0.0, 0.0, 4.0), 2.0,
            std::sync::Arc::new(DiffuseLight { emit: Texture::Solid(Color::new(5.0, 5.0, 5.0)) }),
        );
        let mut world = HittableList::new();
        world.add(gem);
        world.add(lamp);
        let lights = HittableList::new();
        let background = Background::Solid(Color::new(0.0, 0.0, 0.0));
        // Camera close enough that every jittered ray passes through the gem.
        let camera = Camera::new(
            Point3::new(0.0, 0.0, -2.0), Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0), 10.0, 1.0, 0.0, 2.0, 0,
        );
        let mut rng = SmallRng::seed_from_u64(0xBEEF);
        let mut acc = Color::default();
        for _ in 0..samples {
            // Tight jitter around the frame centre keeps all rays on the gem.
            let u = 0.5 + rng.gen::<f32>() * 0.02;
            let v = 0.5 + rng.gen::<f32>() * 0.02;
            let mut r = camera.get_ray(u, v, &mut rng);
            r.wavelength = rng.gen_range(380.0_f32..700.0);
            acc += ray_color(&r, &world, &background, &lights, 1.0, None, 1.0, bundle_k, &mut rng);
        }
        acc / samples as f32
    }

    fn assert_close(a: Color, b: Color, tol_rel: f32, ctx: &str) {
        // Tolerance relative to the largest channel of the k=1 reference.
        let scale = a.x.max(a.y).max(a.z).max(1e-6);
        for (x, y) in [(a.x, b.x), (a.y, b.y), (a.z, b.z)] {
            assert!(
                (x - y).abs() <= tol_rel * scale,
                "{ctx}: k=1 gave {a:?}, k=4 gave {b:?} (tolerance {}% of {scale})", tol_rel * 100.0
            );
        }
    }

    #[test]
    fn bundles_match_single_wavelength_clear_gem() {
        let n = if cfg!(debug_assertions) { 1_500 } else { 6_000 };
        let single = render_mean(0.0, 1, n);
        let bundle = render_mean(0.0, 4, n);
        assert_close(single, bundle, 0.10, "clear gem (identical satellite geometry)");
    }

    #[test]
    fn bundles_match_single_wavelength_dispersion() {
        let n = if cfg!(debug_assertions) { 1_500 } else { 6_000 };
        let single = render_mean(0.023, 1, n);
        let bundle = render_mean(0.023, 4, n);
        assert_close(single, bundle, 0.12, "dispersive gem (satellites refract at own IOR)");
    }
}

#[cfg(test)]
mod env_tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn env_rotation_shifts_azimuth() {
        use rand::SeedableRng;
        let mut img = Rgb32FImage::new(8, 4);
        for j in 0..4u32 {
            for i in 0..8u32 {
                let v = if i == 1 || i == 2 { 5.0f32 } else { 0.0 };  // bright band around u = 0.25 (-X)
                img.put_pixel(i, j, Rgb([v, v, v]));
            }
        }
        let env = EnvMapData::new(img).with_rotation(90.0);
        // bright band around u=0.25 -> dir ~(-1,0,0); rotated +90deg about Y -> ~(0,0,1)
        let c = env.sample(Vec3::new(0.0, 0.0, 1.0));
        assert!(c.x > 4.0, "rotated map should be bright at +Z, got {}", c.x);
        let c2 = env.sample(Vec3::new(-1.0, 0.0, 0.0));
        assert!(c2.x < 1.0, "pre-rotation bright dir should be dark now, got {}", c2.x);
        let mut rng = rand::rngs::SmallRng::seed_from_u64(1);
        let (d, pdf) = env.sample_dir(&mut rng);
        let du = d.unit();
        assert!(pdf > 0.0 && du.z > du.x.abs(), "sample_dir should land in the +Z half after rotation, got {:?} pdf {}", d, pdf);
    }

    #[test]
    fn gradient_bg_endpoints() {
        let g = Background::Gradient { top: Color::new(1.0, 1.0, 1.0), bottom: Color::new(0.2, 0.2, 0.2) };
        let up = g.eval(Vec3::new(0.0, 1.0, 0.0));
        let dn = g.eval(Vec3::new(0.0, -1.0, 0.0));
        assert!((up.x - 1.0).abs() < 1e-6 && (dn.x - 0.2).abs() < 1e-6);
    }

    #[test]
    fn env_map_split_visible_bg_lighting_from_env() {
        let mut img = Rgb32FImage::new(4, 2);
        for j in 0..2u32 {
            for i in 0..4u32 {
                img.put_pixel(i, j, Rgb([2.0, 2.0, 2.0]));
            }
        }
        let env = Arc::new(EnvMapData::new(img));
        let bg = Background::EnvMapSplit {
            env: env.clone(),
            visible: Box::new(Background::Solid(Color::new(0.5, 0.5, 0.5))),
        };
        // miss rays see the visible backdrop...
        let c = bg.eval(Vec3::new(0.0, 1.0, 0.0));
        assert!((c.x - 0.5).abs() < 1e-6, "miss should see visible bg 0.5, got {}", c.x);
        // ...while lighting (NEE colour + pdf) still comes from the env map
        let e = bg.env_eval(Vec3::new(0.0, 1.0, 0.0));
        assert!((e.x - 2.0).abs() < 1e-6, "env light should be 2.0, got {}", e.x);
        assert!(env_pdf_value(Vec3::new(0.0, 1.0, 0.0), &bg) > 0.0);
        assert!(bg.env().is_some());
    }

    #[test]
    fn env_sample_is_bilinear_not_nearest() {
        // 4x2 map: texel columns 0-1 black, 2-3 white (sharp edge between i=1 and i=2)
        let mut img = Rgb32FImage::new(4, 2);
        for j in 0..2u32 {
            for i in 0..4u32 {
                let v = if i >= 2 { 1.0f32 } else { 0.0 };
                img.put_pixel(i, j, Rgb([v, v, v]));
            }
        }
        let env = EnvMapData::new(img);
        // +Z maps to u=0.5 -> x = 1.5, halfway between texels 1 (0) and 2 (1) -> 0.5
        let c = env.sample(Vec3::new(0.0, 0.0, 1.0));
        assert!((c.x - 0.5).abs() < 1e-6, "edge midpoint should interpolate to 0.5, got {}", c.x);
        // texel-2 centre: u = 0.625 -> phi = pi/4
        let s = (std::f32::consts::FRAC_PI_4).sin_cos();
        let c = env.sample(Vec3::new(s.0, 0.0, s.1));
        assert!((c.x - 1.0).abs() < 1e-6, "texel centre should stay 1.0, got {}", c.x);
        // u wraps the seam: -Z sits exactly on the u=0/1 seam (texel 3=white, texel 0=black)
        // -> interpolates to 0.5 across the wrap; slightly off-seam into texel 3 -> 1.0
        let a = env.sample(Vec3::new(0.0, 0.0, -1.0));
        assert!((a.x - 0.5).abs() < 1e-6, "seam should interpolate across the wrap, got {}", a.x);
        let s = (3.0 * std::f32::consts::FRAC_PI_4).sin_cos();
        let b = env.sample(Vec3::new(s.0, 0.0, s.1));
        assert!((b.x - 1.0).abs() < 1e-6, "texel 3 centre should be 1.0, got {}", b.x);
    }

    #[test]
    fn env_pdf_has_support_for_bilinear_radiance_across_black_texels() {
        use rand::SeedableRng;

        let mut img = Rgb32FImage::new(4, 2);
        for j in 0..2u32 {
            for i in 0..4u32 {
                let v = if i == 2 { 1.0f32 } else { 0.0 };
                img.put_pixel(i, j, Rgb([v, v, v]));
            }
        }
        let env = EnvMapData::new(img);

        // u=0.49 lies in black column 1 but bilinear reconstruction blends in
        // texel 2, so its radiance is positive although the old texel PDF was 0.
        let u = 0.49f32;
        let v = 0.5f32;
        let theta = std::f32::consts::PI * v;
        let phi = 2.0 * std::f32::consts::PI * (u - 0.5);
        let dir = Vec3::new(theta.sin() * phi.sin(), theta.cos(), theta.sin() * phi.cos());
        assert!(env.sample(dir).luminance() > 0.0);
        assert!(env.dir_pdf(dir) > 0.0, "filtered radiance must have proposal support");

        let mut rng = rand::rngs::SmallRng::seed_from_u64(0xE11);
        for _ in 0..128 {
            let (sampled, pdf) = env.sample_dir(&mut rng);
            assert!(pdf > 0.0);
            assert!((pdf - env.dir_pdf(sampled)).abs() <= 1e-6 * pdf.max(1.0));
        }
    }

    #[test]
    fn all_black_environment_uses_uniform_sphere_pdf() {
        use rand::SeedableRng;

        let env = EnvMapData::new(Rgb32FImage::new(4, 2));
        let mut rng = rand::rngs::SmallRng::seed_from_u64(0xB1AC);
        let (dir, pdf) = env.sample_dir(&mut rng);
        let uniform_pdf = 1.0 / (4.0 * std::f32::consts::PI);
        assert!((dir.length() - 1.0).abs() < 1e-6);
        assert!((pdf - uniform_pdf).abs() < 1e-7);
        assert!((env.dir_pdf(dir) - uniform_pdf).abs() < 1e-7);
    }
}

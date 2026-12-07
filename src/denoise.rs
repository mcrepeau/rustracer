use crate::vec3::Color;
use rayon::prelude::*;

/// Denoise a linear-HDR RGB framebuffer using OIDN.
///
/// `color` is a flat f32 slice of `width × height × 3` values (already
/// averaged, not summed).  Pass non-empty `albedo` and `normal` buffers
/// (same layout) to enable the auxiliary-pass mode: OIDN uses the unlit
/// surface colour and world-space normals to guide denoising across
/// geometry boundaries, producing sharper results especially at low spp.
/// Pass empty slices to fall back to colour-only denoising.
///
/// Returns the filter or device error if OIDN fails.
pub fn denoise_rgb(
    width:  u32,
    height: u32,
    color:  Vec<f32>,
    albedo: Vec<f32>,
    normal: Vec<f32>,
) -> Result<Vec<Color>, String> {
    let device = oidn::Device::new();
    let check_device = || device.get_error().map_err(|(error, message)| format!("{error:?}: {message}"));
    check_device()?;
    let mut output = vec![0.0f32; color.len()];
    let mut filter = oidn::RayTracing::new(&device);
    filter
        .hdr(true)
        .image_dimensions(width as usize, height as usize);
    if !albedo.is_empty() && !normal.is_empty() {
        filter.albedo_normal(&albedo, &normal);
    }
    let result = filter.filter(&color, &mut output);
    check_device()?;
    result.map_err(|error| format!("{error:?}"))?;
    Ok(
        output
            .chunks_exact(3)
            .map(|c| Color::new(c[0], c[1], c[2]))
            .collect(),
    )
}

/// Blend one full-frame OIDN result in linear space. The padded gem mask
/// gets the gem strength. The surroundings ramp up over 12 pixels at 1080p.
pub(crate) fn blend_gem_surroundings(
    denoised: &mut [Color],
    raw: &[Color],
    gem_mask: &[bool],
    width: usize,
    gem: f32,
    surroundings: f32,
) {
    debug_assert_eq!(denoised.len(), raw.len());
    debug_assert_eq!(raw.len(), gem_mask.len());
    let height = gem_mask.len() / width;
    let feather = ((height as f64 / 90.0).round() as usize).max(1);
    let feather_sq = feather * feather;
    let mut horizontal = vec![feather; gem_mask.len()];

    // Start the Euclidean distance calculation with each row's distance
    // to its nearest gem pixel, capped at the feather radius.
    horizontal.par_chunks_mut(width).zip(gem_mask.par_chunks(width))
        .for_each(|(distances, mask)| {
            let mut distance = feather;
            for (out, &hit) in distances.iter_mut().zip(mask) {
                distance = if hit { 0 } else { (distance + 1).min(feather) };
                *out = distance;
            }
            distance = feather;
            for (out, &hit) in distances.iter_mut().zip(mask).rev() {
                distance = if hit { 0 } else { (distance + 1).min(feather) };
                *out = (*out).min(distance);
            }
        });

    denoised.par_iter_mut().zip(raw.par_iter()).enumerate().for_each(|(i, (den, &raw))| {
        let blend = if gem_mask[i] {
            gem
        } else {
            let x = i % width;
            let y = i / width;
            let mut nearest_sq = feather_sq;
            for row in y.saturating_sub(feather)..=(y + feather).min(height - 1) {
                let dx = horizontal[row * width + x];
                let dy = row.abs_diff(y);
                nearest_sq = nearest_sq.min(dx * dx + dy * dy);
            }
            let t = ((nearest_sq as f64).sqrt() / feather as f64) as f32;
            let fade = t * t * (3.0 - 2.0 * t);
            gem + (surroundings - gem) * fade
        };
        *den = *den * blend + raw * (1.0 - blend);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denoise_reports_invalid_image_dimensions() {
        let error = denoise_rgb(2, 2, vec![0.0; 3], Vec::new(), Vec::new()).unwrap_err();
        assert!(error.contains("InvalidImageDimensions"), "{error}");
    }

    #[test]
    fn regional_blend_feathers_from_the_padded_mask() {
        let (width, height) = (9, 270); // Three-pixel feather.
        let center = 135 * width + 4;
        let mut mask = vec![false; width * height];
        mask[center] = true;
        let raw = vec![Color::default(); mask.len()];
        let mut output = vec![Color::new(1.0, 1.0, 1.0); mask.len()];
        blend_gem_surroundings(&mut output, &raw, &mask, width, 0.95, 0.98);

        assert_eq!(output[center].x, 0.95);
        assert_eq!(output[center + 3].x, 0.98);
        assert_eq!(output[center - 3 * width].x, 0.98);
        assert_eq!(output[center + 1].x, output[center - width].x);
        assert!(output[center + 1].x > 0.95);
        assert!(output[center - width + 1].x > output[center + 1].x);
        assert!(output[center - width + 1].x < 0.98);
    }
}

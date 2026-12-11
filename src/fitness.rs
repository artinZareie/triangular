use crate::cli::FitnessMetric;
use crate::geometry::{Shape, for_each_span};
use std::sync::Arc;

/// Pluggable objective function interface. Lower scores indicate better approximations.
///
/// Implement this trait to swap in custom perceptual losses, edge-weighted metrics,
/// SSIM approximations, or saliency maps without touching the GA or greedy solvers.
pub trait FitnessFunction: Send + Sync {
    /// Human-readable metric identifier for logging and UI display.
    fn name(&self) -> &'static str;

    /// Full-image loss between `rendered` RGB buffer and `target` RGB buffer.
    fn evaluate(&self, rendered: &[u8], target: &[u8]) -> f64;

    /// Per-pixel error map (`w * h` elements) used to guide spatial sampling toward high-error regions.
    fn error_map(&self, rendered: &[u8], target: &[u8], npx: usize) -> Vec<u32> {
        let mut errs = Vec::with_capacity(npx);
        for i in 0..npx {
            let o = i * 3;
            let dr = (rendered[o] as i32 - target[o] as i32).unsigned_abs();
            let dg = (rendered[o + 1] as i32 - target[o + 1] as i32).unsigned_abs();
            let db = (rendered[o + 2] as i32 - target[o + 2] as i32).unsigned_abs();
            errs.push(dr * dr + dg * dg + db * db);
        }
        errs
    }

    /// Incremental change in total unnormalized error when drawing `shape` onto `current`.
    /// Returning a negative value means `shape` improves the approximation.
    ///
    /// Defaults to computing span-local delta via `pixel_error`, so custom metrics work
    /// automatically with the greedy solver while still allowing fast closed-form overrides.
    fn evaluate_span_delta(
        &self,
        shape: &Shape,
        current: &[u8],
        target: &[u8],
        w: i32,
        h: i32,
    ) -> Option<f64> {
        let a = shape.a;
        if a <= 0 {
            return None;
        }
        let ia = 256 - a;
        let mut delta = 0.0f64;
        let mut covered = false;

        for_each_span(&shape.p, w, h, |y, xs, xe| {
            covered = true;
            for x in xs..=xe {
                let o = ((y * w + x) * 3) as usize;
                let old_px = [current[o], current[o + 1], current[o + 2]];
                let new_px = [
                    ((old_px[0] as i32 * ia + shape.c[0] as i32 * a) >> 8) as u8,
                    ((old_px[1] as i32 * ia + shape.c[1] as i32 * a) >> 8) as u8,
                    ((old_px[2] as i32 * ia + shape.c[2] as i32 * a) >> 8) as u8,
                ];
                let tgt_px = [target[o], target[o + 1], target[o + 2]];
                delta += self.pixel_error(new_px, tgt_px) - self.pixel_error(old_px, tgt_px);
            }
        });

        if covered { Some(delta) } else { None }
    }

    /// Single-pixel error contribution used by the default `evaluate_span_delta` implementation.
    fn pixel_error(&self, rendered: [u8; 3], target: [u8; 3]) -> f64 {
        let dr = rendered[0] as f64 - target[0] as f64;
        let dg = rendered[1] as f64 - target[1] as f64;
        let db = rendered[2] as f64 - target[2] as f64;
        dr * dr + dg * dg + db * db
    }
}

pub fn build_fitness(metric: FitnessMetric) -> Arc<dyn FitnessFunction> {
    match metric {
        FitnessMetric::Mse => Arc::new(MseFitness),
        FitnessMetric::Rms => Arc::new(RmsFitness),
        FitnessMetric::Mae => Arc::new(MaeFitness),
        FitnessMetric::Perceptual => Arc::new(PerceptualFitness),
    }
}

#[derive(Default)]
pub struct MseFitness;

impl FitnessFunction for MseFitness {
    fn name(&self) -> &'static str {
        "mse"
    }

    fn evaluate(&self, rendered: &[u8], target: &[u8]) -> f64 {
        let mut sum: u64 = 0;
        for (&r, &t) in rendered.iter().zip(target.iter()) {
            let d = r as i64 - t as i64;
            sum += (d * d) as u64;
        }
        sum as f64 / target.len().max(1) as f64
    }

    fn evaluate_span_delta(
        &self,
        shape: &Shape,
        current: &[u8],
        target: &[u8],
        w: i32,
        h: i32,
    ) -> Option<f64> {
        let a = shape.a as i64;
        if a <= 0 {
            return None;
        }
        let ia = 256 - a;
        let mut delta = 0i64;
        let mut covered = false;

        for_each_span(&shape.p, w, h, |y, xs, xe| {
            covered = true;
            for x in xs..=xe {
                let o = ((y * w + x) * 3) as usize;
                for k in 0..3 {
                    let old = current[o + k] as i64;
                    let new = (old * ia + shape.c[k] as i64 * a) >> 8;
                    let t = target[o + k] as i64;
                    delta += (new - t) * (new - t) - (old - t) * (old - t);
                }
            }
        });

        if covered { Some(delta as f64) } else { None }
    }
}

#[derive(Default)]
pub struct RmsFitness;

impl FitnessFunction for RmsFitness {
    fn name(&self) -> &'static str {
        "rms"
    }

    fn evaluate(&self, rendered: &[u8], target: &[u8]) -> f64 {
        MseFitness.evaluate(rendered, target).sqrt()
    }
}

#[derive(Default)]
pub struct MaeFitness;

impl FitnessFunction for MaeFitness {
    fn name(&self) -> &'static str {
        "mae"
    }

    fn evaluate(&self, rendered: &[u8], target: &[u8]) -> f64 {
        let mut sum: u64 = 0;
        for (&r, &t) in rendered.iter().zip(target.iter()) {
            sum += (r as i32 - t as i32).unsigned_abs() as u64;
        }
        sum as f64 / target.len().max(1) as f64
    }

    fn pixel_error(&self, rendered: [u8; 3], target: [u8; 3]) -> f64 {
        let dr = (rendered[0] as i32 - target[0] as i32).abs() as f64;
        let dg = (rendered[1] as i32 - target[1] as i32).abs() as f64;
        let db = (rendered[2] as i32 - target[2] as i32).abs() as f64;
        dr + dg + db
    }

    fn error_map(&self, rendered: &[u8], target: &[u8], npx: usize) -> Vec<u32> {
        let mut errs = Vec::with_capacity(npx);
        for i in 0..npx {
            let o = i * 3;
            let dr = (rendered[o] as i32 - target[o] as i32).unsigned_abs();
            let dg = (rendered[o + 1] as i32 - target[o + 1] as i32).unsigned_abs();
            let db = (rendered[o + 2] as i32 - target[o + 2] as i32).unsigned_abs();
            errs.push(dr + dg + db);
        }
        errs
    }
}

#[derive(Default)]
pub struct PerceptualFitness;

impl FitnessFunction for PerceptualFitness {
    fn name(&self) -> &'static str {
        "perceptual"
    }

    fn evaluate(&self, rendered: &[u8], target: &[u8]) -> f64 {
        let npx = (target.len() / 3).max(1);
        let mut sum = 0.0f64;
        for i in 0..npx {
            let o = i * 3;
            sum += self.pixel_error(
                [rendered[o], rendered[o + 1], rendered[o + 2]],
                [target[o], target[o + 1], target[o + 2]],
            );
        }
        sum / (npx * 3) as f64
    }

    fn pixel_error(&self, rendered: [u8; 3], target: [u8; 3]) -> f64 {
        let rmean = (rendered[0] as f64 + target[0] as f64) * 0.5;
        let dr = rendered[0] as f64 - target[0] as f64;
        let dg = rendered[1] as f64 - target[1] as f64;
        let db = rendered[2] as f64 - target[2] as f64;
        let wr = 2.0 + rmean / 256.0;
        let wg = 4.0;
        let wb = 2.0 + (255.0 - rmean) / 256.0;
        (wr * dr * dr + wg * dg * dg + wb * db * db) / 3.0
    }
}

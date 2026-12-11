use crate::geometry::{Shape, clamp_u8_delta};
use rand::Rng;

pub fn sample_guided_point(
    rng: &mut impl Rng,
    target: &[u8],
    err_map: Option<&[u32]>,
    w: i32,
    h: i32,
) -> (f32, f32, [u8; 3]) {
    let npx = (w * h) as usize;
    let mut best_idx = rng.random_range(0..npx);
    if let Some(errs) = err_map {
        let mut best_err = errs[best_idx];
        for _ in 0..16 {
            let idx = rng.random_range(0..npx);
            if errs[idx] >= best_err {
                best_err = errs[idx];
                best_idx = idx;
            }
        }
    }
    let x = (best_idx as i32 % w) as f32 + 0.5;
    let y = (best_idx as i32 / w) as f32 + 0.5;
    let o = best_idx * 3;
    (x, y, [target[o], target[o + 1], target[o + 2]])
}

pub fn log_step(rng: &mut impl Rng, max: f32) -> f32 {
    max.max(1.5).powf(rng.random::<f32>())
}

pub fn random_shape(
    rng: &mut impl Rng,
    target: &[u8],
    err_map: Option<&[u32]>,
    w: i32,
    h: i32,
    spread_scale: f32,
    min_alpha: i32,
    max_alpha: i32,
) -> Shape {
    let (wf, hf) = (w as f32, h as f32);
    let (cx, cy, rgb) = sample_guided_point(rng, target, err_map, w, h);
    let r = (wf.max(hf) * spread_scale * rng.random_range(0.2..=1.0)).max(3.0);
    let mut p = [(0.0, 0.0); 3];
    for v in &mut p {
        v.0 = (cx + rng.random_range(-r..=r)).clamp(0.0, wf);
        v.1 = (cy + rng.random_range(-r..=r)).clamp(0.0, hf);
    }
    let lo = min_alpha.min(max_alpha);
    let hi = min_alpha.max(max_alpha);
    Shape {
        p,
        a: rng.random_range(lo..=hi),
        c: [
            clamp_u8_delta(rgb[0], rng.random_range(-32..=32)),
            clamp_u8_delta(rgb[1], rng.random_range(-32..=32)),
            clamp_u8_delta(rgb[2], rng.random_range(-32..=32)),
        ],
    }
}

pub fn mutate_shape(
    s: &mut Shape,
    rng: &mut impl Rng,
    target: &[u8],
    err_map: &[u32],
    w: i32,
    h: i32,
    step_scale: f32,
    reseed_scale: f32,
    min_alpha: i32,
    max_alpha: i32,
) {
    let (wf, hf) = (w as f32, h as f32);
    let max_step = wf.max(hf) * step_scale;
    let lo = min_alpha.min(max_alpha);
    let hi = min_alpha.max(max_alpha);

    match rng.random_range(0..12) {
        0..=5 => {
            let v = rng.random_range(0..3);
            let step = log_step(rng, max_step);
            s.p[v].0 = (s.p[v].0 + rng.random_range(-step..=step)).clamp(0.0, wf);
            s.p[v].1 = (s.p[v].1 + rng.random_range(-step..=step)).clamp(0.0, hf);
        }
        6 => {
            let step = log_step(rng, max_step);
            let dx = rng.random_range(-step..=step);
            let dy = rng.random_range(-step..=step);
            for v in &mut s.p {
                v.0 = (v.0 + dx).clamp(0.0, wf);
                v.1 = (v.1 + dy).clamp(0.0, hf);
            }
        }
        7 => {
            let (cx_f, cy_f) = s.centroid();
            let cx = cx_f.clamp(0.0, wf - 1.0) as i32;
            let cy = cy_f.clamp(0.0, hf - 1.0) as i32;
            let o = ((cy * w + cx) * 3) as usize;
            for k in 0..3 {
                s.c[k] = clamp_u8_delta(target[o + k], rng.random_range(-24..=24));
            }
        }
        8..=9 => {
            let d = 28.0f32.powf(rng.random::<f32>()) as i16;
            for k in 0..3 {
                s.c[k] = clamp_u8_delta(s.c[k], rng.random_range(-d..=d));
            }
        }
        10..=11 => {
            let d = 36.0f32.powf(rng.random::<f32>()) as i32;
            s.a = (s.a + rng.random_range(-d..=d)).clamp(lo, hi);
        }
        _ => {
            *s = random_shape(rng, target, Some(err_map), w, h, reseed_scale, lo, hi);
        }
    }
}

pub fn crossover(a: &[Shape], b: &[Shape], rng: &mut impl Rng) -> Vec<Shape> {
    let len = a.len().min(b.len());
    let mut child = Vec::with_capacity(len);
    for i in 0..len {
        if rng.random_bool(0.5) {
            child.push(a[i]);
        } else {
            child.push(b[i]);
        }
    }
    child
}

pub fn mutation_count(rng: &mut impl Rng, mean: f32) -> usize {
    let q = 1.0 - 1.0 / mean.max(1.0);
    let mut k = 1;
    while k < 24 && rng.random::<f32>() < q {
        k += 1;
    }
    k
}

pub fn mutate_individual(
    ind: &mut [Shape],
    count: usize,
    rng: &mut impl Rng,
    target: &[u8],
    err_map: &[u32],
    w: i32,
    h: i32,
    step_scale: f32,
    reseed_scale: f32,
    min_alpha: i32,
    max_alpha: i32,
) {
    if ind.is_empty() {
        return;
    }
    for _ in 0..count {
        let idx = rng.random_range(0..ind.len());
        mutate_shape(
            &mut ind[idx],
            rng,
            target,
            err_map,
            w,
            h,
            step_scale,
            reseed_scale,
            min_alpha,
            max_alpha,
        );
    }
}

pub fn tournament_select<'a>(
    population: &'a [Vec<Shape>],
    fitnesses: &[f64],
    tournament_size: usize,
    rng: &mut impl Rng,
) -> &'a [Shape] {
    let k = tournament_size.max(1).min(population.len());
    let mut best = rng.random_range(0..population.len());
    for _ in 1..k {
        let idx = rng.random_range(0..population.len());
        if fitnesses[idx] < fitnesses[best] {
            best = idx;
        }
    }
    &population[best]
}

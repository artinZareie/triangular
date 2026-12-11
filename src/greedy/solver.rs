use crate::cli::{Args, GreedyColorMode};
use crate::fitness::FitnessFunction;
use crate::ga::operators::random_shape;
use crate::geometry::{Shape, clamp_u8_delta, for_each_span};
use crate::renderer::{blank_canvas, draw_shape};
use rand::Rng;
use rayon::prelude::*;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct GreedyConfig {
    pub max_shapes: usize,
    pub candidates: usize,
    pub refine: usize,
    pub climb_steps: usize,
    pub batch_size: usize,
    pub color_mode: GreedyColorMode,
    pub min_alpha: i32,
    pub max_alpha: i32,
    pub spread_start: f32,
    pub spread_end: f32,
    pub step_scale: f32,
    pub error_guided: bool,
    pub early_stop: bool,
}

impl From<&Args> for GreedyConfig {
    fn from(args: &Args) -> Self {
        Self {
            max_shapes: args.n,
            candidates: args.greedy_candidates.max(1),
            refine: args.greedy_refine.max(1),
            climb_steps: args.greedy_climb,
            batch_size: args.greedy_batch.max(1),
            color_mode: args.greedy_color,
            min_alpha: args.greedy_min_alpha.clamp(1, 256),
            max_alpha: args.greedy_max_alpha.clamp(1, 256),
            spread_start: args.greedy_spread_start.max(0.01),
            spread_end: args.greedy_spread_end.max(0.005),
            step_scale: args.greedy_step_scale.max(0.001),
            error_guided: args.greedy_error_guided,
            early_stop: args.greedy_early_stop,
        }
    }
}

pub struct GreedySolver {
    config: GreedyConfig,
    fitness: Arc<dyn FitnessFunction>,
    target: Vec<u8>,
    w: i32,
    h: i32,
    out_w: i32,
    out_h: i32,
    kx: f32,
    ky: f32,
    canvas: Vec<u8>,
    out_canvas: Vec<u8>,
    shapes: Vec<Shape>,
    current_fitness: f64,
    exhausted: bool,
}

impl GreedySolver {
    pub fn new(
        config: GreedyConfig,
        fitness: Arc<dyn FitnessFunction>,
        target: Vec<u8>,
        bg: [u8; 3],
        w: i32,
        h: i32,
        out_w: i32,
        out_h: i32,
        kx: f32,
        ky: f32,
    ) -> Self {
        let canvas = blank_canvas(bg, w, h);
        let out_canvas = blank_canvas(bg, out_w, out_h);
        let current_fitness = fitness.evaluate(&canvas, &target);

        Self {
            config,
            fitness,
            target,
            w,
            h,
            out_w,
            out_h,
            kx,
            ky,
            canvas,
            out_canvas,
            shapes: Vec::new(),
            current_fitness,
            exhausted: false,
        }
    }

    pub fn is_done(&self) -> bool {
        self.shapes.len() >= self.config.max_shapes || self.exhausted
    }

    pub fn step_batch(&mut self) -> usize {
        let mut placed = 0;
        for _ in 0..self.config.batch_size {
            if self.is_done() {
                break;
            }
            if !self.step_one() {
                if self.config.early_stop {
                    self.exhausted = true;
                }
                break;
            }
            placed += 1;
        }
        placed
    }

    pub fn step_one(&mut self) -> bool {
        if self.is_done() {
            return false;
        }

        let progress = self.shapes.len() as f32 / self.config.max_shapes.max(1) as f32;
        let spread = self.config.spread_start * (1.0 - progress) + self.config.spread_end * progress;
        let npx = (self.w * self.h) as usize;
        let err_map = if self.config.error_guided {
            Some(self.fitness.error_map(&self.canvas, &self.target, npx))
        } else {
            None
        };

        let mut cands: Vec<(f64, Shape)> = (0..self.config.candidates)
            .into_par_iter()
            .filter_map(|_| {
                let mut rng = rand::rng();
                let mut s = random_shape(
                    &mut rng,
                    &self.target,
                    err_map.as_deref(),
                    self.w,
                    self.h,
                    spread,
                    self.config.min_alpha,
                    self.config.max_alpha,
                );
                let (d, c) = self.eval_candidate(&s)?;
                s.c = c;
                Some((d, s))
            })
            .collect();

        if cands.is_empty() {
            return false;
        }

        cands.sort_by(|a, b| a.0.total_cmp(&b.0));
        cands.truncate(self.config.refine);

        let best = cands
            .into_par_iter()
            .map(|(mut d, mut s)| {
                let mut rng = rand::rng();
                for _ in 0..self.config.climb_steps {
                    let mut n = self.mutate_candidate(&s, &mut rng, progress);
                    if let Some((nd, c)) = self.eval_candidate(&n) {
                        if nd < d {
                            n.c = c;
                            s = n;
                            d = nd;
                        }
                    }
                }
                (d, s)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();

        let (delta, shape) = best;
        if delta < 0.0 {
            draw_shape(&shape, &mut self.canvas, self.w, self.h, 1.0, 1.0);
            draw_shape(
                &shape,
                &mut self.out_canvas,
                self.out_w,
                self.out_h,
                self.kx,
                self.ky,
            );
            self.shapes.push(shape);
            self.current_fitness = self.fitness.evaluate(&self.canvas, &self.target);
            true
        } else {
            false
        }
    }

    fn eval_candidate(&self, s: &Shape) -> Option<(f64, [u8; 3])> {
        let color = self.resolve_color(s)?;
        let colored = Shape { c: color, ..*s };
        let delta = self.fitness.evaluate_span_delta(
            &colored,
            &self.canvas,
            &self.target,
            self.w,
            self.h,
        )?;
        Some((delta, color))
    }

    fn resolve_color(&self, s: &Shape) -> Option<[u8; 3]> {
        match self.config.color_mode {
            GreedyColorMode::Analytical => {
                let a = s.a as i64;
                if a <= 0 {
                    return None;
                }
                let ia = 256 - a;
                let mut sum = [0i64; 3];
                let mut cnt = 0i64;
                for_each_span(&s.p, self.w, self.h, |y, xs, xe| {
                    for x in xs..=xe {
                        let o = ((y * self.w + x) * 3) as usize;
                        for k in 0..3 {
                            sum[k] += self.target[o + k] as i64 * 256 - self.canvas[o + k] as i64 * ia;
                        }
                        cnt += 1;
                    }
                });
                if cnt == 0 {
                    return None;
                }
                Some([
                    (sum[0] / (a * cnt)).clamp(0, 255) as u8,
                    (sum[1] / (a * cnt)).clamp(0, 255) as u8,
                    (sum[2] / (a * cnt)).clamp(0, 255) as u8,
                ])
            }
            GreedyColorMode::Centroid => {
                let (cx, cy) = s.centroid();
                let x = cx.clamp(0.0, self.w as f32 - 1.0) as i32;
                let y = cy.clamp(0.0, self.h as f32 - 1.0) as i32;
                let o = ((y * self.w + x) * 3) as usize;
                Some([self.target[o], self.target[o + 1], self.target[o + 2]])
            }
            GreedyColorMode::Average => {
                let mut sum = [0u64; 3];
                let mut cnt = 0u64;
                for_each_span(&s.p, self.w, self.h, |y, xs, xe| {
                    for x in xs..=xe {
                        let o = ((y * self.w + x) * 3) as usize;
                        sum[0] += self.target[o] as u64;
                        sum[1] += self.target[o + 1] as u64;
                        sum[2] += self.target[o + 2] as u64;
                        cnt += 1;
                    }
                });
                if cnt == 0 {
                    return None;
                }
                Some([
                    (sum[0] / cnt) as u8,
                    (sum[1] / cnt) as u8,
                    (sum[2] / cnt) as u8,
                ])
            }
        }
    }

    fn mutate_candidate(&self, s: &Shape, rng: &mut impl Rng, progress: f32) -> Shape {
        let (wf, hf) = (self.w as f32, self.h as f32);
        let step = (wf.max(hf) * self.config.step_scale * (1.0 - 0.8 * progress)).max(1.5);
        let lo = self.config.min_alpha.min(self.config.max_alpha);
        let hi = self.config.min_alpha.max(self.config.max_alpha);
        let mut n = *s;

        let choices = if self.config.color_mode == GreedyColorMode::Analytical {
            8
        } else {
            10
        };

        match rng.random_range(0..choices) {
            0..=5 => {
                let v = rng.random_range(0..3);
                if rng.random_bool(0.5) {
                    n.p[v].0 = (n.p[v].0 + rng.random_range(-step..=step)).clamp(0.0, wf);
                } else {
                    n.p[v].1 = (n.p[v].1 + rng.random_range(-step..=step)).clamp(0.0, hf);
                }
            }
            6 => {
                n.a = (n.a + rng.random_range(-32..=32)).clamp(lo, hi);
            }
            7 => {
                let dx = rng.random_range(-step..=step);
                let dy = rng.random_range(-step..=step);
                for v in &mut n.p {
                    v.0 = (v.0 + dx).clamp(0.0, wf);
                    v.1 = (v.1 + dy).clamp(0.0, hf);
                }
            }
            _ => {
                for k in 0..3 {
                    n.c[k] = clamp_u8_delta(n.c[k], rng.random_range(-24..=24));
                }
            }
        }
        n
    }

    pub fn canvas(&self) -> &[u8] {
        &self.canvas
    }

    pub fn out_canvas(&self) -> &[u8] {
        &self.out_canvas
    }

    pub fn placed_count(&self) -> usize {
        self.shapes.len()
    }

    pub fn current_fitness(&self) -> f64 {
        self.current_fitness
    }
}

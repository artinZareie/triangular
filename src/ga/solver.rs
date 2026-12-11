use crate::cli::Args;
use crate::fitness::FitnessFunction;
use crate::ga::operators::{
    crossover, mutate_individual, mutation_count, random_shape, tournament_select,
};
use crate::geometry::Shape;
use crate::renderer::render_shapes;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct GaConfig {
    pub num_shapes: usize,
    pub population_size: usize,
    pub mean_mutations: f32,
    pub crossover_rate: f32,
    pub tournament_size: usize,
    pub elitism: usize,
    pub max_generations: usize,
    pub restart_after: usize,
    pub min_alpha: i32,
    pub max_alpha: i32,
}

impl From<&Args> for GaConfig {
    fn from(args: &Args) -> Self {
        Self {
            num_shapes: args.n,
            population_size: args.population_size.max(2),
            mean_mutations: args.mutations.max(1.0),
            crossover_rate: args.crossover_rate.clamp(0.0, 1.0),
            tournament_size: args.tournament_size.max(1),
            elitism: args.elitism.min(args.population_size.saturating_sub(1)),
            max_generations: args.generations.max(1),
            restart_after: args.restart_after.max(1),
            min_alpha: args.ga_min_alpha.clamp(1, 255),
            max_alpha: args.ga_max_alpha.clamp(1, 255),
        }
    }
}

pub struct GaSolver {
    config: GaConfig,
    fitness: Arc<dyn FitnessFunction>,
    target: Vec<u8>,
    bg: [u8; 3],
    w: i32,
    h: i32,
    population: Vec<Vec<Shape>>,
    best_individual: Vec<Shape>,
    best_fitness: f64,
    best_canvas: Vec<u8>,
    err_map: Vec<u32>,
    generation: usize,
    stale_gens: usize,
    rng: StdRng,
}

impl GaSolver {
    pub fn new(
        config: GaConfig,
        fitness: Arc<dyn FitnessFunction>,
        target: Vec<u8>,
        bg: [u8; 3],
        w: i32,
        h: i32,
        seed: Option<u64>,
    ) -> Self {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };

        let population: Vec<Vec<Shape>> = (0..config.population_size)
            .map(|_| {
                (0..config.num_shapes)
                    .map(|i| {
                        let t = i as f32 / config.num_shapes.max(1) as f32;
                        let spread = 0.5 * (1.0 - t) + 0.12 * t;
                        random_shape(
                            &mut rng,
                            &target,
                            None,
                            w,
                            h,
                            spread,
                            config.min_alpha,
                            config.max_alpha,
                        )
                    })
                    .collect()
            })
            .collect();

        let best_individual = population[0].clone();
        let best_canvas = render_shapes(&best_individual, bg, w, h, 1.0, 1.0);
        let npx = (w * h) as usize;
        let err_map = fitness.error_map(&best_canvas, &target, npx);

        Self {
            config,
            fitness,
            target,
            bg,
            w,
            h,
            population,
            best_individual,
            best_fitness: f64::INFINITY,
            best_canvas,
            err_map,
            generation: 0,
            stale_gens: 0,
            rng,
        }
    }

    pub fn step(&mut self) {
        let progress = self.generation as f32 / self.config.max_generations as f32;
        let npx = (self.w * self.h) as usize;

        let fitnesses: Vec<f64> = self
            .population
            .par_iter()
            .map(|ind| {
                let rendered = render_shapes(ind, self.bg, self.w, self.h, 1.0, 1.0);
                self.fitness.evaluate(&rendered, &self.target)
            })
            .collect();

        let mut gen_best = 0;
        for (i, &f) in fitnesses.iter().enumerate() {
            if f < fitnesses[gen_best] {
                gen_best = i;
            }
        }

        if fitnesses[gen_best] + 1e-9 < self.best_fitness {
            self.best_fitness = fitnesses[gen_best];
            self.best_individual = self.population[gen_best].clone();
            self.best_canvas =
                render_shapes(&self.best_individual, self.bg, self.w, self.h, 1.0, 1.0);
            self.err_map = self.fitness.error_map(&self.best_canvas, &self.target, npx);
            self.stale_gens = 0;
        } else {
            self.stale_gens += 1;
        }

        let step_scale = 0.15 * (1.0 - 0.5 * progress);
        let reseed_scale = 0.35 * (1.0 - 0.6 * progress) + 0.05;

        let mut order: Vec<usize> = (0..self.population.len()).collect();
        order.sort_by(|&i, &j| fitnesses[i].total_cmp(&fitnesses[j]));

        let mut next_pop: Vec<Vec<Shape>> = Vec::with_capacity(self.config.population_size);
        for &idx in order.iter().take(self.config.elitism) {
            next_pop.push(self.population[idx].clone());
        }

        let need = self.config.population_size - next_pop.len();
        let pop_ref = &self.population;
        let fit_ref = &fitnesses;
        let tgt_ref = &self.target;
        let err_ref = &self.err_map;
        let cfg = &self.config;
        let (w, h) = (self.w, self.h);

        let children: Vec<Vec<Shape>> = (0..need)
            .into_par_iter()
            .map(|_| {
                let mut r = rand::rng();
                let p1 = tournament_select(pop_ref, fit_ref, cfg.tournament_size, &mut r);
                let mut child = if r.random::<f32>() < cfg.crossover_rate {
                    let p2 = tournament_select(pop_ref, fit_ref, cfg.tournament_size, &mut r);
                    crossover(p1, p2, &mut r)
                } else {
                    p1.to_vec()
                };
                let k = mutation_count(&mut r, cfg.mean_mutations);
                mutate_individual(
                    &mut child,
                    k,
                    &mut r,
                    tgt_ref,
                    err_ref,
                    w,
                    h,
                    step_scale,
                    reseed_scale,
                    cfg.min_alpha,
                    cfg.max_alpha,
                );
                if child.len() > 1 && r.random::<f32>() < 0.05 {
                    let i = r.random_range(0..child.len() - 1);
                    child.swap(i, i + 1);
                }
                child
            })
            .collect();
        next_pop.extend(children);

        if self.stale_gens > 0 && self.stale_gens % self.config.restart_after == 0 {
            let half = self.config.population_size / 2;
            let start = next_pop
                .len()
                .saturating_sub(half)
                .max(self.config.elitism);
            for slot in next_pop.iter_mut().skip(start) {
                let mut c = self.best_individual.clone();
                mutate_individual(
                    &mut c,
                    10,
                    &mut self.rng,
                    &self.target,
                    &self.err_map,
                    self.w,
                    self.h,
                    step_scale,
                    reseed_scale,
                    self.config.min_alpha,
                    self.config.max_alpha,
                );
                *slot = c;
            }
        }

        self.population = next_pop;
        self.generation += 1;
    }

    pub fn render_at(&self, out_w: i32, out_h: i32, kx: f32, ky: f32) -> Vec<u8> {
        render_shapes(&self.best_individual, self.bg, out_w, out_h, kx, ky)
    }

    pub fn best_canvas(&self) -> &[u8] {
        &self.best_canvas
    }

    pub fn best_fitness(&self) -> f64 {
        self.best_fitness
    }

    pub fn generation(&self) -> usize {
        self.generation
    }

    pub fn stale_gens(&self) -> usize {
        self.stale_gens
    }
}

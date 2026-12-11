use clap::{Parser, ValueEnum};
use std::path::PathBuf;

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub enum Mode {
    /// Run both GA and greedy optimization side-by-side
    Both,
    /// Run only the genetic algorithm
    Ga,
    /// Run only the greedy constructive solver
    Greedy,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub enum FitnessMetric {
    /// Mean Squared Error (L2 squared in RGB)
    Mse,
    /// Root Mean Squared Error
    Rms,
    /// Mean Absolute Error (L1 in RGB)
    Mae,
    /// Perceptually weighted RGB distance (redmean approximation)
    Perceptual,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub enum GreedyColorMode {
    /// Analytically solve optimal RGB color for MSE (fast, exact for L2)
    Analytical,
    /// Sample color from target image at triangle centroid
    Centroid,
    /// Average target RGB across covered pixels and perturb during hill-climbing
    Average,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub enum BackgroundMode {
    /// Average RGB color of the target image
    Mean,
    /// Solid black background
    Black,
    /// Solid white background
    White,
    /// Median RGB color of the target image
    Median,
}

#[derive(Parser, Debug, Clone)]
#[command(
    name = "triangular",
    version,
    about = "Approximate images with semi-transparent triangles via GA and greedy hill-climbing"
)]
pub struct Args {
    /// Input image file or directory of images for batch processing
    pub file: PathBuf,

    /// Execution mode
    #[arg(long, value_enum, default_value_t = Mode::Both)]
    pub mode: Mode,

    /// Fitness function used to score rendered approximations
    #[arg(long, value_enum, default_value_t = FitnessMetric::Mse)]
    pub fitness: FitnessMetric,

    /// Background initialization strategy
    #[arg(long, value_enum, default_value_t = BackgroundMode::Mean)]
    pub background: BackgroundMode,

    /// Number of triangles per approximation
    #[arg(long, short = 'n', default_value_t = 250)]
    pub n: usize,

    /// GA population size
    #[arg(long, default_value_t = 40)]
    pub population_size: usize,

    /// Mean number of shape mutations per offspring
    #[arg(long, default_value_t = 2.0)]
    pub mutations: f32,

    /// Probability of uniform crossover between two parents
    #[arg(long, default_value_t = 0.5)]
    pub crossover_rate: f32,

    /// Tournament selection pool size
    #[arg(long, default_value_t = 3)]
    pub tournament_size: usize,

    /// Number of top individuals preserved unchanged each generation
    #[arg(long, default_value_t = 2)]
    pub elitism: usize,

    /// Total GA generations (or max loop iterations when running both modes)
    #[arg(long, default_value_t = 20000)]
    pub generations: usize,

    /// Generations without improvement before partial population reseed
    #[arg(long, default_value_t = 150)]
    pub restart_after: usize,

    /// Minimum triangle alpha [1..=255] for GA
    #[arg(long, default_value_t = 16)]
    pub ga_min_alpha: i32,

    /// Maximum triangle alpha [1..=255] for GA
    #[arg(long, default_value_t = 255)]
    pub ga_max_alpha: i32,

    /// Number of random candidate triangles sampled per greedy step
    #[arg(long, default_value_t = 200)]
    pub greedy_candidates: usize,

    /// Top candidates retained for parallel hill-climbing per greedy step
    #[arg(long, default_value_t = 4)]
    pub greedy_refine: usize,

    /// Hill-climbing iterations per retained candidate in greedy mode
    #[arg(long, default_value_t = 150)]
    pub greedy_climb: usize,

    /// Number of greedy triangles placed per main loop tick
    #[arg(long, default_value_t = 1)]
    pub greedy_batch: usize,

    /// Color selection strategy for greedy triangles
    #[arg(long, value_enum, default_value_t = GreedyColorMode::Analytical)]
    pub greedy_color: GreedyColorMode,

    /// Minimum triangle alpha [1..=256] for greedy placement
    #[arg(long, default_value_t = 48)]
    pub greedy_min_alpha: i32,

    /// Maximum triangle alpha [1..=256] for greedy placement
    #[arg(long, default_value_t = 256)]
    pub greedy_max_alpha: i32,

    /// Initial spatial spread ratio for greedy candidate triangles
    #[arg(long, default_value_t = 0.55)]
    pub greedy_spread_start: f32,

    /// Final spatial spread ratio for greedy candidate triangles
    #[arg(long, default_value_t = 0.05)]
    pub greedy_spread_end: f32,

    /// Mutation step size ratio for greedy hill-climbing
    #[arg(long, default_value_t = 0.08)]
    pub greedy_step_scale: f32,

    /// Guide candidate sampling toward high-error pixels in greedy mode
    #[arg(long, default_value_t = true)]
    pub greedy_error_guided: bool,

    /// Stop greedy placement early if no candidate improves fitness
    #[arg(long, default_value_t = false)]
    pub greedy_early_stop: bool,

    /// Optimization working resolution scale relative to input image
    #[arg(long, default_value_t = 0.35)]
    pub scale: f32,

    /// Output image/GIF resolution scale relative to input image
    #[arg(long, default_value_t = 1.0)]
    pub output_scale: f32,

    /// GA output GIF path (or root directory in batch mode)
    #[arg(long, short = 'o', default_value = "output.gif")]
    pub output: PathBuf,

    /// Greedy output GIF path
    #[arg(long)]
    pub greedy_output: Option<PathBuf>,

    /// Side-by-side comparison GIF path
    #[arg(long)]
    pub combined_output: Option<PathBuf>,

    /// Final GA PNG output path
    #[arg(long)]
    pub final_output: Option<PathBuf>,

    /// Final greedy PNG output path
    #[arg(long)]
    pub greedy_final_output: Option<PathBuf>,

    /// Record a GIF frame every N steps
    #[arg(long, default_value_t = 200)]
    pub frame_every: usize,

    /// Optimization steps executed per UI frame
    #[arg(long, default_value_t = 5)]
    pub steps_per_frame: usize,

    /// Run headless without opening a preview window
    #[arg(long, default_value_t = false)]
    pub headless: bool,

    /// Optional deterministic RNG seed
    #[arg(long)]
    pub seed: Option<u64>,
}

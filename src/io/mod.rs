pub mod encoder;
pub mod paths;

pub use encoder::{GifRecorder, make_triptych, to_rgba};
pub use paths::{OutputTargets, collect_batch_images, resolve_outputs};

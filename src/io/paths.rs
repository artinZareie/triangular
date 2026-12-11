use crate::cli::Args;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct OutputTargets {
    pub ga_gif: PathBuf,
    pub greedy_gif: PathBuf,
    pub combined_gif: PathBuf,
    pub final_png: PathBuf,
    pub greedy_final_png: PathBuf,
}

pub fn is_image_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tiff" | "tif"
    )
}

pub fn collect_batch_images(dir: &Path) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if is_image_file(&path) {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

pub fn resolve_outputs(
    args: &Args,
    batch_dir: Option<&Path>,
    item_path: &Path,
) -> Result<OutputTargets, Box<dyn Error>> {
    if batch_dir.is_some() {
        let stem = item_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("image");
        let sub_dir = if args.output.extension().is_none() {
            args.output.join(stem)
        } else {
            PathBuf::from(format!("{stem}_out"))
        };
        fs::create_dir_all(&sub_dir)?;
        Ok(OutputTargets {
            ga_gif: sub_dir.join("output.gif"),
            greedy_gif: sub_dir.join("greedy.gif"),
            combined_gif: sub_dir.join("combined.gif"),
            final_png: sub_dir.join("output.png"),
            greedy_final_png: sub_dir.join("greedy.png"),
        })
    } else {
        let final_png = args
            .final_output
            .clone()
            .unwrap_or_else(|| args.output.with_extension("png"));
        let greedy_gif = args
            .greedy_output
            .clone()
            .unwrap_or_else(|| PathBuf::from("greedy.gif"));
        let greedy_final_png = args
            .greedy_final_output
            .clone()
            .unwrap_or_else(|| greedy_gif.with_extension("png"));
        let combined_gif = args
            .combined_output
            .clone()
            .unwrap_or_else(|| PathBuf::from("combined.gif"));
        Ok(OutputTargets {
            ga_gif: args.output.clone(),
            greedy_gif,
            combined_gif,
            final_png,
            greedy_final_png,
        })
    }
}

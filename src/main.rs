use clap::Parser;
use image::imageops::FilterType;
use image::{ImageReader, RgbImage};
use macroquad::prelude::{KeyCode, Texture2D, is_key_pressed, next_frame};
use std::error::Error;
use std::path::Path;
use triangular::cli::{Args, Mode};
use triangular::fitness::build_fitness;
use triangular::ga::{GaConfig, GaSolver};
use triangular::greedy::{GreedyConfig, GreedySolver};
use triangular::io::{
    GifRecorder, OutputTargets, collect_batch_images, make_triptych, resolve_outputs, to_rgba,
};
use triangular::renderer::compute_background;
use triangular::ui::{draw_preview_panels, mq_image, wait_for_escape};

struct PreviewState {
    ref_tex: Texture2D,
    ga_tex: Option<Texture2D>,
    greedy_tex: Option<Texture2D>,
}

async fn run_single(
    args: &Args,
    input_path: &Path,
    targets: &OutputTargets,
    batch_prefix: &str,
) -> Result<bool, Box<dyn Error>> {
    let full = ImageReader::open(input_path)?.decode()?.to_rgb8();
    let (ow, oh) = full.dimensions();
    if ow == 0 || oh == 0 {
        return Ok(false);
    }

    let scale = args.scale.clamp(0.05, 1.0);
    let sw = ((ow as f32 * scale).round() as u32).max(16);
    let sh = ((oh as f32 * scale).round() as u32).max(16);
    let small: RgbImage = image::imageops::resize(&full, sw, sh, FilterType::Triangle);
    let tgt = small.as_raw().clone();
    let (w, h) = (sw as i32, sh as i32);

    let out_s = args.output_scale.max(0.1);
    let outw = ((ow as f32 * out_s).round() as u32).max(16);
    let outh = ((oh as f32 * out_s).round() as u32).max(16);
    let (kx, ky) = (outw as f32 / sw as f32, outh as f32 / sh as f32);
    let full_out_rgba = to_rgba(
        image::imageops::resize(&full, outw, outh, FilterType::Triangle).as_raw(),
        outw,
        outh,
    );

    let bg = compute_background(&tgt, args.background);
    let fitness = build_fitness(args.fitness);

    let run_ga = matches!(args.mode, Mode::Both | Mode::Ga);
    let run_greedy = matches!(args.mode, Mode::Both | Mode::Greedy);

    let mut ga_solver = if run_ga {
        Some(GaSolver::new(
            GaConfig::from(args),
            fitness.clone(),
            tgt.clone(),
            bg,
            w,
            h,
            args.seed,
        ))
    } else {
        None
    };

    let mut greedy_solver = if run_greedy {
        Some(GreedySolver::new(
            GreedyConfig::from(args),
            fitness.clone(),
            tgt.clone(),
            bg,
            w,
            h,
            outw as i32,
            outh as i32,
            kx,
            ky,
        ))
    } else {
        None
    };

    let mut ga_gif = if run_ga {
        Some(GifRecorder::create(&targets.ga_gif)?)
    } else {
        None
    };
    let mut greedy_gif = if run_greedy {
        Some(GifRecorder::create(&targets.greedy_gif)?)
    } else {
        None
    };
    let mut combined_gif = if run_ga && run_greedy {
        Some(GifRecorder::create(&targets.combined_gif)?)
    } else {
        None
    };

    let preview = if !args.headless {
        let ref_tex = Texture2D::from_image(&mq_image(&tgt, sw, sh));
        let ga_tex = ga_solver
            .as_ref()
            .map(|s| Texture2D::from_image(&mq_image(s.best_canvas(), sw, sh)));
        let greedy_tex = greedy_solver
            .as_ref()
            .map(|s| Texture2D::from_image(&mq_image(s.canvas(), sw, sh)));
        Some(PreviewState {
            ref_tex,
            ga_tex,
            greedy_tex,
        })
    } else {
        None
    };

    let frame_every = args.frame_every.max(1);
    let steps_per_frame = args.steps_per_frame.max(1);
    let mut step_idx: usize = 0;
    let mut stopped = false;

    loop {
        let ga_done = ga_solver
            .as_ref()
            .map(|s| s.generation() >= args.generations)
            .unwrap_or(true);
        let greedy_done = greedy_solver
            .as_ref()
            .map(|s| s.is_done())
            .unwrap_or(true);
        if ga_done && greedy_done {
            break;
        }

        for _ in 0..steps_per_frame {
            let ga_rem = ga_solver
                .as_ref()
                .map(|s| s.generation() < args.generations)
                .unwrap_or(false);
            let greedy_rem = greedy_solver
                .as_ref()
                .map(|s| !s.is_done())
                .unwrap_or(false);
            if !ga_rem && !greedy_rem {
                break;
            }

            if let Some(greedy) = greedy_solver.as_mut() {
                if !greedy.is_done() {
                    greedy.step_batch();
                }
            }
            if let Some(ga) = ga_solver.as_mut() {
                if ga.generation() < args.generations {
                    ga.step();
                }
            }

            if step_idx % frame_every == 0 {
                let ga_rgba = ga_solver.as_ref().map(|ga| {
                    to_rgba(
                        &ga.render_at(outw as i32, outh as i32, kx, ky),
                        outw,
                        outh,
                    )
                });
                let greedy_rgba = greedy_solver
                    .as_ref()
                    .map(|g| to_rgba(g.out_canvas(), outw, outh));

                if let (Some(rec), Some(img)) = (ga_gif.as_mut(), ga_rgba.as_ref()) {
                    rec.push(img.clone())?;
                }
                if let (Some(rec), Some(img)) = (greedy_gif.as_mut(), greedy_rgba.as_ref()) {
                    rec.push(img.clone())?;
                }
                if let (Some(rec), Some(g_img), Some(gr_img)) = (
                    combined_gif.as_mut(),
                    ga_rgba.as_ref(),
                    greedy_rgba.as_ref(),
                ) {
                    rec.push(make_triptych(&full_out_rgba, g_img, gr_img))?;
                }
            }

            if step_idx % 50 == 0 {
                let mut status = format!("{batch_prefix}step {:>5} [{}]", step_idx + 1, fitness.name());
                if let Some(ga) = ga_solver.as_ref() {
                    status.push_str(&format!(
                        "   ga {}/{}: {:.2} (stale {})",
                        ga.generation(),
                        args.generations,
                        ga.best_fitness(),
                        ga.stale_gens()
                    ));
                }
                if let Some(g) = greedy_solver.as_ref() {
                    status.push_str(&format!(
                        "   greedy {}/{}: {:.2}",
                        g.placed_count(),
                        args.n,
                        g.current_fitness()
                    ));
                }
                println!("{status}");
            }

            step_idx += 1;
        }

        if let Some(ui) = preview.as_ref() {
            let mut panels = vec![&ui.ref_tex];
            let mut label = format!("{batch_prefix}[{}]", fitness.name());

            if let (Some(ga), Some(tex)) = (ga_solver.as_ref(), ui.ga_tex.as_ref()) {
                tex.update(&mq_image(ga.best_canvas(), sw, sh));
                panels.push(tex);
                label.push_str(&format!(
                    "   ga {}/{}: {:.2}",
                    ga.generation(),
                    args.generations,
                    ga.best_fitness()
                ));
            }
            if let (Some(g), Some(tex)) = (greedy_solver.as_ref(), ui.greedy_tex.as_ref()) {
                tex.update(&mq_image(g.canvas(), sw, sh));
                panels.push(tex);
                label.push_str(&format!(
                    "   greedy {}/{}: {:.2}",
                    g.placed_count(),
                    args.n,
                    g.current_fitness()
                ));
            }

            draw_preview_panels(&panels, &label);
            next_frame().await;

            if is_key_pressed(KeyCode::Escape) {
                stopped = true;
                break;
            }
        }
    }

    let ga_final = ga_solver.as_ref().map(|ga| {
        to_rgba(
            &ga.render_at(outw as i32, outh as i32, kx, ky),
            outw,
            outh,
        )
    });
    let greedy_final = greedy_solver
        .as_ref()
        .map(|g| to_rgba(g.out_canvas(), outw, outh));

    if let Some(img) = ga_final.as_ref() {
        img.save(&targets.final_png)?;
        if let Some(rec) = ga_gif.as_mut() {
            rec.push(img.clone())?;
        }
        println!("saved {} and {}", targets.final_png.display(), targets.ga_gif.display());
    }
    if let Some(img) = greedy_final.as_ref() {
        img.save(&targets.greedy_final_png)?;
        if let Some(rec) = greedy_gif.as_mut() {
            rec.push(img.clone())?;
        }
        println!(
            "saved {} and {}",
            targets.greedy_final_png.display(),
            targets.greedy_gif.display()
        );
    }
    if let (Some(rec), Some(g_img), Some(gr_img)) = (
        combined_gif.as_mut(),
        ga_final.as_ref(),
        greedy_final.as_ref(),
    ) {
        rec.push(make_triptych(&full_out_rgba, g_img, gr_img))?;
        println!("saved {}", targets.combined_gif.display());
    }

    Ok(stopped)
}

async fn run() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    if args.n == 0 || (matches!(args.mode, Mode::Both | Mode::Ga) && args.generations == 0) {
        return Ok(());
    }

    if args.file.is_dir() {
        let images = collect_batch_images(&args.file)?;
        let total = images.len();
        for (idx, img_path) in images.iter().enumerate() {
            let targets = resolve_outputs(&args, Some(&args.file), img_path)?;
            let name = img_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("image");
            let prefix = format!("[{}/{} {}] ", idx + 1, total, name);
            let stopped = run_single(&args, img_path, &targets, &prefix).await?;
            if stopped {
                break;
            }
        }
        return Ok(());
    }

    let targets = resolve_outputs(&args, None, &args.file)?;
    let stopped = run_single(&args, &args.file, &targets, "").await?;

    if !stopped && !args.headless {
        let full = ImageReader::open(&args.file)?.decode()?.to_rgb8();
        let (ow, oh) = full.dimensions();
        if ow > 0 && oh > 0 {
            let scale = args.scale.clamp(0.05, 1.0);
            let sw = ((ow as f32 * scale).round() as u32).max(16);
            let sh = ((oh as f32 * scale).round() as u32).max(16);
            let small: RgbImage = image::imageops::resize(&full, sw, sh, FilterType::Triangle);
            let ref_tex = Texture2D::from_image(&mq_image(small.as_raw(), sw, sh));

            let mut final_textures = Vec::new();
            if matches!(args.mode, Mode::Both | Mode::Ga) && targets.final_png.exists() {
                let rgb = ImageReader::open(&targets.final_png)?.decode()?.to_rgb8();
                let resized = image::imageops::resize(&rgb, sw, sh, FilterType::Triangle);
                final_textures.push(Texture2D::from_image(&mq_image(resized.as_raw(), sw, sh)));
            }
            if matches!(args.mode, Mode::Both | Mode::Greedy) && targets.greedy_final_png.exists() {
                let rgb = ImageReader::open(&targets.greedy_final_png)?
                    .decode()?
                    .to_rgb8();
                let resized = image::imageops::resize(&rgb, sw, sh, FilterType::Triangle);
                final_textures.push(Texture2D::from_image(&mq_image(resized.as_raw(), sw, sh)));
            }

            let mut panels = vec![&ref_tex];
            panels.extend(final_textures.iter());
            wait_for_escape(&panels, "done   [esc to close]").await;
        }
    }

    Ok(())
}

#[macroquad::main("triangular")]
async fn main() {
    if let Err(e) = run().await {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
    std::process::exit(0);
}

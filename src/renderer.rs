use crate::cli::BackgroundMode;
use crate::geometry::{Shape, for_each_span};

pub fn compute_background(target: &[u8], mode: BackgroundMode) -> [u8; 3] {
    match mode {
        BackgroundMode::Black => [0, 0, 0],
        BackgroundMode::White => [255, 255, 255],
        BackgroundMode::Mean => {
            let npx = (target.len() / 3).max(1) as u64;
            let mut sum = [0u64; 3];
            for px in target.chunks_exact(3) {
                sum[0] += px[0] as u64;
                sum[1] += px[1] as u64;
                sum[2] += px[2] as u64;
            }
            [
                (sum[0] / npx) as u8,
                (sum[1] / npx) as u8,
                (sum[2] / npx) as u8,
            ]
        }
        BackgroundMode::Median => {
            let npx = target.len() / 3;
            if npx == 0 {
                return [0, 0, 0];
            }
            let mut ch = [
                Vec::with_capacity(npx),
                Vec::with_capacity(npx),
                Vec::with_capacity(npx),
            ];
            for px in target.chunks_exact(3) {
                ch[0].push(px[0]);
                ch[1].push(px[1]);
                ch[2].push(px[2]);
            }
            let mid = npx / 2;
            ch[0].select_nth_unstable(mid);
            ch[1].select_nth_unstable(mid);
            ch[2].select_nth_unstable(mid);
            [ch[0][mid], ch[1][mid], ch[2][mid]]
        }
    }
}

pub fn blank_canvas(bg: [u8; 3], w: i32, h: i32) -> Vec<u8> {
    let npx = (w * h).max(0) as usize;
    let mut canvas = Vec::with_capacity(npx * 3);
    for _ in 0..npx {
        canvas.extend_from_slice(&bg);
    }
    canvas
}

pub fn draw_shape(s: &Shape, canvas: &mut [u8], w: i32, h: i32, kx: f32, ky: f32) {
    let a = s.a;
    if a <= 0 {
        return;
    }
    let ia = 256 - a;
    let p = s.scaled(kx, ky);
    for_each_span(&p, w, h, |y, xs, xe| {
        for x in xs..=xe {
            let o = ((y * w + x) * 3) as usize;
            for k in 0..3 {
                canvas[o + k] = ((canvas[o + k] as i32 * ia + s.c[k] as i32 * a) >> 8) as u8;
            }
        }
    });
}

pub fn render_shapes(shapes: &[Shape], bg: [u8; 3], w: i32, h: i32, kx: f32, ky: f32) -> Vec<u8> {
    let mut canvas = blank_canvas(bg, w, h);
    for s in shapes {
        draw_shape(s, &mut canvas, w, h, kx, ky);
    }
    canvas
}

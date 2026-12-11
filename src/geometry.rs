#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub p: [(f32, f32); 3],
    pub a: i32,
    pub c: [u8; 3],
}

impl Shape {
    pub fn centroid(&self) -> (f32, f32) {
        (
            (self.p[0].0 + self.p[1].0 + self.p[2].0) / 3.0,
            (self.p[0].1 + self.p[1].1 + self.p[2].1) / 3.0,
        )
    }

    pub fn scaled(&self, kx: f32, ky: f32) -> [(f32, f32); 3] {
        [
            (self.p[0].0 * kx, self.p[0].1 * ky),
            (self.p[1].0 * kx, self.p[1].1 * ky),
            (self.p[2].0 * kx, self.p[2].1 * ky),
        ]
    }
}

/// Rasterizes scanline spans `(y, x_start, x_end)` covered by triangle `p` within `[0, w) x [0, h)`.
pub fn for_each_span(p: &[(f32, f32); 3], w: i32, h: i32, mut f: impl FnMut(i32, i32, i32)) {
    let ymin = p.iter().map(|v| v.1).fold(f32::MAX, f32::min);
    let ymax = p.iter().map(|v| v.1).fold(f32::MIN, f32::max);
    let ys = ((ymin - 0.5).ceil() as i32).max(0);
    let ye = ((ymax - 0.5).floor() as i32).min(h - 1);

    for y in ys..=ye {
        let yc = y as f32 + 0.5;
        let mut xmin = f32::MAX;
        let mut xmax = f32::MIN;
        for i in 0..3 {
            let (xa, ya) = p[i];
            let (xb, yb) = p[(i + 1) % 3];
            if (ya <= yc && yc < yb) || (yb <= yc && yc < ya) {
                let t = (yc - ya) / (yb - ya);
                let x = xa + t * (xb - xa);
                xmin = xmin.min(x);
                xmax = xmax.max(x);
            }
        }
        if xmin > xmax {
            continue;
        }
        let xs = ((xmin - 0.5).ceil() as i32).max(0);
        let xe = ((xmax - 0.5).floor() as i32).min(w - 1);
        if xs <= xe {
            f(y, xs, xe);
        }
    }
}

pub fn clamp_u8_delta(val: u8, delta: i16) -> u8 {
    (val as i16 + delta).clamp(0, 255) as u8
}

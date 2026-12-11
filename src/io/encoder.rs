use image::codecs::gif::{GifEncoder, Repeat};
use image::{Delay, Frame, RgbaImage};
use std::error::Error;
use std::fs::File;
use std::path::Path;

pub const GIF_FRAME_MS: u32 = 100;

pub fn to_rgba(buf: &[u8], w: u32, h: u32) -> RgbaImage {
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for px in buf.chunks_exact(3) {
        out.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    RgbaImage::from_raw(w, h, out).unwrap()
}

pub fn make_triptych(orig: &RgbaImage, ga: &RgbaImage, greedy: &RgbaImage) -> RgbaImage {
    let (w, h) = orig.dimensions();
    let pad = 8u32;
    let total_w = w * 3 + pad * 2;
    let mut out = RgbaImage::from_pixel(total_w, h, image::Rgba([0, 0, 0, 255]));
    image::imageops::overlay(&mut out, orig, 0, 0);
    image::imageops::overlay(&mut out, ga, (w + pad) as i64, 0);
    image::imageops::overlay(&mut out, greedy, ((w + pad) * 2) as i64, 0);
    out
}

pub struct GifRecorder {
    encoder: GifEncoder<File>,
}

impl GifRecorder {
    pub fn create(path: &Path) -> Result<Self, Box<dyn Error>> {
        let mut encoder = GifEncoder::new(File::create(path)?);
        encoder.set_repeat(Repeat::Infinite)?;
        Ok(Self { encoder })
    }

    pub fn push(&mut self, frame: RgbaImage) -> Result<(), Box<dyn Error>> {
        self.encoder.encode_frame(Frame::from_parts(
            frame,
            0,
            0,
            Delay::from_numer_denom_ms(GIF_FRAME_MS, 1),
        ))?;
        Ok(())
    }
}

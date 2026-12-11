use crate::io::to_rgba;
use macroquad::prelude::{
    BLACK, DrawTextureParams, KeyCode, Texture2D, WHITE, clear_background, draw_text,
    draw_texture_ex, is_key_pressed, next_frame, screen_height, screen_width, vec2,
};

pub fn mq_image(buf: &[u8], w: u32, h: u32) -> macroquad::texture::Image {
    macroquad::texture::Image {
        width: w as u16,
        height: h as u16,
        bytes: to_rgba(buf, w, h).into_raw(),
    }
}

pub fn draw_fitted(tex: &Texture2D, bx: f32, by: f32, bw: f32, bh: f32) {
    if bw <= 0.0 || bh <= 0.0 {
        return;
    }
    let scale = (bw / tex.width()).min(bh / tex.height());
    let w = tex.width() * scale;
    let h = tex.height() * scale;
    draw_texture_ex(
        tex,
        bx + (bw - w) * 0.5,
        by + (bh - h) * 0.5,
        WHITE,
        DrawTextureParams {
            dest_size: Some(vec2(w, h)),
            ..Default::default()
        },
    );
}

pub fn draw_preview_panels(panels: &[&Texture2D], label: &str) {
    clear_background(BLACK);
    let sw = screen_width();
    let sh = screen_height();
    let hud = 32.0;
    let pad = 8.0;
    let count = panels.len().max(1) as f32;
    let cell_w = (sw - pad * (count + 1.0)) / count;
    let view_h = sh - hud - pad * 2.0;
    let view_y = hud + pad;

    for (idx, tex) in panels.iter().enumerate() {
        let x = pad + idx as f32 * (cell_w + pad);
        draw_fitted(tex, x, view_y, cell_w, view_h);
    }
    draw_text(label, 10.0, 22.0, 22.0, WHITE);
}

pub async fn wait_for_escape(panels: &[&Texture2D], label: &str) {
    loop {
        draw_preview_panels(panels, label);
        if is_key_pressed(KeyCode::Escape) {
            break;
        }
        next_frame().await;
    }
}

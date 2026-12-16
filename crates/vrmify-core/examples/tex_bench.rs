//! 贴图处理微基准（开发用）：对若干真实贴图分别计时解码、alpha 统计、alpha 网格、
//! 以及 PNG 编码。用法：cargo run --release -p vrmify-core --example tex_bench -- <图片...>

use std::hint::black_box;
use std::time::Instant;

use vrmify_formats::vrmio;

fn ms(f: impl FnOnce()) -> f64 {
    let t = Instant::now();
    f();
    t.elapsed().as_secs_f64() * 1000.0
}

fn main() {
    for p in std::env::args().skip(1) {
        let data = std::fs::read(&p).unwrap();
        let name = std::path::Path::new(&p)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let is_png = data.len() >= 8 && data[..8] == *b"\x89PNG\r\n\x1a\n";
        let mut line = format!("{name}\t{} KB\t", data.len() / 1024);
        if is_png {
            let n = 3;
            let mut ts = Vec::new();
            for _ in 0..n {
                ts.push(ms(|| {
                    black_box(vrmio::png_alpha_stats(black_box(&data)));
                }));
            }
            line.push_str(&format!(
                "alpha_stats={:.1}ms ",
                ts.iter().sum::<f64>() / n as f64
            ));
            let mut ts = Vec::new();
            for _ in 0..n {
                ts.push(ms(|| {
                    black_box(vrmify_core::materials::alpha_grid(black_box(&data)));
                }));
            }
            line.push_str(&format!(
                "alpha_grid={:.1}ms ",
                ts.iter().sum::<f64>() / n as f64
            ));
        }
        // decode_image：非 PNG（TGA/BMP/DDS）转 PNG 的路径（PNG 是原样返回）
        let t = ms(|| {
            black_box(vrmio::decode_image(black_box(&data)));
        });
        line.push_str(&format!("decode_image={t:.1}ms "));
        // decode_rgba：完整解码成 RGBA 行
        let mut rows: Option<(u32, u32, Vec<Vec<[u8; 4]>>)> = None;
        let t = ms(|| {
            rows = vrmio::decode_rgba(black_box(&data), usize::MAX);
        });
        line.push_str(&format!("decode_rgba={t:.1}ms "));
        if let Some((w, h, rows)) = rows {
            let mut flat =
                Vec::with_capacity(rows.len() * rows.first().map(|r| r.len()).unwrap_or(0) * 4);
            for row in &rows {
                for px in row {
                    flat.extend_from_slice(px);
                }
            }
            // PNG 编码（通用 RGBA 路径；用作量级参考）
            if let Ok((enc_ms, enc_len)) =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let t = Instant::now();
                    let png = vrmio::png_from_rgba(w, h, &flat);
                    black_box(&png);
                    (t.elapsed().as_secs_f64() * 1000.0, png.len() / 1024)
                }))
            {
                line.push_str(&format!("encode_png={enc_ms:.1}ms ({enc_len} KB)"));
            } else {
                line.push_str("encode_png=skip");
            }
        }
        println!("{line}");
    }
}

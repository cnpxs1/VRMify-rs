#![forbid(unsafe_code)]

use clap::Parser;
use vrmify_core::logging::Logger;
use vrmify_core::pmx2vrm::{convert, ConvertOptions, ScaleMode};

#[derive(Parser)]
#[command(name = "vrmify", version, about = "VRMify Rust 核心命令行")]
enum Cli {
    /// 打印 PMX 摘要（对照调试用）。
    Inspect { pmx: std::path::PathBuf },
    /// 把解析后的 PMX 模型导出为 JSON（供 Python oracle 对照脚本使用）。
    Dump {
        pmx: std::path::PathBuf,
        #[arg(short, long)]
        out: Option<std::path::PathBuf>,
    },
    /// 读入 PMX 再原样写出（检查写出器的对照调试用）。
    Rewrite {
        pmx: std::path::PathBuf,
        #[arg(short, long)]
        out: std::path::PathBuf,
    },
    /// PMX → VRM 转换（默认 VRM 1.0）。
    Convert {
        pmx: std::path::PathBuf,
        #[arg(short, long)]
        out: std::path::PathBuf,
        /// 目标规格：1.0 或 0x
        #[arg(long, default_value = "1.0")]
        spec: String,
        /// 保留原始姿势，不做 A-pose → T-pose
        #[arg(long)]
        keep_pose: bool,
        #[arg(long)]
        no_spring: bool,
        #[arg(long)]
        no_spring_skirt: bool,
        #[arg(long, default_value_t = 1.0)]
        spring_stiffness: f64,
        #[arg(long)]
        spring_gravity: Option<f64>,
        #[arg(long)]
        spring_gravity_skirt: Option<f64>,
        #[arg(long)]
        no_spring_center: bool,
        #[arg(long)]
        no_auto_spring: bool,
        #[arg(long)]
        no_gaze: bool,
        #[arg(long)]
        no_combo_expr: bool,
        #[arg(long)]
        no_extra_expr: bool,
        #[arg(long)]
        keep_control_bones: bool,
        #[arg(long)]
        outline: bool,
        #[arg(long)]
        force_double_sided: bool,
        #[arg(long)]
        dense_morphs: bool,
        #[arg(long)]
        max_morphs: Option<usize>,
        /// 0 表示不导出表情（与 Python 的 --max-morphs 0 同义；--no-morphs 的别名）
        #[arg(long)]
        no_morphs: bool,
        #[arg(long)]
        flip_winding: bool,
        #[arg(long)]
        no_flip_winding: bool,
        #[arg(long, default_value_t = 0)]
        tex_max: u32,
        #[arg(long)]
        tex_jpeg: bool,
        #[arg(long)]
        title: Option<String>,
        #[arg(long)]
        author: Option<String>,
        /// 规则 JSON 文件或目录
        #[arg(long)]
        rules: Option<String>,
        /// 输出目录里不打印转换日志
        #[arg(long)]
        quiet: bool,
    },
    /// 打印 Tune 面板需要的模型信息（JSON）。
    Describe {
        vrm: std::path::PathBuf,
        #[arg(short, long)]
        out: Option<std::path::PathBuf>,
    },
    /// 把 Tune 调整（JSON 文件）套到 VRM 上。
    Apply {
        vrm: std::path::PathBuf,
        edits: std::path::PathBuf,
        #[arg(short, long)]
        out: Option<std::path::PathBuf>,
        /// 允许 edits 文件为空（等价于 {}）
        #[arg(long)]
        allow_empty: bool,
    },
    /// 生成原始 PMX 忠实预览 GLB（直通几何/骨骼/材质/顶点表情）。
    PmxPreview {
        pmx: std::path::PathBuf,
        #[arg(short, long)]
        out: std::path::PathBuf,
        /// 使用密集 morph target（默认稀疏）
        #[arg(long)]
        dense_morphs: bool,
        #[arg(long, default_value_t = 0.08)]
        scale: f64,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli {
        Cli::Inspect { pmx } => match vrmify_formats::pmxio::read_pmx(&pmx) {
            Ok(m) => {
                println!(
                    "name={:?} version={} vertices={} faces={} bones={} materials={} morphs={} rigid_bodies={} joints={}",
                    m.name,
                    m.version,
                    m.vertices.len(),
                    m.faces.len() / 3,
                    m.bones.len(),
                    m.materials.len(),
                    m.morphs.len(),
                    m.rigid_bodies.len(),
                    m.joints.len()
                );
            }
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        },
        Cli::Dump { pmx, out } => match vrmify_formats::pmxio::read_pmx(&pmx) {
            Ok(m) => {
                let bytes = serde_json::to_vec(&m).expect("serialize model");
                if let Some(out) = out {
                    if let Err(e) = std::fs::write(&out, bytes) {
                        eprintln!("error: {e}");
                        std::process::exit(1);
                    }
                } else {
                    use std::io::Write;
                    std::io::stdout().write_all(&bytes).expect("write stdout");
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        },
        Cli::Rewrite { pmx, out } => match vrmify_formats::pmxio::read_pmx(&pmx) {
            Ok(m) => match vrmify_formats::pmxio::write_pmx(&m, &out) {
                Ok(n) => println!("wrote {n} bytes -> {}", out.display()),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            },
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        },
        Cli::Convert {
            pmx,
            out,
            spec,
            keep_pose,
            no_spring,
            no_spring_skirt,
            spring_stiffness,
            spring_gravity,
            spring_gravity_skirt,
            no_spring_center,
            no_auto_spring,
            no_gaze,
            no_combo_expr,
            no_extra_expr,
            keep_control_bones,
            outline,
            force_double_sided,
            dense_morphs,
            max_morphs,
            no_morphs,
            flip_winding,
            no_flip_winding,
            tex_max,
            tex_jpeg,
            title,
            author,
            rules,
            quiet,
        } => {
            let mut opts = ConvertOptions::default();
            opts.spec = if spec.starts_with('1') {
                "1.0".to_string()
            } else {
                "0.x".to_string()
            };
            opts.tpose = !keep_pose;
            opts.spring = !no_spring;
            opts.spring_skirt = !no_spring_skirt;
            opts.spring_stiffness = spring_stiffness;
            opts.spring_gravity = spring_gravity;
            opts.spring_gravity_skirt = spring_gravity_skirt;
            opts.spring_center = !no_spring_center;
            opts.auto_spring = !no_auto_spring;
            opts.gaze = !no_gaze;
            opts.combo_expr = !no_combo_expr;
            opts.extra_expr = !no_extra_expr;
            opts.collapse_bones = !keep_control_bones;
            opts.outline = outline;
            opts.force_double_sided = force_double_sided;
            opts.sparse_morphs = !dense_morphs;
            opts.max_morphs = if no_morphs { Some(0) } else { max_morphs };
            if flip_winding {
                opts.reverse_winding = Some(true);
            } else if no_flip_winding {
                opts.reverse_winding = Some(false);
            }
            opts.tex_max = tex_max;
            opts.tex_jpeg = tex_jpeg;
            opts.scale_mode = ScaleMode::Auto;
            if title.is_some() || author.is_some() {
                let mut meta = serde_json::Map::new();
                if let Some(t) = title {
                    meta.insert("title".into(), serde_json::Value::String(t));
                }
                if let Some(a) = author {
                    meta.insert("author".into(), serde_json::Value::String(a));
                }
                opts.meta = serde_json::Value::Object(meta);
            }
            if let Some(r) = rules {
                opts.rules = Some(serde_json::Value::String(r));
            }
            let mut sink = |msg: &str, tag: Option<&str>| {
                if !quiet {
                    let prefix = match tag {
                        Some(t) => format!("[{t}] "),
                        None => String::new(),
                    };
                    println!("{prefix}{msg}");
                }
            };
            let mut log = Logger::new(&mut sink);
            match convert(&pmx, &out, &opts, &mut log) {
                Ok(stats) => {
                    println!(
                        "完成：{}（{:.2} MB）· 节点 {} · 原始 {} · 网格 {} · morph target {} · 顶点 {}",
                        out.display(),
                        stats.bytes as f64 / 1048576.0,
                        stats.nodes,
                        stats.primitives,
                        stats.meshes,
                        stats.morphs,
                        stats.vertices
                    );
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
        Cli::Describe { vrm, out } => match vrmify_core::vrm_edit::describe(&vrm) {
            Ok(info) => {
                let s = serde_json::to_string_pretty(&info).expect("序列化 describe");
                match out {
                    Some(p) => {
                        if let Err(e) = std::fs::write(&p, s) {
                            eprintln!("error: {e}");
                            std::process::exit(1);
                        }
                    }
                    None => println!("{s}"),
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        },
        Cli::Apply {
            vrm,
            edits,
            out,
            allow_empty,
        } => {
            let raw = match std::fs::read_to_string(&edits) {
                Ok(s) if !s.trim().is_empty() => s,
                Ok(_) if allow_empty => "{}".to_string(),
                Ok(_) => {
                    eprintln!("error: edits 文件为空（需要 --allow-empty 才按 {{}} 处理）");
                    std::process::exit(1);
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            };
            let value: serde_json::Value = match serde_json::from_str(&raw) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("error: edits JSON 解析失败：{e}");
                    std::process::exit(1);
                }
            };
            match vrmify_core::vrm_edit::apply(&vrm, &value, out.as_deref()) {
                Ok(n) => println!("已应用 {n} 项调整"),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
        Cli::PmxPreview {
            pmx,
            out,
            dense_morphs,
            scale,
        } => {
            let mut sink = |msg: &str, tag: Option<&str>| {
                let prefix = match tag {
                    Some(t) => format!("[{t}] "),
                    None => String::new(),
                };
                println!("{prefix}{msg}");
            };
            let mut log = Logger::new(&mut sink);
            let opts = vrmify_core::pmx_preview::PreviewOptions {
                sparse_morphs: !dense_morphs,
                scale,
                threads: vrmify_core::parallel::threads(),
                ..Default::default()
            };
            match vrmify_core::pmx_preview::build_glb(Some(&pmx), &out, None, None, &mut log, &opts)
            {
                Ok(st) => {
                    println!(
                        "完成：{}（{:.2} MB）· 节点 {} · 原始 {} · 网格 {} · 骨骼 {}（IK {}）· 表情 {}",
                        out.display(),
                        st.bytes as f64 / 1048576.0,
                        st.nodes,
                        st.primitives,
                        st.meshes,
                        st.bones,
                        st.ik_bones,
                        st.morphs
                    );
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
    }
}

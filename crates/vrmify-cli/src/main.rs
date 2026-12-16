use clap::Parser;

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
    }
}

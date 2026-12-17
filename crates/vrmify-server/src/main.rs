//! `vrmify-serve`：VRMify Rust 后端的命令行入口。
//!
//! 用法：`vrmify-serve [--port 8765] [--rules-ui] [--root <仓库根目录>] [--data-dir <数据目录>]`。
//! 只监听 127.0.0.1，启动后打开打印出来的地址（或直接用浏览器访问）即可使用现有界面。

#![forbid(unsafe_code)]

use std::path::PathBuf;

use vrmify_server::{serve, ServeOptions};

fn usage() -> &'static str {
    "VRMify 本机 HTTP 服务（Rust 版）\n\n用法：vrmify-serve [选项]\n\n选项：\n  -p, --port <端口>       监听端口，默认 8765（0 表示由系统分配）\n      --rules-ui          在界面上显示规则管理入口\n      --root <目录>       仓库根目录（下面有 ui/web、ui/viewer），默认自动查找\n      --data-dir <目录>   设置 / 调整 / 规则所在目录，默认按 VRMIFY_DATA 或程序目录\n  -h, --help              显示本帮助\n"
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut opts = ServeOptions::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--port" | "-p" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("缺少 --port 的值");
                    std::process::exit(2);
                };
                match v.parse::<u16>() {
                    Ok(p) => opts.port = p,
                    Err(_) => {
                        eprintln!("端口不是合法数字：{v}");
                        std::process::exit(2);
                    }
                }
            }
            "--rules-ui" => opts.rules_ui = true,
            "--root" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("缺少 --root 的值");
                    std::process::exit(2);
                };
                opts.root = Some(PathBuf::from(v));
            }
            "--data-dir" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("缺少 --data-dir 的值");
                    std::process::exit(2);
                };
                opts.data_dir = Some(PathBuf::from(v));
            }
            "--help" | "-h" => {
                println!("{}", usage());
                return;
            }
            other => {
                eprintln!("未知参数：{other}\n\n{}", usage());
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("创建异步运行时失败：{e}");
            std::process::exit(1);
        }
    };
    rt.block_on(async move {
        match serve(opts).await {
            Ok(srv) => {
                println!("VRMify 后端已启动：{}", srv.url);
                println!("静态资源：{}", srv.root_dir.join("ui").display());
                println!("数据目录：{}", srv.data_dir.display());
                println!("按 Ctrl+C 退出。");
                let _ = tokio::signal::ctrl_c().await;
                srv.backend.close();
            }
            Err(e) => {
                eprintln!("启动失败：{e}");
                std::process::exit(1);
            }
        }
    });
}

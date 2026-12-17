//! HTTP 路由的集成测试：起 axum Router（不起真实端口），用 oneshot 发请求。
//!
//! 数据目录和上传目录都放在系统临时目录里的唯一文件夹，不碰真实设置。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use axum::Router;
use serde_json::{json, Value};
use tower::ServiceExt;
use vrmify_server::{router, Backend, BackendConfig, DEFAULT_MAX_UPLOAD_BYTES};

static SEQ: AtomicU64 = AtomicU64::new(0);

/// 测试用的临时目录，Drop 时删掉。
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "vrmify_srv_http_{tag}_{}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            n
        ));
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn make_backend(tmp: &TempDir) -> (Arc<Backend>, Router) {
    make_backend_with(tmp, false, DEFAULT_MAX_UPLOAD_BYTES)
}

fn make_backend_with(tmp: &TempDir, native: bool, max_upload_bytes: u64) -> (Arc<Backend>, Router) {
    let root = vrmify_server::find_root();
    let b = Backend::new(BackendConfig {
        root_dir: root,
        data_dir: tmp.0.join("data"),
        rules_ui: false,
        native,
        uploads_dir: Some(tmp.0.join("uploads")),
        max_upload_bytes,
    });
    let app = router(b.clone());
    (b, app)
}

fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(files_under(&path));
        } else {
            out.push(path);
        }
    }
    out
}

async fn send(
    app: &Router,
    method: Method,
    uri: &str,
    body: Option<Value>,
) -> (u16, String, Vec<u8>) {
    let mut req = Request::builder().method(method).uri(uri);
    let body = match body {
        Some(v) => {
            req = req.header(header::CONTENT_TYPE, "application/json");
            Body::from(v.to_string())
        }
        None => Body::empty(),
    };
    let resp = app.clone().oneshot(req.body(body).unwrap()).await.unwrap();
    let status = resp.status().as_u16();
    let ct = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap()
        .to_vec();
    (status, ct, bytes)
}

async fn get_json(app: &Router, uri: &str) -> Value {
    let (status, _, bytes) = send(app, Method::GET, uri, None).await;
    assert_eq!(status, 200, "GET {uri}");
    serde_json::from_slice(&bytes).unwrap()
}

async fn post_json(app: &Router, uri: &str, body: Value) -> Value {
    let (status, _, bytes) = send(app, Method::POST, uri, Some(body)).await;
    assert_eq!(status, 200, "POST {uri}");
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn static_files_and_state_work() {
    let tmp = TempDir::new("static");
    let (_b, app) = make_backend(&tmp);

    // `/` → ui/web/index.html
    let (status, ct, body) = send(&app, Method::GET, "/", None).await;
    assert_eq!(status, 200);
    assert!(ct.starts_with("text/html"), "ct={ct}");
    let text = String::from_utf8_lossy(&body);
    assert!(text.contains("app.js"), "index.html 应该引用 app.js");
    assert!(text.contains("module"), "index.html 应该以 module 加载前端");

    // 前端 js 必须用 JavaScript 的 MIME
    for path in [
        "/app.js",
        "/core.js",
        "/viewer/viewer-core.js",
        "/viewer/vendor/three/three.module.js",
        "/viewer/vendor/three/three.core.js",
        "/viewer/vendor/three/addons/controls/OrbitControls.js",
    ] {
        let (status, ct, _) = send(&app, Method::GET, path, None).await;
        assert_eq!(status, 200, "GET {path}");
        assert!(
            ct.starts_with("text/javascript"),
            "{path} 的 Content-Type = {ct}"
        );
    }
    let (status, ct, _) = send(&app, Method::GET, "/app.css", None).await;
    assert_eq!(status, 200);
    assert!(ct.starts_with("text/css"), "ct={ct}");

    // 不存在的静态文件 404
    let (status, _, _) = send(&app, Method::GET, "/no-such-file.js", None).await;
    assert_eq!(status, 404);

    let st = get_json(&app, "/api/state").await;
    for key in [
        "files",
        "opts",
        "lang",
        "busy",
        "ui",
        "seq",
        "logs",
        "log_file",
        "native",
        "version",
        "features",
        "rules",
        "app_out",
        "mode_note",
    ] {
        assert!(st.get(key).is_some(), "state 缺字段 {key}");
    }
    assert!(st["files"].as_array().unwrap().is_empty());
    assert!(st["opts"]["vrm"]["spec"].is_string());
    assert_eq!(st["native"], false);
    assert!(st["features"]["auto_jobs"].is_number());
    assert_eq!(st["rules"]["show"], false);

    let ping = get_json(&app, "/api/ping").await;
    assert_eq!(ping, json!({}));
}

#[tokio::test]
async fn add_options_client_log_events_and_remove() {
    let tmp = TempDir::new("flow");
    let (b, app) = make_backend(&tmp);
    let model = tmp.0.join("测试 模型.pmx");
    std::fs::write(&model, b"not a real pmx").unwrap();
    let path = model.to_string_lossy().into_owned();

    let r = post_json(&app, "/api/add", json!({"paths": [path]})).await;
    let added = r["added"].as_array().unwrap();
    assert_eq!(added.len(), 1);
    let fid = added[0].as_str().unwrap().to_string();
    // 同一个路径再加不会重复
    let r = post_json(&app, "/api/add", json!({"paths": [path]})).await;
    assert!(r["added"].as_array().unwrap().is_empty());

    let st = get_json(&app, "/api/state").await;
    let f = &st["files"][0];
    assert_eq!(f["id"], json!(fid));
    assert_eq!(f["kind"], "pmx");
    assert_eq!(f["status"], "pending");
    assert_eq!(f["container"], false);
    assert_eq!(f["tuned"], false);
    assert_eq!(f["outputs"], json!([]));
    assert_eq!(f["path"], json!(path));
    assert_eq!(f["name"], "测试 模型.pmx");

    // 选项：部分对象会被 defaults 补齐
    let r = post_json(
        &app,
        "/api/options",
        json!({"opts": {"vrm": {"spec": "0.x"}}, "lang": "en"}),
    )
    .await;
    assert_eq!(r["lang"], "en");
    assert_eq!(r["opts"]["vrm"]["spec"], "0.x");
    assert_eq!(r["opts"]["vrm"]["spring"], true, "缺的键要补默认值");
    assert_eq!(r["opts"]["target"], "vrm");
    let st = get_json(&app, "/api/state").await;
    assert_eq!(st["lang"], "en");
    assert_eq!(st["opts"]["vrm"]["spec"], "0.x");

    // 界面栏宽会被限制在合法范围内
    let r = post_json(
        &app,
        "/api/options",
        json!({"ui": {"left": 9999, "side": 1, "rules_ui": true}}),
    )
    .await;
    assert_eq!(r["opts"]["vrm"]["spec"], "0.x");
    let st = get_json(&app, "/api/state").await;
    assert_eq!(st["ui"]["left"], 900);
    assert_eq!(st["ui"]["side"], 220);
    assert_eq!(st["ui"]["rules_ui"], true);
    assert_eq!(st["rules"]["show"], true);

    // 前端上报的异常日志进入事件队列（带 seq），也能在 state 的 logs 里回放
    let r = post_json(
        &app,
        "/api/logs/client",
        json!({"msg": "前端异常", "tag": "warn"}),
    )
    .await;
    assert_eq!(r["ok"], true);
    let events = get_json(&app, "/api/events?after=0").await;
    let evs = events["events"].as_array().unwrap();
    assert!(!evs.is_empty());
    let last = evs.last().unwrap();
    assert_eq!(last["type"], "log");
    assert_eq!(last["msg"], "前端异常");
    assert_eq!(last["tag"], "warn");
    assert!(last["seq"].as_u64().unwrap() >= 1);
    // seq 单调递增
    let seqs: Vec<u64> = evs.iter().map(|e| e["seq"].as_u64().unwrap()).collect();
    assert!(seqs.windows(2).all(|w| w[0] < w[1]));
    let st = get_json(&app, "/api/state").await;
    assert!(st["logs"]
        .as_array()
        .unwrap()
        .iter()
        .any(|l| l["msg"] == "前端异常"));
    // after=N 的过滤语义：取最后一条的 seq 之后没有事件，从 0 开始能看到全部
    let last_seq = st["seq"].as_u64().unwrap();
    assert!(b.events_after(last_seq).is_empty());
    assert!(!b.events_after(0).is_empty());

    // 清日志缓冲不影响列表
    let r = post_json(&app, "/api/logs/clear", json!({})).await;
    assert_eq!(r["ok"], true);
    let st = get_json(&app, "/api/state").await;
    assert!(st["logs"].as_array().unwrap().is_empty());
    assert_eq!(st["files"].as_array().unwrap().len(), 1);

    // 删除
    let _ = post_json(&app, "/api/remove", json!({"ids": [fid]})).await;
    let st = get_json(&app, "/api/state").await;
    assert!(st["files"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn upload_then_upload_done_adds_files() {
    let tmp = TempDir::new("upload");
    let (_b, app) = make_backend(&tmp);
    let (status, _, bytes) = send(
        &app,
        Method::POST,
        "/api/upload?key=groupkey1&path=folder%2Fmodel.pmx",
        None,
    )
    .await;
    // 没有请求体时 path 缺相对内容会被忽略；下面直接发带内容的原始请求
    assert_eq!(status, 200);
    let _ = bytes;

    // 带二进制内容的原始上传请求
    let req = Request::builder()
        .method(Method::POST)
        .uri("/api/upload?key=groupkey1&path=folder%2Fmodel.pmx")
        .body(Body::from(vec![1u8, 2, 3, 4]))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["ok"], true);

    for _ in 0..2 {
        let r = post_json(
            &app,
            "/api/upload/done",
            json!({"items": [{"key": "groupkey1", "roots": ["folder"]}]}),
        )
        .await;
        let added = r["added"].as_array().unwrap();
        if !added.is_empty() {
            assert_eq!(added.len(), 1);
        }
    }
    let st = get_json(&app, "/api/state").await;
    let files = st["files"].as_array().unwrap();
    assert_eq!(files.len(), 1);
    assert_eq!(files[0]["name"], "model.pmx");
    let up = tmp.0.join("uploads").to_string_lossy().to_lowercase();
    assert!(files[0]["path"]
        .as_str()
        .unwrap()
        .to_lowercase()
        .starts_with(&up));

    // 路径穿越会被清洗（.. 被忽略），不会写出上传目录
    let req = Request::builder()
        .method(Method::POST)
        .uri("/api/upload?key=k2&path=..%2F..%2Fescape.pmx")
        .body(Body::from(vec![9u8]))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["ok"], true);
    assert!(!tmp.0.join("escape.pmx").exists());
    assert!(!tmp.0.parent().unwrap().join("escape.pmx").exists());
}

#[tokio::test]
async fn native_mode_is_reported_and_rejects_uploads() {
    let tmp = TempDir::new("native");
    let (_b, app) = make_backend_with(&tmp, true, DEFAULT_MAX_UPLOAD_BYTES);
    let st = get_json(&app, "/api/state").await;
    assert_eq!(st["native"], true);
    assert_eq!(
        st["features"]["max_upload_bytes"].as_u64().unwrap(),
        DEFAULT_MAX_UPLOAD_BYTES
    );

    let req = Request::builder()
        .method(Method::POST)
        .uri("/api/upload?key=native&path=model.pmx")
        .body(Body::from("should not be uploaded"))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["error"], "native_mode");
    assert!(files_under(&tmp.0.join("uploads")).is_empty());

    let (status, _, bytes) = send(
        &app,
        Method::POST,
        "/api/upload/done",
        Some(json!({"items": []})),
    )
    .await;
    assert_eq!(status, 403);
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["error"], "native_mode");
}

#[tokio::test]
async fn streaming_upload_enforces_limit_and_cleans_partial_files() {
    let tmp = TempDir::new("limit");
    let (_b, app) = make_backend_with(&tmp, false, 4);

    // 无 Content-Length（分块 / 未知长度）时也在流式写入过程中按字节数拒绝。
    let req = Request::builder()
        .method(Method::POST)
        .uri("/api/upload?key=too-big&path=big.pmx")
        .body(Body::from(vec![1u8; 5]))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["error"], "upload_too_large");
    assert_eq!(v["limit"], 4);
    assert!(
        files_under(&tmp.0.join("uploads")).is_empty(),
        "超限上传不能留下 .part 或最终文件"
    );

    // 声明了 Content-Length 的请求在写盘前就拒绝。
    let req = Request::builder()
        .method(Method::POST)
        .uri("/api/upload?key=declared&path=big.pmx")
        .header(header::CONTENT_LENGTH, "5")
        .body(Body::from(vec![1u8; 5]))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert!(files_under(&tmp.0.join("uploads")).is_empty());

    // 刚好的大小可以完整写入，并能按原流程加入文件列表。
    let req = Request::builder()
        .method(Method::POST)
        .uri("/api/upload?key=exact&path=model.pmx")
        .header(header::CONTENT_LENGTH, "4")
        .body(Body::from(vec![7u8; 4]))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["bytes"], 4);
    let r = post_json(
        &app,
        "/api/upload/done",
        json!({"items": [{"key": "exact", "roots": ["model.pmx"]}]}),
    )
    .await;
    assert_eq!(r["added"].as_array().unwrap().len(), 1);
    let files = files_under(&tmp.0.join("uploads"));
    assert_eq!(files.len(), 1);
    assert!(files[0].to_string_lossy().ends_with("model.pmx"));
}

#[tokio::test]
async fn upload_larger_than_json_body_limit_streams_to_disk() {
    const SIZE: usize = 33 * 1024 * 1024;
    let tmp = TempDir::new("stream-large");
    let (_b, app) = make_backend_with(&tmp, false, 64 * 1024 * 1024);
    let req = Request::builder()
        .method(Method::POST)
        .uri("/api/upload?key=large&path=large.pmx")
        .header(header::CONTENT_LENGTH, SIZE)
        .body(Body::from(vec![5u8; SIZE]))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["bytes"], SIZE);
    let files = files_under(&tmp.0.join("uploads"));
    assert_eq!(files.len(), 1);
    assert_eq!(std::fs::metadata(&files[0]).unwrap().len(), SIZE as u64);
}

#[tokio::test]
async fn close_removes_session_temp_dir_and_open_rejects_missing_paths() {
    let tmp = TempDir::new("cleanup");
    let (b, app) = make_backend(&tmp);
    let preview_dir = b.tmp_dir.clone();
    std::fs::write(preview_dir.join("leftover.part"), b"x").unwrap();
    assert!(preview_dir.is_dir());

    let r = post_json(&app, "/api/open", json!({"path": ""})).await;
    assert_eq!(r["ok"], false);
    let missing = tmp.0.join("missing-output.vrm");
    let r = post_json(
        &app,
        "/api/open",
        json!({"path": missing.to_string_lossy()}),
    )
    .await;
    assert_eq!(r["ok"], false);

    b.close();
    assert!(!preview_dir.exists());
    b.close();
    assert!(!preview_dir.exists());
}

#[tokio::test]
async fn rules_import_select_and_reload() {
    let tmp = TempDir::new("rules");
    let (_b, app) = make_backend(&tmp);
    let r = get_json(&app, "/api/rules").await;
    assert_eq!(r["builtin"]["file"], "default.json");
    assert_eq!(r["active"], 0);
    assert_eq!(r["has_custom"], false);

    // 非法 JSON 不写盘，进 failed
    let r = post_json(
        &app,
        "/api/rules/import",
        json!({"items": [{"name": "bad.json", "content": "{"}]}),
    )
    .await;
    assert_eq!(r["failed"].as_array().unwrap().len(), 1);
    assert!(r["imported"].as_array().unwrap().is_empty());

    // 合法规则：会被改名成 .json 并自动启用
    let overlay =
        json!({"version": 1, "name": "测试规则", "bones": {"mmd_to_vrm": {"测试头": "head"}}});
    let r = post_json(
        &app,
        "/api/rules/import",
        json!({"items": [{"name": "my-rule.json.disabled", "content": overlay.to_string()}]}),
    )
    .await;
    assert_eq!(r["imported"], json!(["my-rule.json"]));
    assert_eq!(r["active"], 1);
    assert_eq!(r["files"][0]["ok"], true);
    assert_eq!(r["files"][0]["enabled"], true);
    assert_eq!(r["files"][0]["name"], "测试规则");
    assert!(r["sig"].as_str().unwrap().len() >= 8);
    assert!(Path::new(r["dir"].as_str().unwrap())
        .join("my-rule.json")
        .is_file());

    // 停用后 active 归零、文件 enabled=false
    let r = post_json(
        &app,
        "/api/rules/select",
        json!({"disabled": ["my-rule.json"]}),
    )
    .await;
    assert_eq!(r["active"], 0);
    assert_eq!(r["files"][0]["enabled"], false);
    let st = get_json(&app, "/api/state").await;
    assert_eq!(st["opts"]["rules"]["disabled"][0], "my-rule.json");

    // 重新启用
    let r = post_json(&app, "/api/rules/select", json!({"disabled": []})).await;
    assert_eq!(r["active"], 1);

    let r = post_json(&app, "/api/rules/reload", json!({})).await;
    assert_eq!(r["active"], 1);
    assert_eq!(r["files"].as_array().unwrap().len(), 1);

    // 规则 JSON 里只有内置规则时的状态
    let _ = post_json(
        &app,
        "/api/rules/select",
        json!({"disabled": ["my-rule.json"]}),
    )
    .await;
    let st = get_json(&app, "/api/state").await;
    assert_eq!(st["rules"]["active"], 0);
}

#[tokio::test]
async fn events_long_poll_wakes_on_new_log() {
    let tmp = TempDir::new("longpoll");
    let (b, app) = make_backend(&tmp);
    let b2 = b.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(150)).await;
        b2.log("后台线程写日志", Some("info"), None, None);
    });
    let t0 = Instant::now();
    let events = get_json(&app, "/api/events?after=0").await;
    let elapsed = t0.elapsed();
    let evs = events["events"].as_array().unwrap();
    assert!(!evs.is_empty());
    assert_eq!(evs.last().unwrap()["msg"], "后台线程写日志");
    assert!(
        elapsed < Duration::from_secs(10),
        "长轮询应该被新日志立即唤醒，实际等了 {elapsed:?}"
    );
}

#[tokio::test]
async fn bad_json_and_unknown_post() {
    let tmp = TempDir::new("bad");
    let (_b, app) = make_backend(&tmp);
    let req = Request::builder()
        .method(Method::POST)
        .uri("/api/options")
        .body(Body::from("{not json"))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status().as_u16(), 400);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["error"], "bad json");

    let (status, _, bytes) =
        send(&app, Method::POST, "/api/no-such-endpoint", Some(json!({}))).await;
    assert_eq!(status, 404);
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["error"], "unknown");

    // 预览 / Tune 的「找不到文件」错误码和前端约定一致
    let v = post_json(&app, "/api/preview", json!({"id": "missing"})).await;
    assert_eq!(v["error"], "no such file");
    let v = post_json(&app, "/api/tune", json!({"id": "missing"})).await;
    assert_eq!(v["error"], "no such file");
    let v = post_json(&app, "/api/archive/members", json!({"id": "missing"})).await;
    assert_eq!(v["error"], "no such file");
}

//! HTTP 路由：把 `ui/web` 现有的 `/api/*` 约定接到 `backend.rs` 的 [`Backend`] 上，
//! 同时提供 `/`（ui/web）和 `/viewer/`（ui/viewer）的静态文件和 `/file/<token>` 文件读取。

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, State};
use axum::http::{header, HeaderValue, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};

use crate::backend::{reveal, Backend};
use crate::util;

/// 构造完整的 axum 路由（带共享的 Backend 状态）。
pub fn router(backend: Arc<Backend>) -> Router {
    Router::new()
        .route("/api/state", get(api_state))
        .route("/api/events", get(api_events))
        .route("/api/ping", get(api_ping))
        .route("/api/rules", get(api_rules))
        .route("/file/{*rest}", get(api_file))
        .route("/api/add", post(api_add))
        .route("/api/upload", post(api_upload))
        .route("/api/upload/done", post(api_upload_done))
        .route("/api/pick", post(api_pick))
        .route("/api/pick_output", post(api_pick_output))
        .route("/api/pick_ue_ref", post(api_pick_ue_ref))
        .route("/api/remove", post(api_remove))
        .route("/api/clear", post(api_clear))
        .route("/api/options", post(api_options))
        .route("/api/convert", post(api_convert))
        .route("/api/stop", post(api_stop))
        .route("/api/preview", post(api_preview))
        .route("/api/rules/select", post(api_rules_select))
        .route("/api/rules/reload", post(api_rules_reload))
        .route("/api/rules/open", post(api_rules_open))
        .route("/api/rules/import", post(api_rules_import))
        .route("/api/archive/members", post(api_archive_members))
        .route("/api/archive/password", post(api_archive_password))
        .route("/api/open", post(api_open))
        .route("/api/tune", post(api_tune))
        .route("/api/tune/save", post(api_tune_save))
        .route("/api/tune/thumb", post(api_tune_thumb))
        .route("/api/snapshot", post(api_snapshot))
        .route("/api/logs/clear", post(api_logs_clear))
        .route("/api/logs/client", post(api_logs_client))
        .route("/api/logs/open", post(api_logs_open))
        .fallback(static_handler)
        .layer(DefaultBodyLimit::disable())
        .with_state(backend)
}

/// Python 真值语义（只用于请求体里的布尔字段）。
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|x| x != 0.0).unwrap_or(false),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn str_list(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn str_opt(v: Option<&Value>) -> Option<String> {
    v.and_then(Value::as_str).map(str::to_string)
}

fn parse_body(body: &Bytes) -> Result<Value, Response> {
    if body.is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_slice::<Value>(body).map_err(|_| bad_json())
}

fn bad_json() -> Response {
    (StatusCode::BAD_REQUEST, Json(json!({"error": "bad json"}))).into_response()
}

fn ok(v: Value) -> Response {
    Json(v).into_response()
}

fn not_found() -> Response {
    (StatusCode::NOT_FOUND, "404 Not Found").into_response()
}

// --------------------------------------------------------------- GET 接口 --

async fn api_state(State(b): State<Arc<Backend>>) -> Json<Value> {
    Json(b.state())
}

async fn api_ping() -> Json<Value> {
    Json(json!({}))
}

async fn api_rules(State(b): State<Arc<Backend>>) -> Json<Value> {
    Json(b.rules_info())
}

/// `/api/events?after=N`：长轮询，最多等 20 秒；有新事件就立即返回 `{"events": [...]}`。
async fn api_events(
    State(b): State<Arc<Backend>>,
    Query(q): Query<HashMap<String, String>>,
) -> Json<Value> {
    let after = q
        .get("after")
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    loop {
        // 先把等待者登记到 Notify，再检查事件，避免刚好错过唤醒。
        let notified = b.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        let evs = b.events_after(after);
        if !evs.is_empty() || tokio::time::Instant::now() >= deadline {
            return Json(json!({"events": evs}));
        }
        let _ = tokio::time::timeout_at(deadline, notified).await;
    }
}

/// `/file/<token>/<name>`：只提供登记过的文件（预览 VRM / 缩略图 PNG）。
async fn api_file(State(b): State<Arc<Backend>>, AxumPath(rest): AxumPath<String>) -> Response {
    let token = rest.split('/').next().unwrap_or("");
    let Some(path) = b.token_path(token) else {
        return not_found();
    };
    if !path.is_file() {
        return not_found();
    }
    let Ok(bytes) = tokio::fs::read(&path).await else {
        return not_found();
    };
    let ct = if path.to_string_lossy().to_lowercase().ends_with(".png") {
        "image/png"
    } else {
        "model/gltf-binary"
    };
    let mut resp = Response::new(Body::from(bytes));
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(ct));
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

/// 兜底：静态文件（`/` → ui/web，`/viewer/` → ui/viewer）；未知 POST 返回 404 JSON。
async fn static_handler(State(b): State<Arc<Backend>>, method: Method, uri: Uri) -> Response {
    if method == Method::POST {
        return (StatusCode::NOT_FOUND, Json(json!({"error": "unknown"}))).into_response();
    }
    let decoded = util::percent_decode(uri.path());
    let (root, rel) = if let Some(r) = decoded.strip_prefix("/viewer/") {
        (b.viewer_dir.clone(), r.to_string())
    } else {
        (
            b.web_dir.clone(),
            decoded.trim_start_matches('/').to_string(),
        )
    };
    let mut file = root;
    let mut any = false;
    for part in rel.split('/') {
        if part.is_empty() || part == "." || part == ".." {
            continue;
        }
        file.push(part);
        any = true;
    }
    if !any {
        file.push("index.html");
    }
    if file.is_dir() {
        file.push("index.html");
    }
    let Ok(bytes) = tokio::fs::read(&file).await else {
        return not_found();
    };
    let ct = util::mime_for(&file);
    let mut resp = Response::new(Body::from(bytes));
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(ct));
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

// -------------------------------------------------------------- POST 接口 --

async fn api_add(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let paths = str_list(body.get("paths"));
    ok(json!({"added": b.add_paths(&paths)}))
}

async fn api_upload(
    State(b): State<Arc<Backend>>,
    Query(q): Query<HashMap<String, String>>,
    body: Bytes,
) -> Response {
    let key = q.get("key").cloned().unwrap_or_default();
    let rel = q.get("path").cloned().unwrap_or_default();
    ok(b.upload(&key, &rel, &body))
}

async fn api_upload_done(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let items = body.get("items").cloned().unwrap_or(Value::Null);
    ok(json!({"added": b.upload_done(&items)}))
}

async fn api_pick(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let folder = truthy(body.get("folder"));
    let paths = tokio::task::spawn_blocking(move || Backend::pick_dialog(folder, false))
        .await
        .unwrap_or_default();
    ok(json!({"added": b.add_paths(&paths)}))
}

async fn api_pick_output() -> Response {
    let paths = tokio::task::spawn_blocking(|| Backend::pick_dialog(true, false))
        .await
        .unwrap_or_default();
    ok(json!({"folder": paths.first().cloned().unwrap_or_default()}))
}

async fn api_pick_ue_ref(State(b): State<Arc<Backend>>) -> Response {
    match tokio::task::spawn_blocking(move || b.pick_ue_ref()).await {
        Ok(v) => ok(v),
        Err(_) => ok(json!({"path": ""})),
    }
}

async fn api_remove(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    b.remove(&str_list(body.get("ids")));
    ok(json!({}))
}

async fn api_clear(State(b): State<Arc<Backend>>) -> Response {
    b.clear();
    ok(json!({}))
}

async fn api_options(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let opts = body.get("opts").filter(|v| !v.is_null());
    let lang = body.get("lang").and_then(Value::as_str);
    let ui = body.get("ui").filter(|v| !v.is_null());
    ok(b.set_options(opts, lang, ui))
}

async fn api_convert(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let ids = match body.get("ids") {
        Some(Value::Array(_)) => Some(str_list(body.get("ids"))),
        _ => None,
    };
    let started = b.convert(ids.as_deref());
    ok(json!({"started": started}))
}

async fn api_stop(State(b): State<Arc<Backend>>) -> Response {
    b.stop();
    ok(json!({}))
}

async fn api_preview(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let fid = body.get("id").and_then(Value::as_str).unwrap_or("");
    let output = body
        .get("output")
        .and_then(Value::as_u64)
        .map(|x| x as usize);
    let member = body
        .get("member")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let force_temp = truthy(body.get("force_temp"));
    ok(b.preview(fid, output, member, force_temp))
}

async fn api_archive_members(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let fid = body.get("id").and_then(Value::as_str).unwrap_or("");
    ok(b.archive_members(fid))
}

async fn api_archive_password(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let fid = body.get("id").and_then(Value::as_str).unwrap_or("");
    let password = match body.get("password") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    };
    let all = truthy(body.get("all"));
    ok(b.set_password(fid, &password, all))
}

async fn api_open(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let _ = &b;
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let path = str_opt(body.get("path")).unwrap_or_default();
    let opened = !path.is_empty() && reveal(Path::new(&path));
    ok(json!({"ok": opened}))
}

async fn api_tune(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let fid = body.get("id").and_then(Value::as_str).unwrap_or("");
    let model = body.get("model").and_then(Value::as_str);
    ok(b.tune_info(fid, model))
}

async fn api_tune_save(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let fid = body.get("id").and_then(Value::as_str).unwrap_or("");
    let edits = body
        .get("edits")
        .filter(|v| !v.is_null())
        .cloned()
        .unwrap_or_else(|| json!({}));
    let model = body.get("model").and_then(Value::as_str);
    ok(b.tune_save(fid, &edits, None, None, true, model))
}

async fn api_tune_thumb(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let fid = body.get("id").and_then(Value::as_str).unwrap_or("");
    let data = body.get("data").and_then(Value::as_str).unwrap_or("");
    let auto = truthy(body.get("auto"));
    let model = body.get("model").and_then(Value::as_str);
    ok(b.tune_thumb(fid, data, auto, model))
}

async fn api_snapshot(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let name = body.get("name").and_then(Value::as_str);
    let data = body.get("data").and_then(Value::as_str).unwrap_or("");
    let model = body.get("model").and_then(Value::as_str);
    ok(json!({"path": b.snapshot(name, data, model)}))
}

async fn api_rules_select(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    ok(b.rules_select(&str_list(body.get("disabled"))))
}

async fn api_rules_reload(State(b): State<Arc<Backend>>) -> Response {
    ok(b.rules_reload())
}

async fn api_rules_open(State(b): State<Arc<Backend>>) -> Response {
    ok(b.rules_open())
}

async fn api_rules_import(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let items: Vec<Value> = match body.get("items") {
        Some(Value::Array(a)) => a.clone(),
        Some(Value::Object(_)) => vec![body["items"].clone()],
        _ => {
            if body.get("content").is_some() {
                vec![body.clone()]
            } else {
                Vec::new()
            }
        }
    };
    ok(b.rules_import(&items))
}

async fn api_logs_clear(State(b): State<Arc<Backend>>) -> Response {
    b.clear_logs();
    ok(json!({"ok": true}))
}

async fn api_logs_client(State(b): State<Arc<Backend>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let msg = body.get("msg").and_then(Value::as_str).unwrap_or("");
    let tag = body.get("tag").and_then(Value::as_str);
    let fid = body.get("file").and_then(Value::as_str);
    let en = body.get("en").and_then(Value::as_str);
    ok(b.log_client(msg, tag, fid, en))
}

async fn api_logs_open(State(b): State<Arc<Backend>>) -> Response {
    ok(json!({"ok": b.open_log_file()}))
}

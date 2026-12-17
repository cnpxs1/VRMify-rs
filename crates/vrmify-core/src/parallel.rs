//! 转换并发策略与线程池，移植自 Python `convert/parallel.py`。
//!
//! Python 版用多进程绕开 GIL；Rust 版转换本身是原生代码，改用线程池：
//! 每个任务在自己的线程里运行，任务日志通过通道送回调用线程，再由调用线程
//! 交给 `log_for`，任务完成的 `done` 回调也在调用线程、并且在该任务的日志
//! 都送达之后调用。任务闭包可以借用调用方的数据（使用 `std::thread::scope`，
//! 不要求 `'static`），但必须实现 `Send`。
//!
//! 并发预算沿用 Python 版：物理核数 − 1（上限 [`MAX_AUTO`]），并按可用内存的
//! [`MEM_SHARE`] 与每个任务的内存估计做收缩。`VRMIFY_WORKER=1` 表示当前已在
//! 并行任务内，不再继续并行（[`in_worker`]），[`jobs_for`] 与 [`threads`] 都会
//! 据此收紧。

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::{mpsc, Mutex, OnceLock};
use std::thread;
use std::time::Duration;

/// 标记当前进程/线程处于并行任务内部的环境变量名。
pub const WORKER_ENV: &str = "VRMIFY_WORKER";
/// 自动并行时最多同时跑几个任务。
pub const MAX_AUTO: usize = 8;
/// 不知道任务多大时按每个任务这么多 GB 估算。
pub const GB_PER_JOB: f64 = 1.5;
/// 并行任务合计最多占可用内存的比例。
pub const MEM_SHARE: f64 = 0.8;

/// 当前是否已经在并行任务里（此时不再开新的并行，避免嵌套并行）。
pub fn in_worker() -> bool {
    std::env::var(WORKER_ENV).map(|v| v == "1").unwrap_or(false)
}

// ------------------------------------------------------------------ 内存 --

/// 可用物理内存（GB）；拿不到时按 8 GB 算。
pub fn free_memory_gb() -> f64 {
    #[cfg(windows)]
    {
        if let Some(v) = free_memory_gb_windows() {
            return v;
        }
        return 8.0;
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(v) = free_memory_gb_linux() {
            return v;
        }
        return 8.0;
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        8.0
    }
}

#[cfg(windows)]
fn free_memory_gb_windows() -> Option<f64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    // SAFETY：结构体按 Windows API 的布局声明，长度字段先填好再传指针。
    unsafe {
        let mut m: MemoryStatusEx = std::mem::zeroed();
        m.dw_length = std::mem::size_of::<MemoryStatusEx>() as u32;
        if GlobalMemoryStatusEx(&mut m) != 0 {
            Some(m.ull_avail_phys as f64 / 1024.0 / 1024.0 / 1024.0)
        } else {
            None
        }
    }
}

#[cfg(target_os = "linux")]
fn free_memory_gb_linux() -> Option<f64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut info: HashMap<String, u64> = HashMap::new();
    for line in text.lines() {
        let (k, rest) = line.split_once(':')?;
        if let Some(first) = rest.split_whitespace().next() {
            if let Ok(v) = first.parse::<u64>() {
                info.insert(k.trim().to_string(), v);
            }
        }
    }
    let kb = info
        .get("MemAvailable")
        .copied()
        .filter(|v| *v > 0)
        .or_else(|| {
            let v = info.get("MemFree").copied().unwrap_or(0)
                + info.get("Cached").copied().unwrap_or(0);
            (v > 0).then_some(v)
        })?;
    Some(kb as f64 / 1024.0 / 1024.0)
}

// ------------------------------------------------------------------ 核数 --

/// 物理核数（超线程的两个逻辑核算一个）；拿不到时按逻辑核数。
pub fn cores() -> usize {
    static CACHE: OnceLock<usize> = OnceLock::new();
    *CACHE.get_or_init(|| {
        let physical = detect_cores();
        if physical > 0 {
            physical
        } else {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        }
    })
}

#[cfg(windows)]
fn detect_cores() -> usize {
    #[repr(C)]
    struct Slpi {
        mask: usize,
        relationship: i32,
        _pad: u32,
        _data: [u64; 2],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformation(buffer: *mut Slpi, returned_length: *mut u32) -> i32;
    }
    // SAFETY：先查询所需缓冲区长度，再按该长度分配并让 API 填充。
    unsafe {
        let mut size: u32 = 0;
        GetLogicalProcessorInformation(std::ptr::null_mut(), &mut size);
        if size == 0 {
            return 0;
        }
        let count = size as usize / std::mem::size_of::<Slpi>();
        if count == 0 {
            return 0;
        }
        let mut buf: Vec<Slpi> = Vec::with_capacity(count);
        let mut got = size;
        if GetLogicalProcessorInformation(buf.as_mut_ptr(), &mut got) == 0 {
            return 0;
        }
        let n = (got as usize / std::mem::size_of::<Slpi>()).min(count);
        let slice = std::slice::from_raw_parts(buf.as_ptr(), n);
        // RelationProcessorCore == 0。
        slice.iter().filter(|i| i.relationship == 0).count()
    }
}

#[cfg(target_os = "linux")]
fn detect_cores() -> usize {
    let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") else {
        return 0;
    };
    let mut seen: std::collections::HashSet<(String, String)> = std::collections::HashSet::new();
    let mut phys = "0".to_string();
    for line in text.lines() {
        let Some((key, val)) = line.split_once(':') else {
            continue;
        };
        match key.trim() {
            "physical id" => phys = val.trim().to_string(),
            "core id" => {
                seen.insert((phys.clone(), val.trim().to_string()));
            }
            _ => {}
        }
    }
    seen.len()
}

#[cfg(not(any(windows, target_os = "linux")))]
fn detect_cores() -> usize {
    if cfg!(target_os = "macos") {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "hw.physicalcpu"])
            .output()
        {
            if out.status.success() {
                if let Ok(n) = String::from_utf8_lossy(&out.stdout).trim().parse::<usize>() {
                    if n > 0 {
                        return n;
                    }
                }
            }
        }
    }
    0
}

/// 一个转换内部同时处理几张贴图：最多 4 个；在并行任务里最多 2 个。
pub fn threads() -> usize {
    let logical = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let cap = if in_worker() { 2 } else { 4 };
    logical.min(cap).max(1)
}

/// 自动并行最多同时跑几个（还没看内存）：物理核数 − 1，最多 [`MAX_AUTO`] 个。
pub fn auto_jobs() -> usize {
    cores().saturating_sub(1).clamp(1, MAX_AUTO)
}

/// 同时跑几个任务。`setting > 0` 时按设置（不超过任务数）；`0` 时自动。
///
/// `mem_gb`：每个任务的内存峰值估计（GB）。给出时按降序累加，取「最大的几个
/// 加起来不超过可用内存的 [`MEM_SHARE`]」；不给时按每个 [`GB_PER_JOB`] 算。
pub fn jobs_for(n_tasks: usize, setting: i64, mem_gb: Option<&[f64]>) -> usize {
    if n_tasks <= 1 || in_worker() {
        return 1;
    }
    jobs_for_with(n_tasks, setting, mem_gb, free_memory_gb(), cores())
}

/// 与 [`jobs_for`] 相同的预算计算，但内存与核数由调用方显式给出（方便测试）。
pub fn jobs_for_with(
    n_tasks: usize,
    setting: i64,
    mem_gb: Option<&[f64]>,
    free_gb: f64,
    core_count: usize,
) -> usize {
    if n_tasks <= 1 {
        return 1;
    }
    if setting > 0 {
        return (setting as usize).min(n_tasks);
    }
    let auto = core_count.saturating_sub(1).clamp(1, MAX_AUTO);
    let cap = auto.min(n_tasks);
    match mem_gb {
        None => {
            let by_mem = (free_gb / GB_PER_JOB).floor();
            let by_mem = if by_mem < 1.0 { 1 } else { by_mem as usize };
            cap.min(by_mem).max(1)
        }
        Some(mems) if mems.is_empty() => {
            let by_mem = (free_gb / GB_PER_JOB).floor();
            let by_mem = if by_mem < 1.0 { 1 } else { by_mem as usize };
            cap.min(by_mem).max(1)
        }
        Some(mems) => {
            let mut sorted: Vec<f64> = mems.to_vec();
            sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            let mut k = 0usize;
            let mut total = 0.0f64;
            for m in sorted.into_iter().take(cap) {
                total += m;
                if total > free_gb * MEM_SHARE {
                    break;
                }
                k += 1;
            }
            k.max(1)
        }
    }
}

// ------------------------------------------------------------------ 线程池 --

/// 单个任务失败时的摘要（`summary`）与完整回溯文本（`detail`）。
#[derive(Clone, Debug, Default)]
pub struct TaskFailure {
    /// 一行错误摘要，通常是错误类型的 `Display` 文本。
    pub summary: String,
    /// 完整回溯或补充信息（目前是 Rust 的 backtrace 文本）。
    pub detail: String,
}

impl TaskFailure {
    /// 直接构造摘要与详情。
    pub fn new(summary: impl Into<String>, detail: impl Into<String>) -> Self {
        TaskFailure {
            summary: summary.into(),
            detail: detail.into(),
        }
    }

    /// 由任意 `Display` 错误构造，详情取当前 backtrace。
    pub fn from_error<E: std::fmt::Display>(err: E) -> Self {
        let summary = format!("{err}");
        let detail = std::backtrace::Backtrace::force_capture().to_string();
        TaskFailure { summary, detail }
    }

    /// 由 `catch_unwind` 捕获的 panic 负载构造。
    pub fn from_panic(payload: &(dyn std::any::Any + Send)) -> Self {
        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = payload.downcast_ref::<String>() {
            s.clone()
        } else {
            "未知 panic".to_string()
        };
        TaskFailure::new(format!("panic：{msg}"), msg)
    }
}

impl std::fmt::Display for TaskFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.summary)
    }
}

impl std::error::Error for TaskFailure {}

/// 任务收到的一条日志的写入器类型。
pub type TaskSink<'a> = dyn FnMut(&str, Option<&str>) + 'a;

/// 一个并行任务：键、可选权重估计与可发送给工作线程的闭包。
///
/// 闭包以 `&mut dyn FnMut(&str, Option<&str>)` 接收日志写入器；
/// 返回 `Ok(T)` 或 [`TaskFailure`]。单个任务失败（包括 panic）不会影响其它任务。
pub struct Task<'a, K, T> {
    /// 任务键，用来在结果映射里取回结果，也是 `log_for` / `start` / `done` 的键。
    pub key: K,
    /// 预估工作量或文件体积；`run` 会按它降序（LPT）投递任务，同权保持原顺序。
    pub weight: f64,
    /// 在工作线程中执行的闭包。
    pub run: Box<dyn FnOnce(&mut TaskSink<'_>) -> Result<T, TaskFailure> + Send + 'a>,
}

impl<'a, K, T> Task<'a, K, T> {
    /// 用键、权重与闭包构造一个任务。
    pub fn new<F>(key: K, weight: f64, run: F) -> Self
    where
        F: FnOnce(&mut TaskSink<'_>) -> Result<T, TaskFailure> + Send + 'a,
    {
        Task {
            key,
            weight,
            run: Box::new(run),
        }
    }
}

enum Message<T> {
    Started(usize),
    Log(usize, String, Option<String>),
    Done(usize, Result<T, TaskFailure>),
    WorkerDone,
}

/// 并发执行一组任务，返回 `{key: 结果}`。
///
/// * `jobs` 为同时运行的工作线程数（至少 1，最多任务数）。
/// * `log_for(key, msg, tag)` 在调用线程里、按日志到达顺序调用；任务日志已带好标签。
/// * `start(key)` 在任务开始执行时、在调用线程里调用（每个任务一次）。
/// * `done(key, &result)` 在该任务的日志全部送达之后、在调用线程里调用。
/// * `should_stop()` 返回真后不再开始新任务；已经开始的会跑完。
///
/// `tasks` 为空时直接返回空映射。没有执行的任务不会出现在结果里。
pub fn run<'a, K, T>(
    tasks: Vec<Task<'a, K, T>>,
    jobs: usize,
    mut log_for: impl FnMut(&K, &str, Option<&str>),
    mut start: Option<&mut dyn FnMut(&K)>,
    mut done: Option<&mut dyn FnMut(&K, &Result<T, TaskFailure>)>,
    should_stop: Option<&(dyn Fn() -> bool + Sync)>,
) -> HashMap<K, Result<T, TaskFailure>>
where
    K: Eq + Hash,
    T: Send,
{
    let n = tasks.len();
    if n == 0 {
        return HashMap::new();
    }
    let mut keys: Vec<K> = Vec::with_capacity(n);
    let mut weights: Vec<f64> = Vec::with_capacity(n);
    let mut runs: Vec<
        Option<Box<dyn FnOnce(&mut TaskSink<'_>) -> Result<T, TaskFailure> + Send + 'a>>,
    > = Vec::with_capacity(n);
    for t in tasks {
        keys.push(t.key);
        weights.push(t.weight);
        runs.push(Some(t.run));
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        weights[b]
            .partial_cmp(&weights[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let queue: Mutex<VecDeque<usize>> = Mutex::new(order.into_iter().collect());
    let slots: Mutex<Vec<Option<_>>> = Mutex::new(runs);
    let workers = jobs.clamp(1, n);
    let mut results: Vec<Option<Result<T, TaskFailure>>> = (0..n).map(|_| None).collect();
    let (tx, rx) = mpsc::channel::<Message<T>>();

    thread::scope(|scope| {
        for _ in 0..workers {
            let tx = tx.clone();
            let queue = &queue;
            let slots = &slots;
            scope.spawn(move || {
                loop {
                    if let Some(stop) = should_stop {
                        if stop() {
                            break;
                        }
                    }
                    let idx = {
                        let mut q = match queue.lock() {
                            Ok(g) => g,
                            Err(e) => e.into_inner(),
                        };
                        q.pop_front()
                    };
                    let Some(idx) = idx else { break };
                    let run = {
                        let mut sl = match slots.lock() {
                            Ok(g) => g,
                            Err(e) => e.into_inner(),
                        };
                        sl[idx].take()
                    };
                    let Some(run) = run else { continue };
                    let _ = tx.send(Message::Started(idx));
                    let log_tx = tx.clone();
                    let mut sink = |msg: &str, tag: Option<&str>| {
                        let _ = log_tx.send(Message::Log(
                            idx,
                            msg.to_string(),
                            tag.map(str::to_string),
                        ));
                    };
                    let result =
                        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            run(&mut sink)
                        })) {
                            Ok(r) => r,
                            Err(payload) => Err(TaskFailure::from_panic(payload.as_ref())),
                        };
                    let _ = tx.send(Message::Done(idx, result));
                }
                let _ = tx.send(Message::WorkerDone);
            });
        }
        drop(tx);
        let mut worker_done = 0usize;
        while worker_done < workers {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(Message::Started(i)) => {
                    if let Some(f) = start.as_deref_mut() {
                        f(&keys[i]);
                    }
                }
                Ok(Message::Log(i, msg, tag)) => {
                    log_for(&keys[i], &msg, tag.as_deref());
                }
                Ok(Message::Done(i, res)) => {
                    results[i] = Some(res);
                    if let Some(f) = done.as_deref_mut() {
                        if let Some(r) = results[i].as_ref() {
                            f(&keys[i], r);
                        }
                    }
                }
                Ok(Message::WorkerDone) => worker_done += 1,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    });

    let mut out = HashMap::with_capacity(n);
    for (i, key) in keys.into_iter().enumerate() {
        if let Some(r) = results[i].take() {
            out.insert(key, r);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn jobs_budget_matches_python_examples() {
        let jobs = |n: usize, mem: Option<&[f64]>, free: f64, cpu: usize| {
            jobs_for_with(n, 0, mem, free, cpu)
        };
        assert_eq!(jobs(4, None, 4.0, 8), 2);
        assert_eq!(jobs(4, Some(&[0.5, 0.5, 0.5, 0.5]), 4.0, 8), 4);
        assert_eq!(jobs(4, Some(&[1.0, 1.0, 1.0, 1.0]), 4.0, 8), 3);
        assert_eq!(jobs(4, Some(&[0.25, 1.5, 0.25, 1.5]), 4.0, 8), 2);
        assert_eq!(jobs(4, Some(&[1.5, 1.5, 1.5, 1.5]), 1.0, 8), 1);
        assert_eq!(jobs(4, Some(&[0.2, 0.2, 0.2, 0.2]), 4.0, 3), 2);
        assert_eq!(jobs(4, Some(&[0.2, 0.2, 0.2, 0.2]), 4.0, 1), 1);
        assert_eq!(jobs(20, Some(&[0.2; 20]), 30.0, 16), 8);
        assert_eq!(jobs(20, Some(&[1.0; 20]), 5.0, 16), 4);
        assert_eq!(jobs(1, Some(&[0.2]), 1.0, 8), 1);
        assert_eq!(jobs_for_with(4, 3, Some(&[0.2; 4]), 1.0, 1), 3);
    }

    #[test]
    fn lpt_dispatch_and_results() {
        use std::sync::Condvar;

        let started = Arc::new(Mutex::new(Vec::<String>::new()));
        // Tasks wait after they are picked, so the two initial tasks cannot finish (and let
        // later tasks start) before the receiver has seen their Started messages.
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let wait = |gate: &Arc<(Mutex<bool>, Condvar)>| {
            let (lock, cv) = &**gate;
            let mut open = lock.lock().unwrap();
            while !*open {
                open = cv.wait(open).unwrap();
            }
        };
        let task_gate = gate.clone();
        let tasks: Vec<Task<'static, String, i32>> = vec![
            Task::new("small".to_string(), 10.0, {
                let gate = task_gate.clone();
                move |_| {
                    wait(&gate);
                    Ok(1)
                }
            }),
            Task::new("big".to_string(), 1000.0, {
                let gate = task_gate.clone();
                move |_| {
                    wait(&gate);
                    Ok(3)
                }
            }),
            Task::new("mid_a".to_string(), 200.0, {
                let gate = task_gate.clone();
                move |_| {
                    wait(&gate);
                    Ok(2)
                }
            }),
            Task::new("mid_b".to_string(), 200.0, move |_| {
                wait(&task_gate);
                Ok(22)
            }),
        ];
        let started_clone = started.clone();
        let gate_cb = gate.clone();
        let mut start_cb = |k: &String| {
            let mut list = started_clone.lock().unwrap();
            list.push(k.clone());
            if list.len() == 2 {
                *gate_cb.0.lock().unwrap() = true;
                gate_cb.1.notify_all();
            }
        };
        let res = run(tasks, 2, |_, _, _| {}, Some(&mut start_cb), None, None);
        let mut started = started.lock().unwrap().clone();
        assert_eq!(started.len(), 4);
        started[..2].sort();
        started[2..].sort();
        assert_eq!(started, ["big", "mid_a", "mid_b", "small"]);
        assert_eq!(res["small"].clone().unwrap(), 1);
        assert_eq!(res["big"].clone().unwrap(), 3);
        assert_eq!(res["mid_a"].clone().unwrap(), 2);
        assert_eq!(res["mid_b"].clone().unwrap(), 22);
    }

    #[test]
    fn task_logs_and_failures_are_isolated() {
        let order = Arc::new(Mutex::new(Vec::<(String, Option<String>)>::new()));
        let success_count = Arc::new(AtomicUsize::new(0));
        let tasks: Vec<Task<'static, usize, usize>> = vec![
            Task::new(0, 1.0, |log| {
                log("开始", Some("info"));
                Ok(7)
            }),
            Task::new(1, 1.0, |_| Err(TaskFailure::new("boom", "详情"))),
            Task::new(2, 1.0, |_| panic!("炸了")),
        ];
        let order2 = order.clone();
        let success2 = success_count.clone();
        let mut done_cb = |k: &usize, r: &Result<usize, TaskFailure>| {
            if k == &0 && r.is_ok() {
                success2.fetch_add(1, Ordering::SeqCst);
            }
        };
        let res = run(
            tasks,
            2,
            |k, msg, tag| {
                order2
                    .lock()
                    .unwrap()
                    .push((format!("{k}:{msg}"), tag.map(str::to_string)));
            },
            None,
            Some(&mut done_cb),
            None,
        );
        assert_eq!(success_count.load(Ordering::SeqCst), 1);
        assert_eq!(res[&0].clone().unwrap(), 7);
        assert_eq!(res[&1].clone().unwrap_err().summary, "boom");
        assert!(res.get(&2).unwrap().is_err());
        assert_eq!(
            order.lock().unwrap().as_slice(),
            [("0:开始".to_string(), Some("info".to_string()))]
        );
    }

    #[test]
    fn should_stop_prevents_new_tasks() {
        let calls = AtomicUsize::new(0);
        let should = || calls.fetch_add(1, Ordering::SeqCst) >= 2;
        let tasks: Vec<Task<'static, usize, usize>> = (0..6)
            .map(|i| {
                Task::new(i, 1.0, move |_| {
                    std::thread::sleep(Duration::from_millis(20));
                    Ok(i)
                })
            })
            .collect();
        let res = run(tasks, 1, |_, _, _| {}, None, None, Some(&should));
        assert_eq!(res.len(), 2);
        assert!(!res.contains_key(&5));
    }
}

//! 转换日志的统一入口。
//!
//! Python 版各阶段都接收 `log(msg, tag=None)` 回调；Rust 版统一收进
//! [`Logger`]，调用方传入 [`Logger::none`] 即表示静默。tag 取值沿用
//! Python 版：`None`、`"info"`、`"ok"`、`"warn"`、`"err"`、`"head"`。

/// 转换日志回调。
pub type LogFn<'a> = dyn FnMut(&str, Option<&str>) + 'a;

/// 可选的日志接收器。
pub struct Logger<'a> {
    sink: Option<&'a mut LogFn<'a>>,
}

impl<'a> Logger<'a> {
    /// 不记录任何日志。
    pub fn none() -> Self {
        Logger { sink: None }
    }

    /// 包装一个 `log(msg, tag)` 风格的闭包。
    pub fn new(sink: &'a mut LogFn<'a>) -> Self {
        Logger { sink: Some(sink) }
    }

    /// 写一条日志；静默模式下为空操作。
    pub fn log(&mut self, msg: impl AsRef<str>, tag: Option<&str>) {
        if let Some(sink) = self.sink.as_deref_mut() {
            sink(msg.as_ref(), tag);
        }
    }

    /// 是否有接收器（可用来跳过昂贵的日志字符串构造）。
    pub fn enabled(&self) -> bool {
        self.sink.is_some()
    }
}

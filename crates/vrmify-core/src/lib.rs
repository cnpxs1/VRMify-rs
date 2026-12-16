//! 与界面无关的转换核心。
//!
//! 本 crate 不得依赖任何 UI、HTTP 服务或 Tauri。传输层（axum 服务、
//! Tauri command、CLI）都只是包在本 crate 外面的薄适配层。

pub mod humanoid;
pub mod logging;
pub mod mathutil;
pub mod skeleton;
pub mod vrm_ext;

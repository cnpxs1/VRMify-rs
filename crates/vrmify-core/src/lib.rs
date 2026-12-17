//! 与界面无关的转换核心。
//!
//! 本 crate 不得依赖任何 UI、HTTP 服务或 Tauri。传输层（axum 服务、
//! Tauri command、CLI）都只是包在本 crate 外面的薄适配层。

#![forbid(unsafe_code)]

pub mod autophys;
pub mod checks;
pub mod expressions;
pub mod fbx2pmx;
pub mod flat;
pub mod humanoid;
pub mod logging;
pub mod logtext;
pub mod materials;
pub mod mathutil;
pub mod mesh;
pub mod morphbake;
pub mod parallel;
pub mod pipeline;
pub mod pmx2vrm;
pub mod pmx_preview;
pub mod psk2pmx;
pub mod skeleton;
pub mod springbone;
pub mod springbone_v0;
pub mod uemodel2pmx;
pub mod vrm_edit;
pub mod vrm_ext;
pub mod xps2pmx;

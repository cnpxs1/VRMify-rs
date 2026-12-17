//! VRMify Rust 核心使用的文件格式读写。
//!
//! 本 crate 是 Python `formats/` 包的直接 Rust 移植。规范的内存模型是
//! [`model::Model`]，字段与 `formats.pmxio.read_pmx` 返回的 dict 一一对应。

#![forbid(unsafe_code)]

pub mod archive;
pub mod fbx_reader;
pub mod fbxout;
pub mod imgio;
pub mod longpath;
pub mod model;
pub mod pmxio;
pub mod pskio;
pub mod uemodelio;
pub mod unityasset;
pub mod unitypackage_unpack;
pub mod vrmio;
pub mod xpsio;

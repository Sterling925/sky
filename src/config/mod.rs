// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! Hardcoded rendering configuration.
//!
//! Adjust these constants and recompile to change resolution and image quality.
//! Raising [`WINDOW_WIDTH`]/[`WINDOW_HEIGHT`] gives more pixels (more detail on
//! distant items); raising [`MSAA_SAMPLES`] smooths geometry edges.

/// Initial window width in physical pixels (the render resolution).
pub(crate) const WINDOW_WIDTH: u32 = 1920;

/// Initial window height in physical pixels (the render resolution).
pub(crate) const WINDOW_HEIGHT: u32 = 1080;

/// Desired MSAA sample count (anti-aliasing quality).
///
/// Clamped down at runtime to the largest count the adapter supports for the
/// render format (see [`crate::gpu::supported_sample_count`]); 4 is always
/// available, higher values (e.g. 8) sharpen distant edges when supported.
pub(crate) const MSAA_SAMPLES: u32 = 8;

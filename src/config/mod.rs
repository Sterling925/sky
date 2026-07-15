// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! Hardcoded rendering configuration.
//!
//! Adjust these constants and recompile to change resolution, image quality,
//! and where the heads-up display sits. Raising
//! [`WINDOW_WIDTH`]/[`WINDOW_HEIGHT`] gives more pixels (more detail on distant
//! items); raising [`MSAA_SAMPLES`] smooths geometry edges; [`HUD_CORNERS`]
//! moves the panels. Whether a panel is drawn at all is not a constant here -
//! it is the caller's per-craft [`CraftFlags::hud`](crate::CraftFlags::hud).

use crate::hud::HudCorner;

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

/// Which corner of the window each craft's HUD panel is anchored to, indexed
/// `[craft A, craft B]`.
///
/// This is only where a panel sits, not whether it is drawn: a craft gets a
/// panel when its [`CraftFlags::hud`](crate::CraftFlags::hud) flag is set, which
/// the caller chooses per craft and may change per frame.
///
/// Each panel reports its own craft (see [`crate::hud`]), which is why the
/// corner is chosen per craft rather than once. A panel scales with the window
/// height, so it keeps its proportions at any resolution - but that also means
/// two panels drift together as a window narrows rather than staying put: the
/// pair below overlaps in a window narrower than about 0.76:1, and any top
/// corner paired with a bottom one overlaps at every size, the panel being
/// taller than half the reference height.
pub(crate) const HUD_CORNERS: [HudCorner; 2] = [HudCorner::TopLeft, HudCorner::TopRight];

// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! The heads-up display: a fighter-jet style instrument panel, one per craft.
//!
//! Each panel shows a scrolling airspeed tape, a scrolling altitude tape, and a
//! pitch, roll, azimuth and range readout, drawn translucently over the scene in
//! its own craft's color - the color is what says which craft a panel reports,
//! since the layouts are identical. [`build_into`] lays every panel into one
//! vertex list, because they differ only in anchor, telemetry and ink: the
//! renderer uploads and draws the lot in one call.
//!
//! The whole panel is built from **line segments** - tape ticks, box outlines
//! and glyph strokes are all the same primitive. That is what makes the tapes
//! cheap to do properly: one [`clip_segment`] against the tape window clips
//! ticks and partially-visible glyph strokes alike, and one [`push_quad`] turns
//! every surviving segment into two triangles of stroke width.
//!
//! This module is pure math with no wgpu types - the renderer uploads the
//! [`HudVertex`] list it returns - so it unit-tests without a GPU.
//!
//! ## Coordinates
//!
//! [`build_into`] lays each panel out in **panel-local pixels** at the reference
//! window height ([`REF_HEIGHT`]), y-down, with `(0,0)` at the panel's top left
//! corner. Only at the end is each segment scaled to the real window, offset to
//! its own anchor corner, and converted to normalized device coordinates.
//! Working in pixels is what keeps the HUD from stretching with the aspect
//! ratio, and the clipper needs pixel rects anyway.
//!
//! The panels are stateless: every tape position derives purely from the current
//! value, so a dropped frame cannot make it drift. All smoothing lives in the
//! craft's airspeed estimate (see `shared.rs`).

mod font;

#[cfg(test)]
mod test;

/// A line segment `[x0, y0, x1, y1]`.
pub(crate) type Seg = [f32; 4];

/// An axis-aligned rectangle `[x0, y0, x1, y1]`, with `x0 <= x1`, `y0 <= y1`.
type Rect = [f32; 4];

/// Window height the panel's pixel dimensions are authored against; the panel
/// scales linearly with the real window's height.
const REF_HEIGHT: f32 = 1080.0;
/// Gap between the panel and the window edges it is anchored to.
const MARGIN_PX: f32 = 30.0;
const PANEL_W: f32 = 380.0;
const PANEL_H: f32 = 528.0;
/// Stroke thickness; every segment expands to a quad this wide.
const STROKE_PX: f32 = 2.0;

/// How opaque the HUD's strokes are (0 = invisible, 1 = solid).
///
/// 0.85 is chosen deliberately: overlapping strokes (every glyph joint) blend
/// twice, and at 0.85 the doubled value reads as a subtle phosphor bloom rather
/// than the obvious bright seams a lower opacity would give.
const HUD_OPACITY: f32 = 0.85;

const TAPE_W: f32 = 112.0;
const TAPE_H: f32 = 360.0;
/// Y of the tape's center line, where the caret sits and the current value reads.
const TAPE_CY: f32 = TAPE_H * 0.5;
const TICK_MINOR: f32 = 12.0;
const TICK_MAJOR: f32 = 24.0;
const TAPE_FONT: f32 = 18.0;
/// Gap between a major tick and the tick label outboard of it.
const LABEL_GAP: f32 = 6.0;
/// Gap between the panel's outer edge and the labels that right-align to it.
const LABEL_INSET: f32 = 6.0;
/// Most ticks generated for one tape; a backstop against a pathological value.
const MAX_TICKS: i64 = 64;

const CARET_H: f32 = 36.0;
/// How far the caret box protrudes past the tape's inner edge, into the gap.
const CARET_OVERHANG: f32 = 20.0;
const CARET_FONT: f32 = 24.0;
const CARET_Y0: f32 = TAPE_CY - CARET_H * 0.5;
const CARET_Y1: f32 = TAPE_CY + CARET_H * 0.5;
/// Clearance kept between the caret box and the clipped tape windows, so ticks
/// never run underneath the readout.
const CARET_CLEAR: f32 = 4.0;

const UNIT_FONT: f32 = 18.0;
const UNIT_Y: f32 = 372.0;
const TEXT_FONT: f32 = 20.0;
/// Baselines of the pitch, roll, azimuth and range lines beneath the tapes.
const TEXT_Y0: f32 = 412.0;
const TEXT_Y1: f32 = 444.0;
const TEXT_Y2: f32 = 476.0;
const TEXT_Y3: f32 = 508.0;

/// Both tapes deliberately land on the same rhythm - a tick every 30 px and a
/// label every 60 px - so they read as one instrument rather than two scales.
const SPEED_PX_PER_KPH: f32 = 3.0;
const SPEED_MINOR_KPH: f64 = 10.0;
const ALT_PX_PER_M: f32 = 1.2;
const ALT_MINOR_M: f64 = 25.0;
/// Minor ticks per labelled tick, on both tapes.
const LABEL_EVERY: i64 = 2;

/// The text lines' labels, padded so the values line up in one column, which
/// the font's fixed advance then keeps aligned. A signed value spends a column
/// on its sign, so an angle's label is one shorter than an unsigned value's:
/// it is the digits, not the signs, that must share the column.
const LABEL_PITCH: &str = "PITCH ";
const LABEL_ROLL: &str = "ROLL  ";
const LABEL_AZ: &str = "AZ     ";
const LABEL_RANGE: &str = "RANGE  ";

/// What one HUD panel displays. Angles in degrees, altitude and range in
/// meters, speed in kph.
///
/// Non-finite fields are rendered as `---` with a blank tape rather than
/// panicking or drawing garbage, as is a range with no lock behind it.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Telemetry {
    /// Altitude above the ground plane, meters.
    pub altitude_m: f64,
    /// Pitch, degrees above level.
    pub pitch_deg: f64,
    /// Roll, degrees, right-wing-down positive.
    pub roll_deg: f64,
    /// Azimuth, degrees clockwise from true north. Wrapped into [0, 360) for
    /// display, so any multiple of a full turn reads the same.
    pub azimuth_deg: f64,
    /// Airspeed, kilometers per hour.
    pub speed_kph: f64,
    /// Distance to the target, meters, or `None` when this craft has no lock -
    /// the lock is what makes the other craft a target. Reads `---` either way.
    pub range_m: Option<f64>,
}

/// Which corner of the window a HUD panel is anchored to.
///
/// Selected per craft by [`crate::config::HUD_CORNERS`], so outside of tests
/// only the variants that constant names are ever constructed - the rest exist
/// to be chosen there.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HudCorner {
    TopRight,
    TopLeft,
    BottomLeft,
    BottomRight,
}

/// One HUD vertex, laid out exactly as the per-vertex data `vs_hud` consumes
/// (a Float32x2 position and a Float32x4 color).
///
/// Positions are already in normalized device coordinates, so the HUD pipeline
/// needs no uniforms at all.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct HudVertex {
    /// Normalized device coordinates: x right, y **up**, both in [-1, 1].
    pub pos: [f32; 2],
    /// Linear RGB (xyz) and opacity (w).
    pub color: [f32; 4],
}

/// One craft's HUD panel: where it sits, what it reads, and what ink it is
/// drawn in.
///
/// These three are everything that distinguishes one craft's panel from
/// another's. The layout is deliberately identical rather than mirrored, so the
/// two read as one instrument seen twice rather than as two instruments.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Panel {
    pub corner: HudCorner,
    pub telemetry: Telemetry,
    /// The stroke color in **linear** RGB (the render target is sRGB and the
    /// hardware encodes the fragment output, so an sRGB triple here would come
    /// out wrong). It is the reported craft's own color, which is what says
    /// which craft the panel describes.
    pub color: [f32; 3],
}

/// Builds one frame's HUD - every panel in `panels` - into `out`, replacing its
/// contents.
///
/// `size` is the target in physical pixels. Replacing rather than appending is
/// what lets the panel count vary from frame to frame without the buffer
/// growing; `out` is a caller-owned scratch buffer so a per-frame allocation is
/// avoided. Every panel lands in the same vertex list because the panels share
/// everything that would otherwise separate them - one pipeline, no uniforms,
/// ink carried per vertex - so the caller draws them all in one call. The
/// vertices are a plain triangle list.
pub(crate) fn build_into(
    out: &mut Vec<HudVertex>,
    size: (u32, u32),
    panels: impl IntoIterator<Item = Panel>,
) {
    out.clear();
    if size.0 == 0 || size.1 == 0 {
        return;
    }
    let scale = size.1 as f32 / REF_HEIGHT;
    // Never let the strokes thin out to nothing on a small target: below about
    // one pixel, antialiasing renders them too faint to see.
    let half_stroke = (STROKE_PX * scale).max(1.0) * 0.5;

    // One segment buffer for the whole frame: the panels are laid out one after
    // another, so they can share it rather than allocate one apiece.
    let mut segs: Vec<Seg> = Vec::new();
    for panel in panels {
        segs.clear();
        build_panel(&mut segs, &panel.telemetry);
        let (ox, oy) = panel_origin(size, panel.corner, scale);
        let rgba = [panel.color[0], panel.color[1], panel.color[2], HUD_OPACITY];
        for seg in &segs {
            let screen = [
                ox + seg[0] * scale,
                oy + seg[1] * scale,
                ox + seg[2] * scale,
                oy + seg[3] * scale,
            ];
            push_quad(out, screen, half_stroke, size, rgba);
        }
    }
}

/// Top-left corner of the panel in window pixels, for the given anchor.
fn panel_origin(size: (u32, u32), corner: HudCorner, scale: f32) -> (f32, f32) {
    let (sw, sh) = (size.0 as f32, size.1 as f32);
    let margin = MARGIN_PX * scale;
    let x = match corner {
        HudCorner::TopLeft | HudCorner::BottomLeft => margin,
        HudCorner::TopRight | HudCorner::BottomRight => sw - margin - PANEL_W * scale,
    };
    let y = match corner {
        HudCorner::TopLeft | HudCorner::TopRight => margin,
        HudCorner::BottomLeft | HudCorner::BottomRight => sh - margin - PANEL_H * scale,
    };
    (x, y)
}

/// One vertical scrolling tape's fixed geometry. The speed tape sits on the
/// left with its ticks growing right (toward the gap); the altitude tape
/// mirrors it.
struct Tape {
    /// Strip extents.
    x0: f32,
    x1: f32,
    /// Edge the ticks are anchored to, and the direction they grow in (+/-1).
    inner_x: f32,
    tick_dir: f32,
    /// The label column: both the scrolling tick labels and the caret's readout
    /// are right-aligned to end here, so the current value reads as one column
    /// with the values scrolling above and below it.
    label_right_x: f32,
    caret_x0: f32,
    caret_x1: f32,
    px_per_unit: f32,
    /// Value step between minor ticks.
    minor: f64,
}

const SPEED_TAPE: Tape = Tape {
    x0: 0.0,
    x1: TAPE_W,
    inner_x: TAPE_W,
    tick_dir: -1.0,
    label_right_x: TAPE_W - TICK_MAJOR - LABEL_GAP,
    caret_x0: 0.0,
    caret_x1: TAPE_W + CARET_OVERHANG,
    px_per_unit: SPEED_PX_PER_KPH,
    minor: SPEED_MINOR_KPH,
};

const ALT_TAPE: Tape = Tape {
    x0: PANEL_W - TAPE_W,
    x1: PANEL_W,
    inner_x: PANEL_W - TAPE_W,
    tick_dir: 1.0,
    label_right_x: PANEL_W - LABEL_INSET,
    caret_x0: PANEL_W - TAPE_W - CARET_OVERHANG,
    caret_x1: PANEL_W,
    px_per_unit: ALT_PX_PER_M,
    minor: ALT_MINOR_M,
};

// Layout invariants. These constants exist to be adjusted, so a bad edit should
// fail to compile rather than quietly render a broken panel.
const _: () = assert!(
    SPEED_TAPE.caret_x1 < ALT_TAPE.caret_x0,
    "the two tape carets overlap in the gap"
);
const _: () = assert!(
    TEXT_Y3 + TEXT_FONT <= PANEL_H,
    "the text lines fall outside the panel"
);
const _: () = assert!(
    ALT_TAPE.label_right_x < ALT_TAPE.x1,
    "the altitude labels collide with their tape frame"
);
const _: () = assert!(
    SPEED_TAPE.label_right_x + TICK_MAJOR <= SPEED_TAPE.inner_x,
    "the speed labels collide with their ticks"
);
const _: () = assert!(
    CARET_Y0 - CARET_CLEAR > 0.0 && CARET_Y1 + CARET_CLEAR < TAPE_H,
    "the caret leaves no tape window to scroll in"
);
const _: () = assert!(
    HUD_OPACITY > 0.0 && HUD_OPACITY < 1.0,
    "the HUD must be translucent"
);
const _: () = assert!(
    LABEL_PITCH.len() + 1 == LABEL_AZ.len()
        && LABEL_ROLL.len() + 1 == LABEL_AZ.len()
        && LABEL_RANGE.len() == LABEL_AZ.len(),
    "the text lines' value columns do not line up"
);

/// Lays the whole panel out in panel-local pixels.
fn build_panel(out: &mut Vec<Seg>, t: &Telemetry) {
    tape(out, &SPEED_TAPE, t.speed_kph);
    tape(out, &ALT_TAPE, t.altitude_m);

    font::push_text(out, "KPH", 0.0, UNIT_Y, UNIT_FONT);
    push_text_right(out, "M", PANEL_W - LABEL_INSET, UNIT_Y, UNIT_FONT);

    let pitch = format!("{LABEL_PITCH}{}", fmt_angle(t.pitch_deg));
    let roll = format!("{LABEL_ROLL}{}", fmt_angle(t.roll_deg));
    let azimuth = format!("{LABEL_AZ}{}", fmt_azimuth(t.azimuth_deg));
    let range = format!("{LABEL_RANGE}{}", fmt_range(t.range_m));
    font::push_text(out, &pitch, 0.0, TEXT_Y0, TEXT_FONT);
    font::push_text(out, &roll, 0.0, TEXT_Y1, TEXT_FONT);
    font::push_text(out, &azimuth, 0.0, TEXT_Y2, TEXT_FONT);
    font::push_text(out, &range, 0.0, TEXT_Y3, TEXT_FONT);
}

/// Draws one tape: the strip outline, the scrolling ticks and labels clipped to
/// the strip, then the caret box and current-value readout on top.
fn tape(out: &mut Vec<Seg>, tp: &Tape, value: f64) {
    push_rect(out, tp.x0, 0.0, tp.x1, TAPE_H);

    // The strip is clipped as two windows, above and below the caret, so ticks
    // never run under the readout. Everything scrolling gets clipped; the frame
    // and the caret do not.
    let windows = [
        [tp.x0, 0.0, tp.x1, CARET_Y0 - CARET_CLEAR],
        [tp.x0, CARET_Y1 + CARET_CLEAR, tp.x1, TAPE_H],
    ];
    let mut ticks: Vec<Seg> = Vec::new();
    push_ticks(&mut ticks, tp, value);
    for seg in &ticks {
        for window in windows {
            if let Some(clipped) = clip_segment(*seg, window) {
                out.push(clipped);
            }
        }
    }

    push_rect(out, tp.caret_x0, CARET_Y0, tp.caret_x1, CARET_Y1);
    push_text_right(
        out,
        &fmt_int(value),
        tp.label_right_x,
        TAPE_CY - CARET_FONT * 0.5,
        CARET_FONT,
    );
}

/// Emits the tick marks and their labels for the value window currently visible
/// on `tp`, unclipped. Nothing is emitted for a non-finite value.
fn push_ticks(out: &mut Vec<Seg>, tp: &Tape, value: f64) {
    if !value.is_finite() {
        return;
    }
    let half = (TAPE_H * 0.5 / tp.px_per_unit) as f64;
    // Step in whole ticks rather than accumulating floats. A huge value
    // saturates these casts rather than wrapping, which yields an empty or
    // one-element range - the ticks then land off the strip and clip away.
    let i0 = ((value - half) / tp.minor).ceil() as i64;
    let i1 = (((value + half) / tp.minor).floor() as i64).min(i0.saturating_add(MAX_TICKS));

    for i in i0..=i1 {
        let v = i as f64 * tp.minor;
        // Neither speed nor altitude goes negative (craft clamp to GROUND_Z),
        // so a tape centered near zero must not invent ticks below it.
        if v < 0.0 {
            continue;
        }
        let y = TAPE_CY - (v - value) as f32 * tp.px_per_unit;
        let major = i.rem_euclid(LABEL_EVERY) == 0;
        let len = if major { TICK_MAJOR } else { TICK_MINOR };
        out.push([tp.inner_x, y, tp.inner_x + tp.tick_dir * len, y]);
        // A label passing the caret is dropped rather than left to be sliced by
        // the tape window: the caret's readout already shows that value, and
        // half a number beside the box duplicating it is unreadable noise. The
        // gap this leaves in the column is what the caret box occupies - the
        // same hand-off a real tape instrument makes. Labels scrolling off the
        // tape's outer edges still clip gradually, which reads as intended.
        let (top, bottom) = (y - TAPE_FONT * 0.5, y + TAPE_FONT * 0.5);
        let behind_caret = bottom > CARET_Y0 - CARET_CLEAR && top < CARET_Y1 + CARET_CLEAR;
        if major && !behind_caret {
            push_text_right(out, &fmt_int(v), tp.label_right_x, top, TAPE_FONT);
        }
    }
}

/// Clips a segment to a rectangle with the Liang-Barsky algorithm, returning
/// `None` when it falls entirely outside.
///
/// The `p == 0` case (a segment parallel to an edge) is the common path here,
/// not an edge case: every tick and most glyph strokes are axis-aligned.
/// A segment that merely grazes an edge clips to zero length; callers must
/// tolerate that (see [`push_quad`]).
fn clip_segment(seg: Seg, rect: Rect) -> Option<Seg> {
    let (dx, dy) = (seg[2] - seg[0], seg[3] - seg[1]);
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for (p, q) in [
        (-dx, seg[0] - rect[0]),
        (dx, rect[2] - seg[0]),
        (-dy, seg[1] - rect[1]),
        (dy, rect[3] - seg[1]),
    ] {
        if p == 0.0 {
            // Parallel to this edge: keep it only if it starts inside.
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                t0 = t0.max(r);
            } else {
                if r < t0 {
                    return None;
                }
                t1 = t1.min(r);
            }
        }
    }
    Some([
        seg[0] + t0 * dx,
        seg[1] + t0 * dy,
        seg[0] + t1 * dx,
        seg[1] + t1 * dy,
    ])
}

/// Expands a screen-space segment into two triangles of width `2 * half`, in
/// normalized device coordinates.
///
/// Caps are butt (the ends are not extended), which confines the overlap at a
/// glyph joint to a single stroke-sized square. Degenerate segments are
/// skipped: normalizing a zero-length one would produce NaN vertices, and the
/// clipper emits zero-length segments routinely wherever an axis-aligned tick
/// grazes a window edge.
fn push_quad(out: &mut Vec<HudVertex>, seg: Seg, half: f32, size: (u32, u32), color: [f32; 4]) {
    let (dx, dy) = (seg[2] - seg[0], seg[3] - seg[1]);
    let len = (dx * dx + dy * dy).sqrt();
    if !len.is_finite() || len <= 1e-6 {
        return;
    }
    let (nx, ny) = (-dy / len * half, dx / len * half);
    let corners = [
        [seg[0] + nx, seg[1] + ny],
        [seg[2] + nx, seg[3] + ny],
        [seg[2] - nx, seg[3] - ny],
        [seg[0] - nx, seg[1] - ny],
    ];
    let (sw, sh) = (size.0 as f32, size.1 as f32);
    let ndc = |p: [f32; 2]| [p[0] / sw * 2.0 - 1.0, 1.0 - p[1] / sh * 2.0];
    for i in [0, 1, 2, 0, 2, 3] {
        out.push(HudVertex {
            pos: ndc(corners[i]),
            color,
        });
    }
}

/// Appends the four sides of a rectangle.
fn push_rect(out: &mut Vec<Seg>, x0: f32, y0: f32, x1: f32, y1: f32) {
    out.push([x0, y0, x1, y0]);
    out.push([x1, y0, x1, y1]);
    out.push([x1, y1, x0, y1]);
    out.push([x0, y1, x0, y0]);
}

/// Appends `text` right-aligned to end at `right_x`.
fn push_text_right(out: &mut Vec<Seg>, text: &str, right_x: f32, y: f32, size: f32) {
    let width = font::text_width(text.chars().count(), size);
    font::push_text(out, text, right_x - width, y, size);
}

/// Formats a value as a whole number, or `---` if it is not finite.
fn fmt_int(v: f64) -> String {
    if !v.is_finite() {
        return "---".to_string();
    }
    format!("{}", v.round() as i64)
}

/// Formats a range in whole meters, or `---` when there is none to report.
///
/// Both reasons for `---` read the same on the panel deliberately: with no lock
/// there is no target to range to, and a range that overflowed to infinity is
/// not a range either. `fmt_int` saturates an absurd value at `i64::MAX` rather
/// than wrapping, so the worst case is a too-wide number, never a wrong one.
fn fmt_range(v: Option<f64>) -> String {
    match v {
        Some(v) => fmt_int(v),
        None => "---".to_string(),
    }
}

/// Formats an angle with a sign and one decimal, or `---` if it is not finite.
fn fmt_angle(v: f64) -> String {
    if !v.is_finite() {
        return "---".to_string();
    }
    // Without this, a value that rounds to zero from below prints as "-0.0".
    let v = if v.abs() < 0.05 { 0.0 } else { v };
    format!("{v:+.1}")
}

/// Formats a compass heading as three zero-padded whole degrees, or `---` if it
/// is not finite.
///
/// The value is wrapped into [0, 360), so a craft that has turned through
/// several full circles still reads as a heading.
fn fmt_azimuth(v: f64) -> String {
    if !v.is_finite() {
        return "---".to_string();
    }
    // Round first, then wrap again: 359.7 wraps to 359.7 but rounds to 360,
    // which must read as 000 rather than overflowing to four digits.
    let deg = (v.rem_euclid(360.0).round() as i64).rem_euclid(360);
    format!("{deg:03}")
}

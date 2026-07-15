// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! A 16-segment stroke font for the HUD.
//!
//! Glyphs are the classic avionics 16-segment cell: four horizontal bars (two
//! per side, top and bottom), four half-height verticals on the left and right
//! edges, two middle bars, two center verticals, and four diagonals - plus a
//! seventeenth "dot" segment for `.`. Each glyph is one `u32` bitmask selecting
//! which of those 17 segments light up, so the whole font is a small table
//! rather than hand-authored polylines.
//!
//! Two properties matter for the HUD:
//!
//! - **Monospace by construction.** Every glyph occupies the same [`ADVANCE`],
//!   so a tape label does not shift horizontally as its digits change.
//! - **Everything is a line segment.** Glyph strokes are the same primitive as
//!   the tape ticks, so the HUD's clipper and quad expander handle both.
//!
//! Glyph space is y-down to match the HUD's pixel layout: `(0,0)` is the top
//! left of the cell and `(`[`GLYPH_W`]`, 1.0)` the bottom right. There is no
//! lowercase, so there are no descenders and the cap box is the em box.

use super::Seg;

#[cfg(test)]
mod test;

/// Width of a glyph's ink box, in em units (the em is the cap height).
pub(crate) const GLYPH_W: f32 = 0.62;
/// Horizontal distance from one glyph's origin to the next, in em units:
/// [`GLYPH_W`] plus tracking.
pub(crate) const ADVANCE: f32 = 0.78;

// Segment bits. The names follow the usual 16-segment lettering: A/D are the
// split top and bottom bars, B/C and F/E the right and left verticals, G the
// split middle bar, H/J/K/M the diagonals, and I/L the center verticals.
const A1: u32 = 1 << 0;
const A2: u32 = 1 << 1;
const B: u32 = 1 << 2;
const C: u32 = 1 << 3;
const D2: u32 = 1 << 4;
const D1: u32 = 1 << 5;
const E: u32 = 1 << 6;
const F: u32 = 1 << 7;
const G1: u32 = 1 << 8;
const G2: u32 = 1 << 9;
const H: u32 = 1 << 10;
const I: u32 = 1 << 11;
const J: u32 = 1 << 12;
const K: u32 = 1 << 13;
const L: u32 = 1 << 14;
const M: u32 = 1 << 15;
const DOT: u32 = 1 << 16;

/// Total segments, and so the length of [`SEG`].
const SEG_COUNT: usize = 17;

// Tracking must leave a gap, or adjacent glyphs run together.
const _: () = assert!(GLYPH_W < ADVANCE, "glyphs would touch");

// The nine points every segment runs between: the glyph box's left, center and
// right, by its top, middle and bottom. Y is down, so YT is the cap line and YB
// the baseline.
const XL: f32 = 0.0;
const XC: f32 = GLYPH_W * 0.5;
const XR: f32 = GLYPH_W;
const YT: f32 = 0.0;
const YM: f32 = 0.5;
const YB: f32 = 1.0;
/// Half-length of the `.` stub.
const DOT_R: f32 = 0.05;

/// Endpoints `[x0, y0, x1, y1]` of each segment in glyph space, indexed by bit
/// position (so `SEG[3]` is the segment selected by `1 << 3`).
const SEG: [Seg; SEG_COUNT] = [
    [XL, YT, XC, YT],                 // A1 top left bar
    [XC, YT, XR, YT],                 // A2 top right bar
    [XR, YT, XR, YM],                 // B  upper right vertical
    [XR, YM, XR, YB],                 // C  lower right vertical
    [XC, YB, XR, YB],                 // D2 bottom right bar
    [XL, YB, XC, YB],                 // D1 bottom left bar
    [XL, YM, XL, YB],                 // E  lower left vertical
    [XL, YT, XL, YM],                 // F  upper left vertical
    [XL, YM, XC, YM],                 // G1 middle left bar
    [XC, YM, XR, YM],                 // G2 middle right bar
    [XL, YT, XC, YM],                 // H  upper left diagonal
    [XC, YT, XC, YM],                 // I  upper center vertical
    [XR, YT, XC, YM],                 // J  upper right diagonal
    [XC, YM, XL, YB],                 // K  lower left diagonal
    [XC, YM, XC, YB],                 // L  lower center vertical
    [XC, YM, XR, YB],                 // M  lower right diagonal
    [XC - DOT_R, YB, XC + DOT_R, YB], // DOT a stub on the baseline, for `.`
];

/// Which segments each glyph lights up.
///
/// `V` and `W` are approximations: a true `V` needs a diagonal reaching the
/// bottom center of the cell, which the 16-segment layout has no segment for.
/// Neither appears in any HUD label. `1` is drawn on the center verticals so it
/// sits centered in its cell, which keeps right-aligned tape numbers even.
const GLYPHS: [(char, u32); 40] = [
    ('0', A1 | A2 | B | C | D1 | D2 | E | F | J | K),
    ('1', I | L),
    ('2', A1 | A2 | B | G1 | G2 | E | D1 | D2),
    ('3', A1 | A2 | B | G2 | C | D1 | D2),
    ('4', F | G1 | G2 | B | C),
    ('5', A1 | A2 | F | G1 | G2 | C | D1 | D2),
    ('6', A1 | A2 | F | E | G1 | G2 | C | D1 | D2),
    ('7', A1 | A2 | B | C),
    ('8', A1 | A2 | B | C | D1 | D2 | E | F | G1 | G2),
    ('9', A1 | A2 | B | C | F | G1 | G2 | D1 | D2),
    ('A', A1 | A2 | B | C | E | F | G1 | G2),
    ('B', A1 | A2 | B | C | D1 | D2 | G2 | I | L),
    ('C', A1 | A2 | E | F | D1 | D2),
    ('D', A1 | A2 | B | C | D1 | D2 | I | L),
    ('E', A1 | A2 | E | F | G1 | G2 | D1 | D2),
    ('F', A1 | A2 | E | F | G1),
    ('G', A1 | A2 | C | E | F | G2 | D1 | D2),
    ('H', B | C | E | F | G1 | G2),
    ('I', A1 | A2 | I | L | D1 | D2),
    ('J', B | C | D1 | D2 | E),
    ('K', E | F | G1 | J | M),
    ('L', E | F | D1 | D2),
    ('M', B | C | E | F | H | J),
    ('N', B | C | E | F | H | M),
    ('O', A1 | A2 | B | C | D1 | D2 | E | F),
    ('P', A1 | A2 | B | E | F | G1 | G2),
    ('Q', A1 | A2 | B | C | D1 | D2 | E | F | M),
    ('R', A1 | A2 | B | E | F | G1 | G2 | M),
    ('S', A1 | A2 | F | G1 | G2 | C | D1 | D2),
    ('T', A1 | A2 | I | L),
    ('U', B | C | D1 | D2 | E | F),
    ('V', H | J),
    ('W', B | C | E | F | H | J),
    ('X', H | J | K | M),
    ('Y', H | J | L),
    ('Z', A1 | A2 | J | K | D1 | D2),
    ('.', DOT),
    ('-', G1 | G2),
    ('+', G1 | G2 | I | L),
    (' ', 0),
];

/// The segment mask for `ch`, upcased.
///
/// Unknown characters yield an empty mask (drawing nothing) rather than
/// panicking: telemetry formatting can produce text this font has no glyphs
/// for, e.g. `format!("{:.1}", f64::NAN)` yields `"NaN"`.
pub(crate) fn mask(ch: char) -> u32 {
    let ch = ch.to_ascii_uppercase();
    GLYPHS
        .iter()
        .find_map(|(c, m)| (*c == ch).then_some(*m))
        .unwrap_or(0)
}

/// Appends the segments of one glyph, scaled to `size` (the em height, in the
/// caller's units) with the glyph box's top left corner at `(x, y)`.
pub(crate) fn push_glyph(out: &mut Vec<Seg>, ch: char, x: f32, y: f32, size: f32) {
    let bits = mask(ch);
    for (i, seg) in SEG.iter().enumerate() {
        if bits & (1 << i) != 0 {
            out.push([
                x + seg[0] * size,
                y + seg[1] * size,
                x + seg[2] * size,
                y + seg[3] * size,
            ]);
        }
    }
}

/// Appends the segments of `text`, laid out left to right from `(x, y)` (the
/// top left of the first glyph's box) at an em height of `size`.
pub(crate) fn push_text(out: &mut Vec<Seg>, text: &str, x: f32, y: f32, size: f32) {
    for (i, ch) in text.chars().enumerate() {
        push_glyph(out, ch, x + i as f32 * ADVANCE * size, y, size);
    }
}

/// Width of `n` glyphs at em height `size`, measured origin to origin.
///
/// This is the advance width, so it includes the tracking after the last glyph;
/// it is what to use for right-aligning a run of text.
pub(crate) fn text_width(n: usize, size: f32) -> f32 {
    n as f32 * ADVANCE * size
}

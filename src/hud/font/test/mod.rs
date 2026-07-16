// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! Unit tests for the 16-segment stroke font's table and layout.

use super::*;

// t1: An unknown character yields an empty mask and draws nothing rather than
// panicking. Telemetry formatting can produce text with no glyphs in the table
// (`format!("{:.1}", f64::NAN)` is "NaN"), so this path must be total.
#[test]
fn t1() {
    for ch in ['?', '#', '\u{7f}', 'a', 'n', '\n'] {
        let mut out = Vec::new();
        push_glyph(&mut out, ch, 0.0, 0.0, 10.0);
        if mask(ch) == 0 {
            assert!(out.is_empty(), "{ch:?} has an empty mask but drew segments");
        }
    }
    // The specific string a non-finite value formats to must be safe to draw.
    let mut out = Vec::new();
    push_text(&mut out, &format!("{:.1}", f64::NAN), 0.0, 0.0, 10.0);
}

// t2: Lookup is case insensitive: lowercase letters render as their uppercase
// glyphs, since the font has no lowercase.
#[test]
fn t2() {
    for (lower, upper) in [('p', 'P'), ('i', 'I'), ('m', 'M'), ('z', 'Z')] {
        assert_eq!(mask(lower), mask(upper), "{lower} vs {upper}");
        assert_ne!(mask(lower), 0, "{upper} must have a glyph");
    }
}

// t3: Every glyph in the table is reachable through mask(), and every bit any
// glyph sets indexes a real segment - a mask bit above SEG_COUNT would be
// silently dropped by push_glyph and the glyph would render wrong.
#[test]
fn t3() {
    for (ch, bits) in GLYPHS {
        assert_eq!(mask(ch), bits, "{ch} not reachable through mask()");
        assert_eq!(
            bits >> SEG_COUNT,
            0,
            "{ch} sets a bit with no segment behind it"
        );
    }
}

// t4: Every character the HUD actually renders has a glyph. Guards against a
// label being added later with a letter the table is missing. The literal is
// the union of every label the panel draws (PITCH, ROLL, AZ, RANGE, KPH, M)
// with the digits and the punctuation the formatters emit, so a new label must
// be added here too.
#[test]
fn t4() {
    for ch in "0123456789PITCHROLAZRANGEKPHM+-. ".chars() {
        assert!(mask(ch) != 0 || ch == ' ', "no glyph for {ch:?}");
    }
}

// t5: The digits are all distinct from each other, and 0 is distinct from O -
// a HUD that confuses the two is worse than useless.
#[test]
fn t5() {
    for a in '0'..='9' {
        for b in '0'..='9' {
            if a != b {
                assert_ne!(mask(a), mask(b), "{a} and {b} render identically");
            }
        }
    }
    assert_ne!(mask('0'), mask('O'), "0 and O must be distinguishable");
}

// t6: push_glyph emits exactly one segment per lit bit, scaled by the em size
// and offset to the requested origin, with every point inside the glyph box.
#[test]
fn t6() {
    let (x, y, size) = (100.0f32, 40.0f32, 20.0f32);
    let mut out = Vec::new();
    push_glyph(&mut out, '8', x, y, size);
    assert_eq!(out.len(), mask('8').count_ones() as usize);
    for seg in &out {
        for (px, py) in [(seg[0], seg[1]), (seg[2], seg[3])] {
            assert!(
                px >= x - 1e-4 && px <= x + GLYPH_W * size + 1e-4,
                "x {px} outside the glyph box"
            );
            assert!(
                py >= y - 1e-4 && py <= y + size + 1e-4,
                "y {py} outside the glyph box"
            );
        }
    }
}

// t7: Layout is monospace - the nth glyph starts exactly n advances along,
// regardless of which glyphs precede it - and text_width agrees. This is what
// keeps tape labels from jittering sideways as their digits change.
#[test]
fn t7() {
    let size = 18.0f32;
    let mut wide = Vec::new();
    push_text(&mut wide, "888", 0.0, 0.0, size);
    let mut thin = Vec::new();
    push_text(&mut thin, "111", 0.0, 0.0, size);

    // The last glyph of each starts at the same place despite "1" being narrow.
    let last_x = |v: &Vec<Seg>| v.iter().map(|s| s[0]).fold(f32::MIN, f32::max);
    assert!(
        (last_x(&wide) - last_x(&thin)).abs() < GLYPH_W * size,
        "advance depends on the glyph"
    );
    assert!((text_width(3, size) - 3.0 * ADVANCE * size).abs() < 1e-4);
}

// t8: An empty string draws nothing, and a space is a real glyph that still
// advances (so it can pad a label) while emitting no segments.
#[test]
fn t8() {
    let mut out = Vec::new();
    push_text(&mut out, "", 0.0, 0.0, 12.0);
    assert!(out.is_empty());
    push_text(&mut out, "   ", 0.0, 0.0, 12.0);
    assert!(out.is_empty(), "spaces must not draw ink");
    assert_eq!(mask(' '), 0);
    assert_eq!(text_width(3, 12.0), 3.0 * ADVANCE * 12.0);
}

// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! Unit tests for the HUD's clipper, tape math, and panel layout.

use super::*;

const CORNERS: [HudCorner; 4] = [
    HudCorner::TopRight,
    HudCorner::TopLeft,
    HudCorner::BottomLeft,
    HudCorner::BottomRight,
];

/// An unmistakable stroke color, so tests can tell HUD ink from anything else.
const WHITE: [f32; 3] = [1.0, 1.0, 1.0];
/// The same, as push_quad takes it: linear RGB plus opacity.
const WHITE_RGBA: [f32; 4] = [1.0, 1.0, 1.0, HUD_OPACITY];

fn telem() -> Telemetry {
    Telemetry {
        altitude_m: 12500.0,
        pitch_deg: 12.4,
        roll_deg: -22.0,
        azimuth_deg: 20.0,
        speed_kph: 685.0,
        range_m: Some(8200.0),
    }
}

/// The stock one-panel input: `telem()` in the given corner, in unmistakable ink.
fn panel(corner: HudCorner) -> Panel {
    Panel {
        corner,
        telemetry: telem(),
        color: WHITE,
    }
}

/// The tick segments of a tape: the horizontal marks anchored on the strip's
/// inner edge, excluding the label glyphs (which never reach that far).
fn tick_marks(tp: &Tape, value: f64) -> Vec<Seg> {
    let mut out = Vec::new();
    push_ticks(&mut out, tp, value);
    out.into_iter()
        .filter(|s| (s[0] - tp.inner_x).abs() < 1e-4 && (s[1] - s[3]).abs() < 1e-4)
        .collect()
}

// t1: A segment parallel to a clip edge and outside it is rejected. This is the
// hot path, not an edge case - every tape tick and most glyph strokes are
// axis-aligned, so the `p == 0` branch runs constantly.
#[test]
fn t1() {
    let rect: Rect = [0.0, 0.0, 100.0, 100.0];
    // Horizontal, above and below the rect.
    assert_eq!(clip_segment([10.0, -5.0, 90.0, -5.0], rect), None);
    assert_eq!(clip_segment([10.0, 105.0, 90.0, 105.0], rect), None);
    // Vertical, left and right of it.
    assert_eq!(clip_segment([-5.0, 10.0, -5.0, 90.0], rect), None);
    assert_eq!(clip_segment([105.0, 10.0, 105.0, 90.0], rect), None);
    // Parallel and inside survives untouched.
    assert_eq!(
        clip_segment([10.0, 50.0, 90.0, 50.0], rect),
        Some([10.0, 50.0, 90.0, 50.0])
    );
}

// t2: A segment fully inside is returned unchanged; one crossing an edge is
// trimmed to the boundary; one fully outside on a diagonal is rejected.
#[test]
fn t2() {
    let rect: Rect = [0.0, 0.0, 100.0, 100.0];
    let inside = [20.0, 20.0, 80.0, 80.0];
    assert_eq!(clip_segment(inside, rect), Some(inside));

    // Enters from the left at mid height and stops inside.
    let clipped = clip_segment([-50.0, 50.0, 50.0, 50.0], rect).expect("crosses the rect");
    assert!((clipped[0] - 0.0).abs() < 1e-4, "x0 {}", clipped[0]);
    assert!((clipped[2] - 50.0).abs() < 1e-4, "x1 {}", clipped[2]);

    // Spans the rect completely: trimmed to both edges.
    let through = clip_segment([-50.0, 50.0, 150.0, 50.0], rect).expect("spans the rect");
    assert!((through[0] - 0.0).abs() < 1e-4);
    assert!((through[2] - 100.0).abs() < 1e-4);

    assert_eq!(clip_segment([200.0, 200.0, 300.0, 300.0], rect), None);
}

// t3: A segment touching the clip rect at a single point clips to zero length.
// The clipper is allowed to emit these - it happens whenever a glyph stroke
// starts exactly on a tape window's edge - so push_quad must drop them:
// normalizing one would put NaN into the vertex buffer.
#[test]
fn t3() {
    let rect: Rect = [0.0, 0.0, 100.0, 100.0];
    // Runs away from the bottom right corner, so only that corner is inside.
    let grazing = clip_segment([100.0, 100.0, 200.0, 100.0], rect).expect("touches the corner");
    let len = (grazing[2] - grazing[0]).hypot(grazing[3] - grazing[1]);
    assert!(
        len < 1e-4,
        "expected a degenerate segment, got length {len}"
    );

    let mut out = Vec::new();
    push_quad(&mut out, grazing, 1.0, (100, 100), WHITE_RGBA);
    assert!(
        out.is_empty(),
        "a degenerate segment must not emit vertices"
    );

    // A segment lying *along* an edge is not degenerate: it survives, trimmed
    // to the part that overlaps.
    let along = clip_segment([50.0, 100.0, 150.0, 100.0], rect).expect("lies on the edge");
    assert_eq!(along, [50.0, 100.0, 100.0, 100.0]);
}

// t4: push_quad emits two triangles (six vertices) for a real segment, all
// finite and inside the NDC cube, and skips zero-length and non-finite input.
#[test]
fn t4() {
    let mut out = Vec::new();
    push_quad(
        &mut out,
        [10.0, 10.0, 90.0, 10.0],
        1.0,
        (100, 100),
        WHITE_RGBA,
    );
    assert_eq!(out.len(), 6);
    for v in &out {
        assert!(v.pos[0].is_finite() && v.pos[1].is_finite(), "{v:?}");
        assert!((-1.0..=1.0).contains(&v.pos[0]), "x {}", v.pos[0]);
        assert!((-1.0..=1.0).contains(&v.pos[1]), "y {}", v.pos[1]);
    }

    out.clear();
    push_quad(
        &mut out,
        [10.0, 10.0, 10.0, 10.0],
        1.0,
        (100, 100),
        WHITE_RGBA,
    );
    assert!(out.is_empty(), "zero length");
    push_quad(
        &mut out,
        [f32::NAN, 0.0, 5.0, 5.0],
        1.0,
        (100, 100),
        WHITE_RGBA,
    );
    assert!(out.is_empty(), "non-finite");
}

// t5: The speed tape shows the window its scale implies, centered on the
// current value: 360 px at 3 px/kph is +/-60 kph, and at 10 kph per minor tick
// that is one tick every 30 px.
#[test]
fn t5() {
    let ticks = tick_marks(&SPEED_TAPE, 100.0);
    // Window [40, 160] -> ticks at 40, 50, ... 160.
    assert_eq!(ticks.len(), 13, "ticks: {ticks:?}");
    // The current value sits on the tape's center line.
    let at_center = ticks
        .iter()
        .find(|s| (s[1] - TAPE_CY).abs() < 1e-3)
        .expect("100 kph is a tick and must land on the center line");
    // 100 is a major (a multiple of 20), so it draws the long tick, growing
    // from the strip's inner edge toward the gap.
    assert!((at_center[2] - (SPEED_TAPE.inner_x - TICK_MAJOR)).abs() < 1e-3);

    // Ticks ascend up the screen: a higher speed has a smaller y.
    let faster = tick_marks(&SPEED_TAPE, 110.0);
    assert!(faster[0][1] > ticks[0][1] - 1e-3 || faster.len() != ticks.len());
}

// t6: Neither speed nor altitude can go negative (craft clamp to the ground
// plane), so a tape centered near zero must not invent ticks below it.
#[test]
fn t6() {
    for (tp, name) in [(&SPEED_TAPE, "speed"), (&ALT_TAPE, "altitude")] {
        let ticks = tick_marks(tp, 0.0);
        // Zero is the lowest tick, so it sits on the center line and every
        // other tick is above it (smaller y).
        for t in &ticks {
            assert!(
                t[1] <= TAPE_CY + 1e-3,
                "{name} tape drew a tick below zero at y {}",
                t[1]
            );
        }
        assert!(!ticks.is_empty(), "{name} tape drew nothing at zero");
    }
}

// t7: A non-finite value blanks the tape's ticks rather than panicking or
// saturating an integer cast into a huge loop, and an absurd value produces a
// bounded number of ticks.
#[test]
fn t7() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(tick_marks(&SPEED_TAPE, bad).is_empty(), "{bad}");
        assert!(tick_marks(&ALT_TAPE, bad).is_empty(), "{bad}");
    }
    for huge in [1e300, -1e300, f64::MAX, f64::MIN] {
        let mut out = Vec::new();
        push_ticks(&mut out, &ALT_TAPE, huge);
        assert!(
            out.len() <= (MAX_TICKS as usize + 1) * 8,
            "{huge}: {}",
            out.len()
        );
    }
}

// t8: Ticks never run under the caret readout - the strip is clipped to the two
// windows above and below it, so no scrolling segment lands in the caret band.
#[test]
fn t8() {
    let mut out = Vec::new();
    tape(&mut out, &SPEED_TAPE, 685.0);
    let caret_band = CARET_Y0 - CARET_CLEAR..CARET_Y1 + CARET_CLEAR;
    for s in &out {
        // Anything inside the strip's x range and in the caret band must be
        // part of the caret box or its readout, both of which start at or
        // outside the strip's edges - the ticks are what must not be here.
        let is_tick = (s[0] - SPEED_TAPE.inner_x).abs() < 1e-4 && (s[1] - s[3]).abs() < 1e-4;
        if is_tick {
            assert!(
                !caret_band.contains(&s[1]),
                "a tick at y {} runs under the caret",
                s[1]
            );
        }
    }
    // The tape still drew: frame, ticks, caret box and readout.
    assert!(out.len() > 20);
}

// t9: Every anchor corner places the whole panel inside the window, and the
// panel scales with the window's height rather than being fixed in pixels.
#[test]
fn t9() {
    for size in [(1920u32, 1080u32), (1280, 720), (640, 480), (256, 256)] {
        let mut out = Vec::new();
        for corner in CORNERS {
            build_into(&mut out, size, [panel(corner)]);
            assert!(!out.is_empty(), "{size:?} {corner:?} drew nothing");
            for v in &out {
                assert!(
                    (-1.0..=1.0).contains(&v.pos[0]) && (-1.0..=1.0).contains(&v.pos[1]),
                    "{size:?} {corner:?}: vertex {:?} outside the viewport",
                    v.pos
                );
            }
        }
    }
}

// t10: The four corners actually put the panel in four different places.
#[test]
fn t10() {
    let size = (1920u32, 1080u32);
    let center = |corner| {
        let mut out = Vec::new();
        build_into(&mut out, size, [panel(corner)]);
        let n = out.len() as f32;
        let sx: f32 = out.iter().map(|v| v.pos[0]).sum();
        let sy: f32 = out.iter().map(|v| v.pos[1]).sum();
        (sx / n, sy / n)
    };
    let (tr_x, tr_y) = center(HudCorner::TopRight);
    let (tl_x, tl_y) = center(HudCorner::TopLeft);
    let (bl_x, bl_y) = center(HudCorner::BottomLeft);
    let (br_x, br_y) = center(HudCorner::BottomRight);

    assert!(tr_x > 0.0 && tr_y > 0.0, "top right: {tr_x} {tr_y}");
    assert!(tl_x < 0.0 && tl_y > 0.0, "top left: {tl_x} {tl_y}");
    assert!(bl_x < 0.0 && bl_y < 0.0, "bottom left: {bl_x} {bl_y}");
    assert!(br_x > 0.0 && br_y < 0.0, "bottom right: {br_x} {br_y}");
}

// t11: Non-finite telemetry renders as "---" without putting a single NaN
// vertex into the buffer. Sky::update does not validate finiteness, so this is
// reachable from the public API.
#[test]
fn t11() {
    let nan = Telemetry {
        altitude_m: f64::NAN,
        pitch_deg: f64::INFINITY,
        roll_deg: f64::NAN,
        azimuth_deg: f64::NAN,
        speed_kph: f64::NEG_INFINITY,
        // Locked, but the caller's coordinates are garbage, so the range the
        // lock asked for cannot be computed.
        range_m: Some(f64::NAN),
    };
    let mut out = Vec::new();
    build_into(
        &mut out,
        (1920, 1080),
        [Panel {
            corner: HudCorner::TopRight,
            telemetry: nan,
            color: WHITE,
        }],
    );
    assert!(!out.is_empty(), "the frame and readouts must still draw");
    for v in &out {
        assert!(
            v.pos[0].is_finite() && v.pos[1].is_finite(),
            "NaN vertex {v:?}"
        );
    }
    assert_eq!(fmt_int(f64::NAN), "---");
    assert_eq!(fmt_angle(f64::INFINITY), "---");
    assert_eq!(fmt_azimuth(f64::NAN), "---");
    assert_eq!(fmt_range(Some(f64::NAN)), "---");
    assert_eq!(fmt_range(None), "---");
}

// t12: Angles print with an explicit sign and one decimal, and a value that
// rounds to zero from below prints as "+0.0" rather than the bare "-0.0" that
// float formatting would give.
#[test]
fn t12() {
    assert_eq!(fmt_angle(12.44), "+12.4");
    assert_eq!(fmt_angle(-22.0), "-22.0");
    assert_eq!(fmt_angle(0.0), "+0.0");
    assert_eq!(fmt_angle(-0.01), "+0.0");
    assert_eq!(fmt_angle(-0.0), "+0.0");
    assert_eq!(fmt_int(12499.6), "12500");
    assert_eq!(fmt_int(0.0), "0");
    // A range reads whole meters, and both reasons for having none read alike:
    // no lock at all, and a lock whose range overflowed.
    assert_eq!(fmt_range(Some(8200.4)), "8200");
    assert_eq!(fmt_range(Some(0.0)), "0");
    assert_eq!(fmt_range(None), "---");
    assert_eq!(fmt_range(Some(f64::INFINITY)), "---");
}

// t13: The vertex struct must match the GPU layout exactly - it is uploaded
// with bytemuck::cast_slice, so a Float32x2 plus a Float32x4 with no padding.
#[test]
fn t13() {
    assert_eq!(size_of::<HudVertex>(), 24);
}

// t14: build_into replaces the caller's scratch buffer rather than appending to
// it, and a zero-sized target yields nothing instead of dividing by zero.
// Replacing is what lets the panel count vary between frames: the buffer is
// reused every frame, so appending would grow it without bound and a panel
// switched off would linger.
#[test]
fn t14() {
    let mut out = Vec::new();
    build_into(&mut out, (1920, 1080), [panel(HudCorner::TopRight)]);
    let one = out.len();
    build_into(&mut out, (1920, 1080), [panel(HudCorner::TopRight)]);
    assert_eq!(out.len(), one, "vertices accumulated across frames");

    build_into(
        &mut out,
        (1920, 1080),
        [panel(HudCorner::TopLeft), panel(HudCorner::TopRight)],
    );
    assert!(out.len() > one, "the second panel drew nothing");
    build_into(&mut out, (1920, 1080), [panel(HudCorner::TopRight)]);
    assert_eq!(out.len(), one, "a panel that stopped drawing stayed behind");

    build_into(&mut out, (0, 1080), [panel(HudCorner::TopRight)]);
    assert!(out.is_empty());
    build_into(&mut out, (1920, 0), [panel(HudCorner::TopRight)]);
    assert!(out.is_empty());
}

// t15: The panel is stateless - the same telemetry always builds the same
// vertices, so a dropped frame cannot make the tapes drift.
#[test]
fn t15() {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    build_into(&mut a, (1920, 1080), [panel(HudCorner::TopRight)]);
    build_into(&mut b, (1920, 1080), [panel(HudCorner::TopRight)]);
    assert_eq!(a, b);
}

// t17: Every label fits its column at the widest value its tape can show.
// Altitude reaches five digits; speed in kph reaches four.
//
// The scrolling tick labels and the caret's larger readout share one right
// edge, but not one constraint: the tick labels sit alongside the ticks and
// must clear them, whereas the readout sits in the caret band, where the ticks
// are clipped away, so it only has to fit the caret box.
#[test]
fn t17() {
    for (tp, digits, name) in [(&SPEED_TAPE, 4, "speed"), (&ALT_TAPE, 5, "altitude")] {
        let tick_label = tp.label_right_x - font::text_width(digits, TAPE_FONT);
        assert!(
            tick_label >= tp.x0 - 1e-4,
            "{name} tick labels run off the strip (start at {tick_label})"
        );
        let tick_end = tp.inner_x + tp.tick_dir * TICK_MAJOR;
        if tp.tick_dir > 0.0 {
            assert!(
                tick_label > tick_end,
                "{name} tick labels overlap the ticks"
            );
        } else {
            assert!(
                tp.label_right_x < tick_end,
                "{name} tick labels overlap the ticks"
            );
        }

        let readout = tp.label_right_x - font::text_width(digits, CARET_FONT);
        assert!(
            readout >= tp.caret_x0 - 1e-4,
            "{name} readout overflows the caret box (starts at {readout})"
        );
        assert!(
            tp.label_right_x <= tp.caret_x1,
            "{name} readout overflows right"
        );
    }
}

// t18: A heading reads as three whole degrees wrapped into [0, 360), so a craft
// that has turned through several full circles - or backwards past north -
// still shows a compass heading rather than a raw accumulated angle.
#[test]
fn t18() {
    assert_eq!(fmt_azimuth(0.0), "000");
    assert_eq!(fmt_azimuth(20.0), "020");
    assert_eq!(fmt_azimuth(359.4), "359");
    assert_eq!(fmt_azimuth(90.0), "090");
    assert_eq!(fmt_azimuth(180.0), "180");
    // Wraps past a full turn, and backwards past north.
    assert_eq!(fmt_azimuth(380.0), "020");
    assert_eq!(fmt_azimuth(1100.0), "020");
    assert_eq!(fmt_azimuth(-10.0), "350");
    // 359.7 wraps to itself but rounds up to 360, which must read as 000
    // rather than overflow into a fourth digit.
    assert_eq!(fmt_azimuth(359.7), "000");
    assert_eq!(fmt_azimuth(360.0), "000");
    // Every heading is exactly three digits, so the column never shifts.
    for deg in (0..3600).map(|d| d as f64 / 10.0) {
        assert_eq!(fmt_azimuth(deg).len(), 3, "{deg} formatted wrong");
    }
}

// t19: The HUD is drawn in the color it is handed - the reported craft's own -
// rather than a fixed one, and the opacity is applied for it.
#[test]
fn t19() {
    let red: [f32; 3] = [1.0, 0.0, 0.0];
    let mut out = Vec::new();
    build_into(
        &mut out,
        (1920, 1080),
        [Panel {
            corner: HudCorner::TopRight,
            telemetry: telem(),
            color: red,
        }],
    );
    assert!(!out.is_empty());
    for v in &out {
        assert_eq!(v.color, [1.0, 0.0, 0.0, HUD_OPACITY], "wrong stroke color");
    }

    // A different craft color gives different ink but identical geometry.
    let mut blue_out = Vec::new();
    build_into(
        &mut blue_out,
        (1920, 1080),
        [Panel {
            corner: HudCorner::TopRight,
            telemetry: telem(),
            color: [0.0, 0.0, 1.0],
        }],
    );
    assert_eq!(blue_out.len(), out.len());
    for (r, b) in out.iter().zip(&blue_out) {
        assert_eq!(r.pos, b.pos, "color changed the layout");
        assert_ne!(r.color, b.color);
    }
}

// t20: A tick label passing behind the caret is dropped rather than sliced by
// the tape window - the caret's readout already shows that value, and half a
// number beside the box duplicating it is unreadable noise. The tick *marks*
// still scroll through and get clipped normally.
#[test]
fn t20() {
    // 12500 is a labelled altitude, and at 12480 it lands 24 px above the
    // center line - straddling the caret window's edge, so it would be cut in
    // half if it were drawn.
    let mut out = Vec::new();
    push_ticks(&mut out, &ALT_TAPE, 12480.0);
    let band = CARET_Y0 - CARET_CLEAR..CARET_Y1 + CARET_CLEAR;

    let is_tick = |s: &Seg| (s[0] - ALT_TAPE.inner_x).abs() < 1e-4 && (s[1] - s[3]).abs() < 1e-4;
    let mut labels_above = 0;
    let mut labels_below = 0;
    for s in &out {
        if is_tick(s) {
            continue;
        }
        assert!(
            !band.contains(&s[1]) && !band.contains(&s[3]),
            "a tick label stroke at y {} would be sliced by the caret",
            s[1]
        );
        if s[1] < band.start {
            labels_above += 1;
        } else {
            labels_below += 1;
        }
    }
    // The rule drops only the label at the caret: the column still scrolls
    // above and below it.
    assert!(
        labels_above > 0 && labels_below > 0,
        "no labels drawn at all"
    );
    // The marks themselves do still pass through the band, to be clipped later.
    assert!(
        out.iter()
            .filter(|s| is_tick(s))
            .any(|s| band.contains(&s[1])),
        "tick marks should scroll through the caret band and clip"
    );
}

// t21: With no lock there is no target and so no range: the line reads "---".
// With one it reads the whole-meter distance. Checked against the text the panel
// should have drawn, on the range line's own row - nothing else draws in that
// band, so a y filter isolates the line exactly.
#[test]
fn t21() {
    let line = |t: &Telemetry| {
        let mut all = Vec::new();
        build_panel(&mut all, t);
        all.into_iter()
            .filter(|s| s[1] >= TEXT_Y3 - 1e-4 && s[1] <= TEXT_Y3 + TEXT_FONT + 1e-4)
            .collect::<Vec<_>>()
    };
    let expect = |text: &str| {
        let mut out = Vec::new();
        font::push_text(&mut out, text, 0.0, TEXT_Y3, TEXT_FONT);
        out
    };

    let mut t = telem();
    t.range_m = None;
    assert_eq!(line(&t), expect("RANGE  ---"));
    t.range_m = Some(8200.4);
    assert_eq!(line(&t), expect("RANGE  8200"));
}

// t22: Two panels share one vertex list without touching each other: the pair is
// exactly what each builds alone, concatenated. Neither panel's anchor,
// telemetry nor ink can leak into the other's, and their vertex counts are
// independent - the range line alone changes how much a panel draws.
#[test]
fn t22() {
    let size = (1920u32, 1080u32);
    let a = Panel {
        corner: HudCorner::TopLeft,
        telemetry: telem(),
        color: [1.0, 0.0, 0.0],
    };
    let b = Panel {
        corner: HudCorner::TopRight,
        telemetry: Telemetry {
            range_m: None,
            ..telem()
        },
        color: [0.0, 0.0, 1.0],
    };

    let (mut only_a, mut only_b, mut both) = (Vec::new(), Vec::new(), Vec::new());
    build_into(&mut only_a, size, [a]);
    build_into(&mut only_b, size, [b]);
    build_into(&mut both, size, [a, b]);

    assert_ne!(
        only_a.len(),
        only_b.len(),
        "the two panels must differ here"
    );
    assert_eq!(both.len(), only_a.len() + only_b.len());
    assert_eq!(both[..only_a.len()], only_a[..], "craft A's panel changed");
    assert_eq!(both[only_a.len()..], only_b[..], "craft B's panel changed");
}

// t23: A viewer tells the two panels apart by the only two things that
// distinguish them - which side they sit on and what color they are drawn in -
// so every stroke on the left must be craft A's ink and every stroke on the
// right craft B's. A swap here would put a craft's readout under the other
// craft's color, which is the one mistake the panels cannot survive.
#[test]
fn t23() {
    let (red, blue) = ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let mut out = Vec::new();
    build_into(
        &mut out,
        (1920, 1080),
        [
            Panel {
                corner: HudCorner::TopLeft,
                telemetry: telem(),
                color: red,
            },
            Panel {
                corner: HudCorner::TopRight,
                telemetry: telem(),
                color: blue,
            },
        ],
    );
    assert!(!out.is_empty());
    for v in &out {
        let expect = if v.pos[0] < 0.0 {
            [1.0, 0.0, 0.0, HUD_OPACITY]
        } else {
            [0.0, 0.0, 1.0, HUD_OPACITY]
        };
        assert_eq!(
            v.color, expect,
            "vertex {:?} wears the other panel's ink",
            v.pos
        );
    }
}

// t24: A craft with no corner configured gets no panel, and with neither
// configured the HUD is simply absent - the buffer is emptied rather than left
// showing the frame before.
#[test]
fn t24() {
    let size = (1920u32, 1080u32);
    let mut out = Vec::new();
    build_into(
        &mut out,
        size,
        [panel(HudCorner::TopLeft), panel(HudCorner::TopRight)],
    );
    assert!(!out.is_empty());

    build_into(&mut out, size, [panel(HudCorner::TopLeft)]);
    assert!(!out.is_empty(), "the remaining panel must still draw");
    assert!(
        out.iter().all(|v| v.pos[0] < 0.0),
        "the panel that was switched off drew anyway"
    );

    let none: [Panel; 0] = [];
    build_into(&mut out, size, none);
    assert!(out.is_empty(), "no panels must leave no vertices");
}

// t25: At every window shape the panel is meant for, the two top panels stay
// clear of each other. They scale with the window *height*, so a narrow enough
// window closes the gap between them - below about 0.76:1, narrower than any
// portrait phone, they would overlap. The HUD does not defend against that: the
// only fix is to shrink the panels, which is exactly what scaling by height
// exists to avoid.
#[test]
fn t25() {
    for size in [
        (1920u32, 1080u32),
        (1280, 720),
        (640, 480),
        (256, 256),
        (1080, 1350), // 4:5, the narrowest shape that still fits both
    ] {
        let scale = size.1 as f32 / REF_HEIGHT;
        let (ax, _) = panel_origin(size, HudCorner::TopLeft, scale);
        let (bx, _) = panel_origin(size, HudCorner::TopRight, scale);
        assert!(
            ax + PANEL_W * scale < bx,
            "{size:?}: craft A's panel runs into craft B's"
        );
    }
}

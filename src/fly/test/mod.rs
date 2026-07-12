// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! Unit tests for the fly camera's relative-frame math and input handling.

use super::*;

/// Position tolerance in meters; angle tolerance in degrees.
const EPS: f64 = 1e-9;

fn loc(x: f64, y: f64, z: f64, p: f64, a: f64, r: f64) -> Location {
    Location { x, y, z, p, a, r }
}

fn assert_close(actual: f64, expected: f64, what: &str) {
    assert!(
        (actual - expected).abs() < 1e-6,
        "{what}: expected {expected}, got {actual}"
    );
}

fn assert_loc_close(actual: &Location, expected: &Location) {
    for (a, e, name) in [
        (actual.x, expected.x, "x"),
        (actual.y, expected.y, "y"),
        (actual.z, expected.z, "z"),
        (actual.p, expected.p, "p"),
        (actual.a, expected.a, "a"),
        (actual.r, expected.r, "r"),
    ] {
        assert_close(a, e, name);
    }
}

/// An active camera taken over from `camera` while craft B is at `craft_b`.
fn flying(camera: &Location, craft_b: &Location) -> FlyCam {
    let mut fly = FlyCam::new();
    fly.take_over(camera, craft_b);
    assert!(fly.is_active());
    fly
}

// t1: take_over followed by camera() with the same craft B location must
// reproduce the source camera exactly (round trip through the heading
// frame), except that roll is discarded and forced to zero.
#[test]
fn t1() {
    let cam = loc(12.0, -34.0, 56.0, 15.0, 200.0, 30.0);
    let b = loc(100.0, 250.0, 40.0, 5.0, 77.0, -10.0);
    let fly = flying(&cam, &b);
    let out = fly.camera(&b);
    assert_loc_close(&out, &Location { r: 0.0, ..cam });
}

// t2: chase-cam orbit. Camera 100 m south of craft B at 10 m altitude, both
// azimuth 0. Craft B yaws to azimuth 30: the camera must orbit to
// (-100*sin30, -100*cos30, 10) = (-50, -86.6, 10) with azimuth 30, so it
// keeps the same view of the craft.
#[test]
fn t2() {
    let cam = loc(0.0, -100.0, 10.0, 0.0, 0.0, 0.0);
    let b0 = loc(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let fly = flying(&cam, &b0);
    let out = fly.camera(&loc(0.0, 0.0, 0.0, 0.0, 30.0, 0.0));
    let rad30 = 30f64.to_radians();
    assert_close(out.x, -100.0 * rad30.sin(), "x");
    assert_close(out.y, -100.0 * rad30.cos(), "y");
    assert_close(out.z, 10.0, "z");
    assert_close(out.a, 30.0, "a");
}

// t3: craft B's pitch and roll are ignored. Changing only B's p and r must
// leave the camera Location unchanged, and camera roll is always zero.
#[test]
fn t3() {
    let cam = loc(5.0, -50.0, 20.0, 10.0, 45.0, 25.0);
    let b = loc(0.0, 0.0, 30.0, 0.0, 90.0, 0.0);
    let fly = flying(&cam, &b);
    let level = fly.camera(&b);
    let tumbling = fly.camera(&Location { p: 60.0, r: -45.0, ..b });
    assert_loc_close(&tumbling, &level);
    assert_close(level.r, 0.0, "roll");
}

// t4: translating craft B carries the camera by exactly the same vector
// (the heading-frame offset is preserved when only position changes).
#[test]
fn t4() {
    let cam = loc(10.0, 20.0, 30.0, -5.0, 120.0, 0.0);
    let b = loc(100.0, 200.0, 50.0, 0.0, 300.0, 0.0);
    let fly = flying(&cam, &b);
    let before = fly.camera(&b);
    let (dx, dy, dz) = (7.0, -11.0, 3.0);
    let after = fly.camera(&loc(b.x + dx, b.y + dy, b.z + dz, 0.0, b.a, 0.0));
    assert_close(after.x - before.x, dx, "dx");
    assert_close(after.y - before.y, dy, "dy");
    assert_close(after.z - before.z, dz, "dz");
    assert_close(after.a, before.a, "a");
}

// t5: mouse look signs and sensitivity. A +10 horizontal delta (mouse right)
// must add 10 * MOUSE_SENSITIVITY degrees of azimuth (turn right, clockwise);
// a -10 vertical delta (mouse up) must raise pitch by the same amount.
#[test]
fn t5() {
    let b = loc(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let mut fly = flying(&loc(0.0, -10.0, 0.0, 0.0, 0.0, 0.0), &b);
    fly.mouse_look(10.0, 0.0);
    assert_close(fly.camera(&b).a, 10.0 * MOUSE_SENSITIVITY, "azimuth");
    fly.mouse_look(0.0, -10.0);
    assert_close(fly.camera(&b).p, 10.0 * MOUSE_SENSITIVITY, "pitch");
}

// t6: pitch clamps at +/-PITCH_LIMIT. Huge upward and downward mouse deltas
// must leave pitch exactly at the limits, never past vertical.
#[test]
fn t6() {
    let b = loc(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let mut fly = flying(&loc(0.0, -10.0, 0.0, 0.0, 0.0, 0.0), &b);
    fly.mouse_look(0.0, -1e9);
    assert_close(fly.camera(&b).p, PITCH_LIMIT, "up clamp");
    fly.mouse_look(0.0, 1e9);
    assert_close(fly.camera(&b).p, -PITCH_LIMIT, "down clamp");
}

// t7: azimuth wraps into [0, 360). A camera 350 degrees clockwise of craft B
// while B heads 20 degrees must report azimuth 10, and negative relative
// angles at takeover wrap the same way.
#[test]
fn t7() {
    let b0 = loc(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let fly = flying(&loc(0.0, -10.0, 0.0, 0.0, 350.0, 0.0), &b0);
    let a = fly.camera(&loc(0.0, 0.0, 0.0, 0.0, 20.0, 0.0)).a;
    assert_close(a, 10.0, "wrap over 360");
    assert!((0.0..360.0).contains(&a));

    let fly = flying(&loc(0.0, -10.0, 0.0, 0.0, 10.0, 0.0), &b0);
    let a = fly.camera(&loc(0.0, 0.0, 0.0, 0.0, -40.0, 0.0)).a;
    assert_close(a, 330.0, "wrap below 0");
}

// t8: W is horizontal-projected forward. With pitch 60 the view points well
// above level, but one second of Forward must still move BASE_SPEED meters
// along the compass heading with altitude unchanged (the FPS convention).
#[test]
fn t8() {
    let b = loc(0.0, 0.0, 0.0, 0.0, 40.0, 0.0);
    let cam = loc(0.0, -100.0, 25.0, 60.0, 70.0, 0.0);
    let mut fly = flying(&cam, &b);
    fly.set_key(MoveKey::Forward, true);
    for _ in 0..10 {
        fly.step(0.1);
    }
    let out = fly.camera(&b);
    let rad = cam.a.to_radians();
    assert_close(out.x - cam.x, BASE_SPEED * rad.sin(), "east");
    assert_close(out.y - cam.y, BASE_SPEED * rad.cos(), "north");
    assert_close(out.z, cam.z, "altitude unchanged");
}

// t9: strafe and vertical directions. Looking north, D must move east and A
// west; Q must move straight down and E straight up (world z) regardless of
// the view azimuth.
#[test]
fn t9() {
    let b = loc(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let start = loc(0.0, -100.0, 50.0, 0.0, 0.0, 0.0);
    let one_second = |key: MoveKey| -> Location {
        let mut fly = flying(&start, &b);
        fly.set_key(key, true);
        for _ in 0..10 {
            fly.step(0.1);
        }
        fly.camera(&b)
    };
    let d = one_second(MoveKey::Right);
    assert_close(d.x - start.x, BASE_SPEED, "D east");
    assert_close(d.y, start.y, "D no north drift");
    let a = one_second(MoveKey::Left);
    assert_close(a.x - start.x, -BASE_SPEED, "A west");
    let q = one_second(MoveKey::Down);
    assert_close(q.z - start.z, -BASE_SPEED, "Q down");
    assert_close(q.x, start.x, "Q no lateral drift");
    let e = one_second(MoveKey::Up);
    assert_close(e.z - start.z, BASE_SPEED, "E up");
}

// t10: speed constants. One second of Forward moves exactly BASE_SPEED
// meters; with the fast modifier it moves BASE_SPEED * FAST_MULTIPLIER.
#[test]
fn t10() {
    let b = loc(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let start = loc(0.0, -100.0, 10.0, 0.0, 0.0, 0.0);
    let travel = |fast: bool| -> f64 {
        let mut fly = flying(&start, &b);
        fly.set_fast(fast);
        fly.set_key(MoveKey::Forward, true);
        for _ in 0..10 {
            fly.step(0.1);
        }
        fly.camera(&b).y - start.y
    };
    assert_close(travel(false), BASE_SPEED, "base");
    assert_close(travel(true), BASE_SPEED * FAST_MULTIPLIER, "fast");
}

// t11: diagonal movement is normalized. One second of Forward+Right must
// move BASE_SPEED meters total, not BASE_SPEED * sqrt(2).
#[test]
fn t11() {
    let b = loc(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let start = loc(0.0, -100.0, 10.0, 0.0, 0.0, 0.0);
    let mut fly = flying(&start, &b);
    fly.set_key(MoveKey::Forward, true);
    fly.set_key(MoveKey::Right, true);
    for _ in 0..10 {
        fly.step(0.1);
    }
    let out = fly.camera(&b);
    let dist = ((out.x - start.x).powi(2) + (out.y - start.y).powi(2)).sqrt();
    assert_close(dist, BASE_SPEED, "diagonal distance");
}

// t12: opposite keys cancel, and an inactive FlyCam ignores all input. W+S
// held together must not move; set_key/step/mouse_look before take_over must
// leave the camera state untouched.
#[test]
fn t12() {
    let b = loc(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let start = loc(0.0, -100.0, 10.0, 0.0, 0.0, 0.0);
    let mut fly = flying(&start, &b);
    fly.set_key(MoveKey::Forward, true);
    fly.set_key(MoveKey::Back, true);
    fly.step(1.0);
    assert_loc_close(&fly.camera(&b), &start);

    let mut idle = FlyCam::new();
    idle.set_key(MoveKey::Forward, true);
    idle.mouse_look(100.0, 100.0);
    idle.step(1.0);
    assert!(!idle.is_active());
    idle.take_over(&start, &b);
    // The pre-takeover input must have left no trace: keys are only recorded
    // while active, so a step now goes nowhere.
    idle.step(1.0);
    assert_loc_close(&idle.camera(&b), &start);
}

// t13: dt is clamped. A single step of 10 seconds must move at most
// MAX_DT * BASE_SPEED meters (protection against stalls, e.g. minimize).
#[test]
fn t13() {
    let b = loc(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let start = loc(0.0, -100.0, 10.0, 0.0, 0.0, 0.0);
    let mut fly = flying(&start, &b);
    fly.set_key(MoveKey::Forward, true);
    fly.step(10.0);
    assert_close(fly.camera(&b).y - start.y, MAX_DT * BASE_SPEED, "clamped");
}

// t14: take_over is a no-op while active. A second take_over with a very
// different camera and craft pose must not reset the flown pose.
#[test]
fn t14() {
    let b = loc(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let start = loc(0.0, -100.0, 10.0, 0.0, 0.0, 0.0);
    let mut fly = flying(&start, &b);
    fly.take_over(&loc(999.0, 999.0, 999.0, 45.0, 180.0, 0.0), &b);
    assert_loc_close(&fly.camera(&b), &start);
}

// t15: clear_keys stops all motion. After holding several keys, clear_keys
// followed by a step must leave the camera where it was.
#[test]
fn t15() {
    let b = loc(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let start = loc(0.0, -100.0, 10.0, 0.0, 0.0, 0.0);
    let mut fly = flying(&start, &b);
    fly.set_key(MoveKey::Forward, true);
    fly.set_key(MoveKey::Up, true);
    fly.step(0.5);
    let flown = fly.camera(&b);
    fly.clear_keys();
    fly.step(1.0);
    assert_loc_close(&fly.camera(&b), &flown);
}

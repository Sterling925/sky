// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! Windowed demo: two craft flying circles over the field while the caller
//! drives the loop at ~60 Hz, exactly as a game embedding this library would.
//! Both craft leave a trail of persistent arrow markers behind them. Each craft
//! also sets the `lock` flag whenever the other is within a 40-degree cone of
//! its nose, drawing a translucent connector line (red on the plane's half,
//! blue on the rocket's half, meeting at the midpoint) that switches off when
//! they point away from each other.
//!
//! ```sh
//! cargo run --example demo
//! ```
//!
//! Close the window to exit.

use std::f64::consts::TAU;
use std::time::{Duration, Instant};

use sky::{Craft, CraftFlags, CraftMetrics, CraftStyle, Location, Sky};

/// A craft locks onto the other only while the other lies within this many
/// degrees of its nose direction (the half-angle of the lock cone).
const LOCK_CONE_DEG: f64 = 40.0;

/// Position/heading on a horizontal circle at time `t`. Positive `period`
/// flies clockwise (compass-wise); negative flies counterclockwise.
fn circle(center: (f64, f64), radius: f64, period: f64, alt: f64, t: f64) -> Location {
    let theta = TAU * t / period;
    let (x, y) = (
        center.0 + radius * theta.sin(),
        center.1 + radius * theta.cos(),
    );
    // Velocity direction of the (sin, cos) parametrization -> compass azimuth:
    // theta + 90 degrees clockwise, theta + 270 degrees counterclockwise.
    let quarter = if period > 0.0 { 90.0 } else { 270.0 };
    let azimuth = (theta.to_degrees() + quarter).rem_euclid(360.0);
    Location {
        x,
        y,
        z: alt,
        p: 0.0,
        a: azimuth,
        r: 0.0,
    }
}

/// Location at `pos(t)` oriented along the direction of motion, so the
/// craft's nose tracks its velocity vector. Roll is left at zero; the
/// "autobank" flag banks the craft in turns.
fn pointing_along(pos: &impl Fn(f64) -> (f64, f64, f64), t: f64) -> Location {
    let dt = 1e-3;
    let (x, y, z) = pos(t);
    let (x2, y2, z2) = pos(t + dt);
    let (vx, vy, vz) = ((x2 - x) / dt, (y2 - y) / dt, (z2 - z) / dt);
    let a = vx.atan2(vy).to_degrees().rem_euclid(360.0); // compass: atan2(east, north)
    let p = vz.atan2(vx.hypot(vy)).to_degrees();
    Location {
        x,
        y,
        z,
        p,
        a,
        r: 0.0,
    }
}

/// The craft's nose as a unit vector in world ENU (east, north, up), from its
/// pitch and azimuth. Azimuth is compass degrees clockwise from north; north is
/// `+y`, east is `+x`, so the horizontal heading is `(sin az, cos az)`.
fn nose_direction(loc: &Location) -> (f64, f64, f64) {
    let (a, p) = (loc.a.to_radians(), loc.p.to_radians());
    (p.cos() * a.sin(), p.cos() * a.cos(), p.sin())
}

/// True if `other` lies within [`LOCK_CONE_DEG`] of where `craft` is pointing:
/// the angle between the craft's nose and the line of sight to `other` is at
/// most that many degrees. Coincident craft count as out of cone.
fn within_lock_cone(craft: &Location, other: &Location) -> bool {
    let (nx, ny, nz) = nose_direction(craft);
    let (dx, dy, dz) = (other.x - craft.x, other.y - craft.y, other.z - craft.z);
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    if dist < 1e-6 {
        return false;
    }
    // nose is unit length, so this dot product is the cosine of the angle.
    let cos_angle = (nx * dx + ny * dy + nz * dz) / dist;
    cos_angle.clamp(-1.0, 1.0).acos().to_degrees() <= LOCK_CONE_DEG
}

fn main() -> Result<(), String> {
    let plane = Craft {
        location: Location {
            y: 80.0,
            z: 15.0,
            ..Default::default()
        },
        metrics: CraftMetrics {
            mass: 1200.0,
            max_thrust: 9_000.0,
            drag_coefficient: 0.03,
            cruz_speed: 55.0,
            rate_of_turn: 18.0,
        },
        name: "skyhawk".to_string(),
        style: CraftStyle::Plane,
        color: "red".to_string(),
        flags: CraftFlags {
            autobank: true,
            lock: true,
            hud: true,
        },
    };
    let rocket = Craft {
        location: Location {
            y: 120.0,
            z: 30.0,
            ..Default::default()
        },
        metrics: CraftMetrics {
            mass: 800.0,
            max_thrust: 30_000.0,
            drag_coefficient: 0.2,
            cruz_speed: 90.0,
            rate_of_turn: 12.0,
        },
        name: "comet".to_string(),
        style: CraftStyle::Rocket,
        color: "blue".to_string(),
        flags: CraftFlags {
            autobank: true,
            lock: true,
            hud: true,
        },
    };

    println!("opening window... close it to exit");
    println!("controls: click the window to capture the mouse, Esc to release");
    println!("  WASD move, Q/E down/up, Shift = fast; camera follows the blue rocket's heading");
    let sky = Sky::new(plane, rocket)?;

    let start = Instant::now();
    // Sample each craft's pose a few times a second and flush the batches to
    // Sky every couple of seconds; the markers accumulate forever.
    let mut plane_trail: Vec<Location> = Vec::new();
    let mut rocket_trail: Vec<Location> = Vec::new();
    let mut next_sample = 0.0f64;
    let mut next_flush = 2.0f64;
    loop {
        let t = start.elapsed().as_secs_f64();

        // Plane: lazy clockwise circle with a gentle altitude swell.
        let mut plane_loc = circle((0.0, 90.0), 55.0, 40.0, 15.0, t);
        plane_loc.z += 3.0 * (t / 5.0).sin();

        // Rocket: wider, faster, counterclockwise, climbing and diving. Its
        // nose is derived from the velocity of the path so it always points
        // in the direction of motion.
        let rocket_pos = |t: f64| {
            let c = circle((0.0, 130.0), 85.0, -25.0, 30.0, t);
            (c.x, c.y, c.z + 12.0 * (t / 7.0).sin())
        };
        let rocket_loc = pointing_along(&rocket_pos, t);

        // Camera on a slow dolly south of the action, looking north.
        let camera = Location {
            x: 25.0 * (t / 20.0).sin(),
            y: -10.0,
            z: 10.0,
            p: 6.0,
            a: 0.0,
            r: 0.0,
        };

        if t >= next_sample {
            next_sample = t + 0.4;
            plane_trail.push(plane_loc);
            rocket_trail.push(rocket_loc);
        }

        // Each craft locks onto the other only while the other is inside the
        // lock cone of its nose; otherwise its lock line switches off. Both fly
        // with their HUD panel up the whole time.
        let plane_flags = CraftFlags {
            autobank: true,
            lock: within_lock_cone(&plane_loc, &rocket_loc),
            hud: true,
        };
        let rocket_flags = CraftFlags {
            autobank: true,
            lock: within_lock_cone(&rocket_loc, &plane_loc),
            hud: true,
        };
        let mut updated = sky
            .update(plane_loc, plane_flags, rocket_loc, rocket_flags)
            .and_then(|_| sky.render(camera));
        if updated.is_ok() && t >= next_flush {
            next_flush = t + 2.0;
            updated = sky
                .add_markers(std::mem::take(&mut plane_trail), "yellow".to_string(), 2.0)
                .and_then(|_| {
                    sky.add_markers(std::mem::take(&mut rocket_trail), "cyan".to_string(), 2.0)
                });
        }
        if let Err(e) = updated {
            println!("{e}");
            break;
        }
        std::thread::sleep(Duration::from_millis(16));
    }
    Ok(())
}

// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! Renders one frame without a window and writes it to `sky_frame.png`.
//!
//! Useful for checking the renderer on machines with no display attached:
//!
//! ```sh
//! cargo run --example headless
//! ```

use std::fs::File;
use std::io::BufWriter;

use sky::{Craft, CraftFlags, CraftMetrics, CraftStyle, Location};

fn main() -> Result<(), String> {
    let plane = Craft {
        location: Location {
            x: -9.0,
            y: 42.0,
            z: 11.0,
            p: 2.0,
            a: 75.0,
            r: -18.0,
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
            lock: true,
            hud: true,
            ..Default::default()
        },
    };
    let rocket = Craft {
        location: Location {
            x: 11.0,
            y: 60.0,
            z: 19.0,
            p: 20.0,
            a: 350.0,
            r: 10.0,
        },
        metrics: CraftMetrics {
            mass: 800.0,
            max_thrust: 30_000.0,
            drag_coefficient: 0.2,
            cruz_speed: 140.0,
            rate_of_turn: 8.0,
        },
        name: "comet".to_string(),
        style: CraftStyle::Rocket,
        color: "blue".to_string(),
        flags: CraftFlags {
            lock: true,
            hud: true,
            ..Default::default()
        },
    };
    // On the ground looking north, slightly up at the two craft -- or an
    // override from the command line: `-- x y z pitch azimuth roll`.
    let mut camera = Location {
        x: 0.0,
        y: 0.0,
        z: 6.0,
        p: 4.0,
        a: 0.0,
        r: 0.0,
    };
    let args: Vec<f64> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    if let [x, y, z, p, a, r] = args[..] {
        camera = Location { x, y, z, p, a, r };
    }

    let (width, height) = (1280u32, 720u32);
    let pixels = sky::render_offscreen(&plane, &rocket, &camera, width, height)?;

    let path = "sky_frame.png";
    let file = File::create(path).map_err(|e| e.to_string())?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .write_header()
        .and_then(|mut w| w.write_image_data(&pixels))
        .map_err(|e| e.to_string())?;

    println!("wrote {width}x{height} frame to {path}");
    Ok(())
}

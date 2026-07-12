// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! Integration test: renders a frame offscreen and sanity-checks the pixels.
//! Skips (with a message) when no GPU adapter is available.

use sky::{Craft, CraftFlags, CraftMetrics, CraftStyle, Location};

fn test_craft(style: CraftStyle, color: &str, x: f64) -> Craft {
    Craft {
        location: Location {
            x,
            y: 50.0,
            z: 15.0,
            p: 0.0,
            a: 90.0,
            r: 0.0,
        },
        metrics: CraftMetrics {
            mass: 1000.0,
            max_thrust: 10_000.0,
            drag_coefficient: 0.05,
            cruz_speed: 60.0,
            rate_of_turn: 15.0,
        },
        name: format!("test-{style:?}"),
        style,
        color: color.to_string(),
        flags: CraftFlags::default(),
    }
}

#[test]
fn offscreen_frame_shows_grass_below_and_sky_above() {
    let camera = Location {
        z: 8.0,
        ..Location::default() // at origin, level, looking north
    };
    let (w, h) = (512u32, 512u32);
    let pixels = match sky::render_offscreen(
        &test_craft(CraftStyle::Plane, "red", -10.0),
        &test_craft(CraftStyle::Rocket, "blue", 10.0),
        &camera,
        w,
        h,
    ) {
        Ok(p) => p,
        Err(e) if e.contains("adapter") => {
            eprintln!("SKIPPED: no GPU adapter available ({e})");
            return;
        }
        Err(e) => panic!("render_offscreen failed: {e}"),
    };
    assert_eq!(pixels.len(), (w * h * 4) as usize);

    // With a level camera the horizon sits mid-frame: the top rows must be
    // sky (blue-dominant) and the bottom rows grass (green-dominant).
    let stats = |rows: std::ops::Range<u32>| -> (f64, f64, u32) {
        let (mut blueish, mut greenish, mut count) = (0u32, 0u32, 0u32);
        for y in rows {
            for x in (0..w).step_by(8) {
                let i = ((y * w + x) * 4) as usize;
                let (r, g, b) = (pixels[i], pixels[i + 1], pixels[i + 2]);
                if b > r && b > g {
                    blueish += 1;
                }
                if g > r && g > b {
                    greenish += 1;
                }
                count += 1;
            }
        }
        (
            blueish as f64 / count as f64,
            greenish as f64 / count as f64,
            count,
        )
    };

    let (sky_blue, sky_green, _) = stats(0..h / 5);
    let (ground_blue, ground_green, _) = stats(4 * h / 5..h);
    let dump = || dump_png(&pixels, w, h);
    assert!(
        sky_blue > 0.9,
        "top rows not sky-blue ({sky_blue}); {}",
        dump()
    );
    assert!(
        sky_green < 0.05,
        "grass in the sky ({sky_green}); {}",
        dump()
    );
    assert!(
        ground_green > 0.7,
        "bottom rows not grassy ({ground_green}); {}",
        dump()
    );
    assert!(
        ground_blue < 0.2,
        "sky on the ground ({ground_blue}); {}",
        dump()
    );

    // The frame must not be a flat two-tone image: the craft add other hues.
    // Look for red-dominant pixels (the red plane) somewhere mid-frame.
    let mut reddish = 0u32;
    for i in (0..pixels.len()).step_by(4) {
        let (r, g, b) = (pixels[i], pixels[i + 1], pixels[i + 2]);
        if r > g + 20 && r > b + 20 {
            reddish += 1;
        }
    }
    assert!(
        reddish > 10,
        "red craft not visible ({reddish} px); {}",
        dump()
    );
}

#[test]
fn lock_beam_changes_the_frame() {
    // Rendering is deterministic for fixed inputs, so the only difference
    // between these two frames is craft A's `lock` flag: any changed pixel is
    // the connector beam. Skips when no GPU adapter is available.
    let camera = Location {
        z: 8.0,
        ..Location::default()
    };
    let (w, h) = (256u32, 256u32);
    let a_plain = test_craft(CraftStyle::Plane, "red", -10.0);
    let b = test_craft(CraftStyle::Rocket, "blue", 10.0);

    let baseline = match sky::render_offscreen(&a_plain, &b, &camera, w, h) {
        Ok(p) => p,
        Err(e) if e.contains("adapter") => {
            eprintln!("SKIPPED: no GPU adapter available ({e})");
            return;
        }
        Err(e) => panic!("render_offscreen failed: {e}"),
    };

    // Same scene, but craft A (red) locks onto B: a translucent red beam.
    let mut a_locked = a_plain.clone();
    a_locked.flags = CraftFlags {
        lock: true,
        ..Default::default()
    };
    let locked = sky::render_offscreen(&a_locked, &b, &camera, w, h).expect("second render");

    let mut changed = 0u32;
    let mut redder = 0u32;
    for (base, lock) in baseline.chunks_exact(4).zip(locked.chunks_exact(4)) {
        if base[0..3] != lock[0..3] {
            changed += 1;
            // The beam is red, so the blended pixels gain red over the baseline.
            if lock[0] as i32 > base[0] as i32 {
                redder += 1;
            }
        }
    }
    assert!(changed > 50, "lock beam changed too few pixels ({changed})");
    assert!(
        redder > changed / 2,
        "changed pixels are not red-shifted ({redder}/{changed})"
    );
}

#[test]
fn offscreen_rejects_zero_size() {
    let a = test_craft(CraftStyle::Plane, "red", 0.0);
    let b = test_craft(CraftStyle::Rocket, "blue", 5.0);
    assert!(sky::render_offscreen(&a, &b, &Location::default(), 0, 512).is_err());
    assert!(sky::render_offscreen(&a, &b, &Location::default(), 512, 0).is_err());
}

/// Writes the frame to a temp PNG for eyeballing and returns its path.
fn dump_png(pixels: &[u8], w: u32, h: u32) -> String {
    let path = std::env::temp_dir().join("sky_test_frame.png");
    let write = || -> Result<(), Box<dyn std::error::Error>> {
        let file = std::fs::File::create(&path)?;
        let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()?.write_image_data(pixels)?;
        Ok(())
    };
    match write() {
        Ok(()) => format!("frame dumped to {}", path.display()),
        Err(e) => format!("(failed to dump frame: {e})"),
    }
}

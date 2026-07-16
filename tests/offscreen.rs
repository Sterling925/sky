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
    // Widened to i32: the HUD's near-saturated green would overflow `g + 20`.
    let mut reddish = 0u32;
    for i in (0..pixels.len()).step_by(4) {
        let (r, g, b) = (pixels[i] as i32, pixels[i + 1] as i32, pixels[i + 2] as i32);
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
fn hud_panel_changes_the_frame() {
    // Rendering is deterministic for fixed inputs, so the only difference
    // between these two frames is craft A's `hud` flag: every changed pixel is
    // part of craft A's panel, which is what gives the checks below their teeth.
    // The panel is anchored top left and inked in craft A's color, so the
    // changed pixels must land in the left half and must be red-shifted - a
    // panel that took craft B's corner, or craft B's ink, fails one or the
    // other, and a flag that never reached the GPU fails the count.
    // Skips when no GPU adapter is available.
    let camera = Location {
        z: 8.0,
        ..Location::default()
    };
    let (w, h) = (256u32, 256u32);
    // Both craft to the right of frame center, which leaves nothing under the
    // top-left panel but sky and grass. The red-shift check needs that: a
    // sunlit red plane renders redder than the panel's own ink, so a panel
    // drawn over one pushes those pixels away from red and counts against us.
    let a_plain = test_craft(CraftStyle::Plane, "red", 20.0);
    let b = test_craft(CraftStyle::Rocket, "blue", 10.0);

    let baseline = match sky::render_offscreen(&a_plain, &b, &camera, w, h) {
        Ok(p) => p,
        Err(e) if e.contains("adapter") => {
            eprintln!("SKIPPED: no GPU adapter available ({e})");
            return;
        }
        Err(e) => panic!("render_offscreen failed: {e}"),
    };

    // Same scene, but craft A raises its panel. The one field rather than a
    // fresh `CraftFlags`: flags are replaced wholesale, not merged, so building
    // a new struct here would quietly drop anything `test_craft` ever sets.
    let mut a_hud = a_plain.clone();
    a_hud.flags.hud = true;
    let with_hud = sky::render_offscreen(&a_hud, &b, &camera, w, h).expect("second render");

    let (mut changed, mut redder, mut right_half) = (0u32, 0u32, 0u32);
    for (i, (base, panel)) in baseline
        .chunks_exact(4)
        .zip(with_hud.chunks_exact(4))
        .enumerate()
    {
        if base[0..3] == panel[0..3] {
            continue;
        }
        changed += 1;
        // The ink is craft A's red, blended over sky and grass - both far less
        // red than it is - so every stroke lifts the red channel.
        if panel[0] > base[0] {
            redder += 1;
        }
        if i as u32 % w >= w / 2 {
            right_half += 1;
        }
    }
    assert!(
        changed > 200,
        "the HUD panel changed too few pixels ({changed})"
    );
    assert!(
        redder > changed * 3 / 4,
        "changed pixels are not red-shifted ({redder}/{changed})"
    );
    // Craft A's corner is the top left and craft B's the top right, so left
    // against right is the only axis that separates the two panels - and the one
    // a swapped index gives away. The panel reaches x = 98 of 256, well clear of
    // the midpoint. There is no matching check on y: the panel is taller than
    // half the reference height, so it hangs a few pixels below the midline at
    // every window size.
    assert_eq!(
        right_half, 0,
        "craft A's panel drew outside its own corner ({right_half} px)"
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

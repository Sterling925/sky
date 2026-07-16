// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! Offscreen (windowless) rendering: one frame to an RGBA8 pixel buffer.
//!
//! Used for screenshots and for verifying the renderer on machines without a
//! display; requires only a GPU (or software Vulkan) -- no window system.

use crate::gpu::GpuContext;
use crate::renderer::Renderer;
use crate::shared::Shared;
use crate::types::{Craft, Location};

/// Renders a single frame of the scene without opening a window.
///
/// Returns tightly-packed RGBA8 pixels, row-major from the top-left
/// (`width * height * 4` bytes). The craft are drawn at their `location`
/// fields; `camera` follows the same conventions as [`crate::Sky::render`].
///
/// A craft's heads-up display panel is drawn if that craft sets
/// [`CraftFlags::hud`](crate::CraftFlags::hud), the same as in the window; with
/// neither craft setting it the frame comes back clean. Two panel readings
/// differ here, because a single frame has no motion behind it: airspeed is
/// derived from movement between updates, so it reads zero, and a craft with
/// [`CraftFlags::autobank`](crate::CraftFlags::autobank) has no turn to bank
/// into, so its roll reads `+0.0` rather than the roll in `location`.
pub fn render_offscreen(
    craft_a: &Craft,
    craft_b: &Craft,
    camera: &Location,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("sky: offscreen size must be non-zero".to_string());
    }
    // Nothing may be placed below the ground plane. Offscreen returns pixels
    // xor an error, so it cannot both clamp and report; reject up front.
    if craft_a.location.z < Location::GROUND_Z
        || craft_b.location.z < Location::GROUND_Z
        || camera.z < Location::GROUND_Z
    {
        return Err("sky: Z position below ground (z < 0.0) is not valid".to_string());
    }

    let instance = GpuContext::new_instance();
    let gpu = GpuContext::new(&instance, None)?;

    let shared = Shared::new(craft_a, craft_b);
    shared.scene.lock().unwrap().camera = *camera;
    let snapshot = shared.snapshot();

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    // Same MSAA count as the window, so offscreen output quality matches.
    let samples =
        crate::gpu::supported_sample_count(&gpu.adapter, format, crate::config::MSAA_SAMPLES);
    let mut renderer = Renderer::new(
        &gpu.device,
        &gpu.queue,
        format,
        samples,
        [snapshot.craft[0].style, snapshot.craft[1].style],
    );

    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sky-offscreen-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    renderer.render_frame(
        &target.create_view(&Default::default()),
        (width, height),
        &snapshot,
        crate::config::HUD_CORNERS,
    );

    read_texture_rgba8(&gpu, &target, width, height)
}

/// Copies a texture into a CPU buffer, handling wgpu's 256-byte row alignment.
fn read_texture_rgba8(
    gpu: &GpuContext,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let unpadded_row = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_row = unpadded_row.div_ceil(align) * align;

    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sky-readback"),
        size: (padded_row * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sky-readback-copy"),
        });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit([encoder.finish()]);

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("sky: GPU poll failed: {e}"))?;
    rx.recv()
        .map_err(|_| "sky: readback callback dropped".to_string())?
        .map_err(|e| format!("sky: buffer map failed: {e}"))?;

    let data = slice
        .get_mapped_range()
        .map_err(|e| format!("sky: mapped range unavailable: {e}"))?;
    let mut pixels = Vec::with_capacity((unpadded_row * height) as usize);
    for row in 0..height {
        let start = (row * padded_row) as usize;
        pixels.extend_from_slice(&data[start..start + unpadded_row as usize]);
    }
    drop(data);
    readback.unmap();
    Ok(pixels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{CraftFlags, CraftMetrics, CraftStyle};

    /// A gray craft parked far away so it cannot influence the frame center.
    fn distant_craft() -> Craft {
        Craft {
            location: Location {
                y: -2000.0,
                z: 5.0,
                ..Location::default()
            },
            metrics: CraftMetrics {
                mass: 1000.0,
                max_thrust: 0.0,
                drag_coefficient: 0.1,
                cruz_speed: 50.0,
                rate_of_turn: 10.0,
            },
            name: "test".to_string(),
            style: CraftStyle::Plane,
            color: "gray".to_string(),
            flags: CraftFlags::default(),
        }
    }

    // t1: A craft placed below the ground plane (z < 0.0) is rejected before
    // any GPU work, so the call returns Err on every machine (no GPU needed).
    #[test]
    fn t1() {
        let mut below = distant_craft();
        below.location.z = -1.0;
        let ok = distant_craft();
        let camera = Location {
            z: 8.0,
            ..Location::default()
        };
        let err = render_offscreen(&below, &ok, &camera, 64, 64).unwrap_err();
        assert!(err.contains("below ground"), "unexpected error: {err}");
    }

    // t2: A camera placed below the ground plane is likewise rejected before
    // any GPU work.
    #[test]
    fn t2() {
        let craft = distant_craft();
        let camera = Location {
            z: -0.001,
            ..Location::default()
        };
        let err = render_offscreen(&craft, &craft, &camera, 64, 64).unwrap_err();
        assert!(err.contains("below ground"), "unexpected error: {err}");
    }

    /// Renders a frame with a row of large yellow arrow markers ahead of the
    /// camera and expects yellow-dominant pixels in the output, proving the
    /// instanced marker pipeline draws end to end (mesh, instance buffer,
    /// vs_marker/fs_marker). Skips when no GPU adapter is available.
    #[test]
    fn markers_draw_through_the_instanced_pipeline() {
        let instance = GpuContext::new_instance();
        let gpu = match GpuContext::new(&instance, None) {
            Ok(gpu) => gpu,
            Err(e) if e.contains("adapter") => {
                eprintln!("SKIPPED: no GPU adapter available ({e})");
                return;
            }
            Err(e) => panic!("GPU init failed: {e}"),
        };

        let craft = distant_craft();
        let shared = Shared::new(&craft, &craft);
        {
            let mut scene = shared.scene.lock().unwrap();
            scene.camera = Location {
                z: 8.0,
                ..Location::default() // at origin, level, looking north
            };
            let row: Vec<Location> = (0..5)
                .map(|i| Location {
                    x: (i as f64 - 2.0) * 8.0,
                    y: 40.0,
                    z: 8.0,
                    ..Location::default()
                })
                .collect();
            scene.add_markers(&row, "yellow", 6.0);
        }
        let snapshot = shared.snapshot();

        let (width, height) = (256u32, 256u32);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let samples =
            crate::gpu::supported_sample_count(&gpu.adapter, format, crate::config::MSAA_SAMPLES);
        let mut renderer = Renderer::new(
            &gpu.device,
            &gpu.queue,
            format,
            samples,
            [snapshot.craft[0].style, snapshot.craft[1].style],
        );
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sky-marker-test-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        renderer.render_frame(
            &target.create_view(&Default::default()),
            (width, height),
            &snapshot,
            // Neither craft sets the `hud` flag, so no panel is drawn and no HUD
            // stroke can be counted as a marker pixel.
            crate::config::HUD_CORNERS,
        );
        let pixels = read_texture_rgba8(&gpu, &target, width, height).expect("readback");

        // Yellow is high red and green with low blue - neither the sky, the
        // grass, nor the gray craft matches it.
        let mut yellowish = 0u32;
        for px in pixels.chunks_exact(4) {
            let (r, g, b) = (px[0] as i32, px[1] as i32, px[2] as i32);
            if r > b + 40 && g > b + 40 {
                yellowish += 1;
            }
        }
        assert!(
            yellowish > 50,
            "expected yellow marker pixels, found {yellowish}"
        );
    }

    /// Renders a frame with craft B flying, and expects HUD pixels in the
    /// anchored corner and none in the opposite one - proving the screen-space
    /// HUD pipeline draws end to end (vertex buffer, vs_hud/fs_hud, alpha
    /// blending over the scene), lands where it was asked to, and takes craft
    /// B's color. Only craft B sets the `hud` flag, so the opposite-corner check
    /// answers "did craft B's panel leak?" rather than finding craft A's - and
    /// the flag reaching the GPU at all is what this proves end to end.
    /// Skips when no GPU adapter is available.
    #[test]
    fn hud_draws_in_the_anchored_corner() {
        let instance = GpuContext::new_instance();
        let gpu = match GpuContext::new(&instance, None) {
            Ok(gpu) => gpu,
            Err(e) if e.contains("adapter") => {
                eprintln!("SKIPPED: no GPU adapter available ({e})");
                return;
            }
            Err(e) => panic!("GPU init failed: {e}"),
        };

        // The HUD takes craft B's color, so give B one that appears nowhere
        // else: not the sky, the grass, or the gray craft A. Craft A keeps the
        // default flags, which is to say no panel.
        let craft = distant_craft();
        let mut craft_b = distant_craft();
        craft_b.color = "magenta".to_string();
        craft_b.flags.hud = true;
        let shared = Shared::new(&craft, &craft_b);
        {
            let mut scene = shared.scene.lock().unwrap();
            scene.camera = Location {
                z: 8.0,
                ..Location::default()
            };
            // Fly craft B east so the speed tape reads a real value rather than
            // the zero a motionless snapshot would give. Every update carries
            // the flags forward: they are per-update, so a bare `default()` here
            // would clear the `hud` flag B was built with and draw no panel.
            let flags = crate::types::CraftFlags {
                hud: true,
                ..Default::default()
            };
            let t0 = std::time::Instant::now();
            for i in 0..=20u32 {
                scene.craft[1].update_location_at(
                    Location {
                        x: -2000.0 + 5.0 * i as f64,
                        y: -2000.0,
                        z: 120.0,
                        ..Location::default()
                    },
                    flags,
                    t0 + std::time::Duration::from_millis(100) * i,
                );
            }
        }
        let snapshot = shared.snapshot();
        assert!(
            snapshot.craft[1].speed_mps > 10.0,
            "craft B should be moving"
        );

        // Big enough that the HUD's 2 px strokes stay 2 px: the panel scales
        // with the window height, and at a small size they would thin out to
        // faint antialiased smears no threshold could catch.
        let (width, height) = (1280u32, 720u32);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let samples =
            crate::gpu::supported_sample_count(&gpu.adapter, format, crate::config::MSAA_SAMPLES);
        let mut renderer = Renderer::new(
            &gpu.device,
            &gpu.queue,
            format,
            samples,
            [snapshot.craft[0].style, snapshot.craft[1].style],
        );
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sky-hud-test-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        renderer.render_frame(
            &target.create_view(&Default::default()),
            (width, height),
            &snapshot,
            crate::config::HUD_CORNERS,
        );
        let pixels = read_texture_rgba8(&gpu, &target, width, height).expect("readback");

        // Magenta blended at 0.85 lands near (211, 70, 190) over either the sky
        // or the grass. Requiring red and blue high with green low separates it
        // from every other hue in the frame.
        let hud_like = |px: &[u8]| px[0] > 150 && px[2] > 120 && px[1] < 110;
        let mut top_right = 0u32;
        let mut bottom_left = 0u32;
        for (i, px) in pixels.chunks_exact(4).enumerate() {
            if !hud_like(px) {
                continue;
            }
            let (x, y) = (i as u32 % width, i as u32 / width);
            if x > width / 2 && y < height / 2 {
                top_right += 1;
            }
            if x < width / 2 && y > height / 2 {
                bottom_left += 1;
            }
        }
        assert!(
            top_right > 200,
            "expected HUD pixels in the top right, found {top_right}"
        );
        assert_eq!(
            bottom_left, 0,
            "the HUD leaked into the opposite corner ({bottom_left} pixels)"
        );
    }

    /// Renders a frame with both craft given a panel, and expects each craft's
    /// ink in its own corner and none of it in the other's - proving the two
    /// panels reach the screen through one vertex buffer and one draw call
    /// without merging, which is the thing a shared vertex list could plausibly
    /// get wrong. Skips when no GPU adapter is available.
    #[test]
    fn both_hud_panels_draw_in_their_own_corners() {
        let instance = GpuContext::new_instance();
        let gpu = match GpuContext::new(&instance, None) {
            Ok(gpu) => gpu,
            Err(e) if e.contains("adapter") => {
                eprintln!("SKIPPED: no GPU adapter available ({e})");
                return;
            }
            Err(e) => panic!("GPU init failed: {e}"),
        };

        // Each panel takes its own craft's color, so give the two craft colors
        // that appear nowhere else in the frame and nowhere near each other:
        // yellow is red and green with no blue, magenta red and blue with no
        // green. Neither the sky nor the grass can be mistaken for either.
        let mut craft_a = distant_craft();
        craft_a.color = "yellow".to_string();
        craft_a.flags.hud = true;
        let mut craft_b = distant_craft();
        craft_b.color = "magenta".to_string();
        craft_b.flags.hud = true;
        let shared = Shared::new(&craft_a, &craft_b);
        {
            let mut scene = shared.scene.lock().unwrap();
            scene.camera = Location {
                z: 8.0,
                ..Location::default()
            };
        }
        let snapshot = shared.snapshot();

        // 1280x720 for the same reason as the single-panel test above: below it
        // the 2 px strokes thin into smears no threshold catches.
        let (width, height) = (1280u32, 720u32);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let samples =
            crate::gpu::supported_sample_count(&gpu.adapter, format, crate::config::MSAA_SAMPLES);
        let mut renderer = Renderer::new(
            &gpu.device,
            &gpu.queue,
            format,
            samples,
            [snapshot.craft[0].style, snapshot.craft[1].style],
        );
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sky-hud-pair-test-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        renderer.render_frame(
            &target.create_view(&Default::default()),
            (width, height),
            &snapshot,
            crate::config::HUD_CORNERS,
        );
        let pixels = read_texture_rgba8(&gpu, &target, width, height).expect("readback");

        // Blended at 0.85 over sky or grass, yellow keeps blue far below red and
        // green; magenta keeps green far below red and blue.
        let yellow_like = |px: &[u8]| px[0] > 150 && px[1] > 120 && px[2] < 110;
        let magenta_like = |px: &[u8]| px[0] > 150 && px[2] > 120 && px[1] < 110;
        let (mut a_left, mut a_right) = (0u32, 0u32);
        let (mut b_left, mut b_right) = (0u32, 0u32);
        for (i, px) in pixels.chunks_exact(4).enumerate() {
            let (x, y) = (i as u32 % width, i as u32 / width);
            if y >= height / 2 {
                continue;
            }
            let left = x < width / 2;
            if yellow_like(px) {
                if left {
                    a_left += 1;
                } else {
                    a_right += 1;
                }
            }
            if magenta_like(px) {
                if left {
                    b_left += 1;
                } else {
                    b_right += 1;
                }
            }
        }
        assert!(
            a_left > 200,
            "craft A's panel is missing from the top left ({a_left} px)"
        );
        assert!(
            b_right > 200,
            "craft B's panel is missing from the top right ({b_right} px)"
        );
        assert_eq!(a_right, 0, "craft A's ink reached craft B's corner");
        assert_eq!(b_left, 0, "craft B's ink reached craft A's corner");
    }
}

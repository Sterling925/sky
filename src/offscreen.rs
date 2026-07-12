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
            style: CraftStyle::Dart,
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
}

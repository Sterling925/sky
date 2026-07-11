//! Offscreen (windowless) rendering: one frame to an RGBA8 pixel buffer.
//!
//! Used for screenshots and for verifying the renderer on machines without a
//! display; requires only a GPU (or software Vulkan) — no window system.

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

    let instance = GpuContext::new_instance();
    let gpu = GpuContext::new(&instance, None)?;

    let shared = Shared::new(craft_a, craft_b);
    shared.scene.lock().unwrap().camera = *camera;
    let snapshot = shared.snapshot();

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    // 4x MSAA to match the window's output quality.
    let mut renderer = Renderer::new(
        &gpu.device,
        &gpu.queue,
        format,
        4,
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

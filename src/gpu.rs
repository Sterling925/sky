// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! wgpu instance/adapter/device initialization, shared by the windowed and
//! offscreen paths. All futures are resolved locally with `pollster` -- no
//! async runtime involved.

pub(crate) struct GpuContext {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl GpuContext {
    /// Creates the instance separately so a window surface can be created from
    /// it before adapter selection.
    pub fn new_instance() -> wgpu::Instance {
        // No display handle: only GLES needs one to present, and we target
        // Vulkan (the PRIMARY backends) on Linux.
        wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        })
    }

    /// Picks an adapter (preferring the discrete GPU) and opens a device.
    ///
    /// `compatible_surface` should be the window surface when rendering to a
    /// window, or `None` for offscreen rendering.
    pub fn new(
        instance: &wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<GpuContext, String> {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
            compatible_surface,
        }))
        .map_err(|e| format!("sky: no compatible GPU adapter: {e}"))?;

        // Opt into adapter-specific format features when available so higher
        // MSAA counts (e.g. 8x) are permitted; without it wgpu caps every
        // format at the WebGPU-guaranteed [1, 4]. Masking against the adapter's
        // features requests it only when supported, so request_device never
        // fails for asking for a feature this adapter lacks.
        let required_features =
            adapter.features() & wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sky-device"),
            required_features,
            ..Default::default()
        }))
        .map_err(|e| format!("sky: failed to open GPU device: {e}"))?;

        Ok(GpuContext {
            adapter,
            device,
            queue,
        })
    }
}

/// Largest supported MSAA sample count `<= desired` for `format` (minimum 1).
///
/// Requesting an unsupported sample count would panic at texture creation, so
/// callers resolve their desired count through this before building targets.
pub(crate) fn supported_sample_count(
    adapter: &wgpu::Adapter,
    format: wgpu::TextureFormat,
    desired: u32,
) -> u32 {
    let flags = adapter.get_texture_format_features(format).flags;
    [desired, 8, 4, 2, 1]
        .into_iter()
        .find(|&n| n <= desired && flags.sample_count_supported(n))
        .unwrap_or(1)
}

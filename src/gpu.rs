//! wgpu instance/adapter/device initialization, shared by the windowed and
//! offscreen paths. All futures are resolved locally with `pollster` — no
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

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sky-device"),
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

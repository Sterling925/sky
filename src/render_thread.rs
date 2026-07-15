// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! The background render thread: owns the winit event loop, the window, the
//! wgpu surface, and redraws continuously at the display refresh rate.
//!
//! Communication with the caller-facing [`crate::Sky`]:
//! - scene state comes in through [`Shared::snapshot`],
//! - init success/failure goes out once through an mpsc channel,
//! - window closure is signalled by [`Shared::set_closed`],
//! - `Sky::drop` requests exit via [`Shared::request_shutdown`].

use std::sync::Arc;
use std::sync::mpsc::Sender;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::config;
use crate::fly::{FlyCam, MoveKey};
use crate::gpu::GpuContext;
use crate::renderer::Renderer;
use crate::shared::Shared;

type InitSender = Sender<Result<(), String>>;

pub(crate) fn run(shared: Arc<Shared>, init_tx: InitSender) {
    // Whatever way this thread exits -- clean close, init failure, panic --
    // callers must see the window as closed.
    struct ClosedGuard(Arc<Shared>);
    impl Drop for ClosedGuard {
        fn drop(&mut self) {
            self.0.set_closed();
        }
    }
    let _guard = ClosedGuard(shared.clone());

    let event_loop = match build_event_loop() {
        Ok(el) => el,
        Err(e) => {
            let _ = init_tx.send(Err(format!("sky: failed to create event loop: {e}")));
            return;
        }
    };

    let mut app = App {
        shared,
        init_tx: Some(init_tx),
        gfx: None,
    };
    let result = event_loop.run_app(&mut app);
    if let (Err(e), Some(tx)) = (result, app.init_tx.take()) {
        // The loop died before init completed; report it to the caller
        // blocked in Sky::new.
        let _ = tx.send(Err(format!("sky: event loop failed: {e}")));
    }
}

/// Builds an event loop that may run off the main thread (Linux only).
fn build_event_loop() -> Result<EventLoop<()>, winit::error::EventLoopError> {
    let mut builder = EventLoop::builder();
    // Both platform extension traits define `with_any_thread`, so the calls
    // must be fully qualified. Both are set; only the active backend reads it.
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        use winit::platform::wayland::EventLoopBuilderExtWayland;
        use winit::platform::x11::EventLoopBuilderExtX11;
        EventLoopBuilderExtWayland::with_any_thread(&mut builder, true);
        EventLoopBuilderExtX11::with_any_thread(&mut builder, true);
    }
    builder.build()
}

struct App {
    shared: Arc<Shared>,
    /// Taken on the first init attempt so the result is sent exactly once.
    init_tx: Option<InitSender>,
    gfx: Option<Gfx>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return; // X11/Wayland only resume once, but be safe
        }
        event_loop.set_control_flow(ControlFlow::Poll);
        match Gfx::new(event_loop, &self.shared) {
            Ok(gfx) => {
                self.gfx = Some(gfx);
                if let Some(tx) = self.init_tx.take() {
                    let _ = tx.send(Ok(()));
                }
            }
            Err(e) => {
                if let Some(tx) = self.init_tx.take() {
                    let _ = tx.send(Err(e));
                }
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(gfx) = &mut self.gfx else { return };
        match event {
            WindowEvent::CloseRequested => {
                self.shared.set_closed();
                event_loop.exit();
            }
            WindowEvent::Resized(size) => gfx.resize(size),
            WindowEvent::RedrawRequested if !gfx.draw(&self.shared) => {
                self.shared.set_closed();
                event_loop.exit();
            }
            WindowEvent::KeyboardInput { event, .. } => gfx.keyboard(&self.shared, event),
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => gfx.capture_cursor(),
            WindowEvent::ModifiersChanged(mods) => gfx.fly.set_fast(mods.state().shift_key()),
            WindowEvent::Focused(false) => {
                // Key releases will not arrive while unfocused; drop the held
                // keys and the grab so nothing keeps moving in the background.
                gfx.release_cursor();
                gfx.fly.clear_keys();
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        let Some(gfx) = &mut self.gfx else { return };
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event
            && gfx.captured
        {
            gfx.ensure_takeover(&self.shared);
            gfx.fly.mouse_look(dx, dy);
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.shared.shutdown_requested() {
            event_loop.exit();
            return;
        }
        if let Some(gfx) = &self.gfx {
            gfx.window.request_redraw();
        }
    }
}

struct Gfx {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
    /// User fly camera; overrides the caller's camera once the user takes over.
    fly: FlyCam,
    /// Whether the cursor is currently grabbed and hidden for mouse look.
    captured: bool,
    /// Time of the previous frame, for fly-camera movement integration.
    last_frame: Instant,
}

impl Gfx {
    fn new(event_loop: &ActiveEventLoop, shared: &Shared) -> Result<Gfx, String> {
        let attrs = Window::default_attributes()
            .with_title("Sky")
            .with_inner_size(PhysicalSize::new(
                config::WINDOW_WIDTH,
                config::WINDOW_HEIGHT,
            ));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .map_err(|e| format!("sky: failed to create window: {e}"))?,
        );

        let instance = GpuContext::new_instance();
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("sky: failed to create surface: {e}"))?;
        let gpu = GpuContext::new(&instance, Some(&surface))?;

        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&gpu.adapter, size.width.max(1), size.height.max(1))
            .ok_or("sky: surface is not supported by the adapter".to_string())?;
        let caps = surface.get_capabilities(&gpu.adapter);
        if let Some(srgb) = caps.formats.iter().copied().find(|f| f.is_srgb()) {
            config.format = srgb;
        }
        config.present_mode = wgpu::PresentMode::Fifo; // vsync paces the loop
        surface.configure(&gpu.device, &config);

        let samples =
            crate::gpu::supported_sample_count(&gpu.adapter, config.format, config::MSAA_SAMPLES);
        let snapshot = shared.snapshot();
        let renderer = Renderer::new(
            &gpu.device,
            &gpu.queue,
            config.format,
            samples,
            [snapshot.craft[0].style, snapshot.craft[1].style],
        );

        Ok(Gfx {
            window,
            surface,
            config,
            device: gpu.device,
            queue: gpu.queue,
            renderer,
            fly: FlyCam::new(),
            captured: false,
            last_frame: Instant::now(),
        })
    }

    /// Routes a key event: Esc releases the cursor grab (the fly camera stays
    /// active); W/S/A/D/Q/E drive the fly camera, taking it over from the
    /// caller's camera on the first press.
    fn keyboard(&mut self, shared: &Shared, event: KeyEvent) {
        let PhysicalKey::Code(code) = event.physical_key else {
            return;
        };
        let pressed = event.state.is_pressed();
        if code == KeyCode::Escape {
            if pressed {
                self.release_cursor();
            }
            return;
        }
        let key = match code {
            KeyCode::KeyW => MoveKey::Forward,
            KeyCode::KeyS => MoveKey::Back,
            KeyCode::KeyA => MoveKey::Left,
            KeyCode::KeyD => MoveKey::Right,
            KeyCode::KeyQ => MoveKey::Down,
            KeyCode::KeyE => MoveKey::Up,
            _ => return,
        };
        if pressed {
            self.ensure_takeover(shared);
        }
        self.fly.set_key(key, pressed);
    }

    /// On the first user input, derives the fly camera's craft-relative pose
    /// from the camera the caller last published and craft B's location.
    fn ensure_takeover(&mut self, shared: &Shared) {
        if !self.fly.is_active() {
            let snap = shared.snapshot();
            self.fly.take_over(&snap.camera, &snap.craft[1].loc);
        }
    }

    /// Grabs and hides the cursor so raw mouse motion drives the view.
    fn capture_cursor(&mut self) {
        if self.captured {
            return;
        }
        let grabbed = self
            .window
            .set_cursor_grab(CursorGrabMode::Locked)
            // X11 does not support Locked; Confined plus raw device deltas
            // behaves the same for mouse look.
            .or_else(|_| self.window.set_cursor_grab(CursorGrabMode::Confined));
        if grabbed.is_ok() {
            self.window.set_cursor_visible(false);
            self.captured = true;
        }
    }

    /// Releases the cursor grab and shows the cursor again.
    fn release_cursor(&mut self) {
        if !self.captured {
            return;
        }
        let _ = self.window.set_cursor_grab(CursorGrabMode::None);
        self.window.set_cursor_visible(true);
        self.captured = false;
    }

    fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return; // minimized; keep the old config until restored
        }
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.device, &self.config);
    }

    /// Draws one frame. Returns `false` on unrecoverable surface errors.
    fn draw(&mut self, shared: &Shared) -> bool {
        use wgpu::CurrentSurfaceTexture::*;
        let (frame, reconfigure_after) = match self.surface.get_current_texture() {
            Success(frame) => (frame, false),
            Suboptimal(frame) => (frame, true),
            Timeout => return true, // skip this frame
            Occluded => {
                // Minimized/hidden: idle politely instead of spinning.
                std::thread::sleep(std::time::Duration::from_millis(30));
                return true;
            }
            Outdated | Lost => {
                self.surface.configure(&self.device, &self.config);
                return true;
            }
            Validation => return false,
        };

        let mut snapshot = shared.snapshot();
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f64();
        self.last_frame = now;
        if self.fly.is_active() {
            // The user has taken over: integrate movement and replace the
            // caller's camera with the pose flown relative to craft B.
            self.fly.step(dt);
            snapshot.camera = self.fly.camera(&snapshot.craft[1].loc);
        }
        let view = frame.texture.create_view(&Default::default());
        self.renderer.render_frame(
            &view,
            (self.config.width, self.config.height),
            &snapshot,
            config::HUD_CORNERS,
        );
        self.window.pre_present_notify();
        self.queue.present(frame);

        if reconfigure_after {
            self.surface.configure(&self.device, &self.config);
        }
        true
    }
}

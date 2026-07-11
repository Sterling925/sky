//! # Sky
//!
//! Renders a window showing two craft flying above a grassy field, in a simple
//! video-game style. The caller drives the game loop: call [`Sky::update`] with
//! new craft locations and [`Sky::render`] with a camera pose; this library only
//! displays.
//!
//! Rendering runs on a dedicated background thread that owns the window, so the
//! window stays live even if the caller stalls. The public API is fully
//! synchronous — no async runtime is required.
//!
//! ## Coordinate system
//!
//! The world is right-handed ENU: `+x` east, `+y` north, `+z` up (altitude).
//! Azimuth is compass degrees clockwise from true north; pitch is degrees above
//! level; roll is degrees, right-wing-down positive.
//!
//! Positions are `f64` but rendered at `f32` precision — accurate to roughly
//! tens of kilometres from the origin.
//!
//! ## Limitations
//!
//! At most one [`Sky`] may exist per process (the windowing system allows only
//! one event loop).

mod camera;
mod gpu;
mod mesh;
mod offscreen;
mod render_thread;
mod renderer;
mod shared;
mod types;

use std::sync::Arc;
use std::sync::mpsc::RecvTimeoutError;
use std::thread::JoinHandle;
use std::time::Duration;

use shared::Shared;

pub use offscreen::render_offscreen;
pub use types::{Craft, CraftMetrics, Location};

/// A window rendering two craft above a grassy field.
///
/// Created with [`Sky::new`]; the window closes when the `Sky` is dropped, and
/// all methods return `Err` after the user closes the window.
pub struct Sky {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Sky {
    /// Opens the window and starts the background render thread.
    ///
    /// Blocks until the window and GPU are initialized, and returns an error if
    /// that fails (e.g. no display available, no compatible GPU).
    pub fn new(craft_a: Craft, craft_b: Craft) -> Result<Sky, String> {
        let shared = Arc::new(Shared::new(&craft_a, &craft_b));
        let (init_tx, init_rx) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("sky-render".to_string())
            .spawn({
                let shared = shared.clone();
                move || render_thread::run(shared, init_tx)
            })
            .map_err(|e| format!("sky: failed to spawn render thread: {e}"))?;

        match init_rx.recv_timeout(Duration::from_secs(15)) {
            Ok(Ok(())) => Ok(Sky {
                shared,
                thread: Some(thread),
            }),
            Ok(Err(e)) => {
                let _ = thread.join();
                Err(e)
            }
            Err(RecvTimeoutError::Disconnected) => {
                // The thread died without reporting (e.g. a panic).
                let panic_msg = match thread.join() {
                    Err(payload) => payload
                        .downcast_ref::<&str>()
                        .map(|s| s.to_string())
                        .or_else(|| payload.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "unknown panic".to_string()),
                    Ok(()) => "thread exited silently".to_string(),
                };
                Err(format!("sky: render thread died during init: {panic_msg}"))
            }
            Err(RecvTimeoutError::Timeout) => {
                shared.request_shutdown();
                Err("sky: render thread failed to initialize within 15s".to_string())
            }
        }
    }

    /// Publishes new craft locations for the render thread's next frame.
    ///
    /// Non-blocking; the most recent values win. `flags` is a comma-separated
    /// list of visual specializers (currently `"autobank"`); unknown flags are
    /// ignored.
    pub fn update(
        &self,
        craft_a_location: Location,
        craft_a_flags: String,
        craft_b_location: Location,
        craft_b_flags: String,
    ) -> Result<(), String> {
        self.check_open()?;
        let mut scene = self.shared.scene.lock().unwrap();
        scene.craft[0].update_location(craft_a_location, &craft_a_flags);
        scene.craft[1].update_location(craft_b_location, &craft_b_flags);
        Ok(())
    }

    /// Publishes the camera pose for the render thread's next frame.
    ///
    /// Non-blocking; this does not synchronously draw a frame — the render
    /// thread redraws continuously at the display refresh rate.
    pub fn render(&self, camera_location: Location) -> Result<(), String> {
        self.check_open()?;
        self.shared.scene.lock().unwrap().camera = camera_location;
        Ok(())
    }

    /// Returns `false` once the user has closed the window (or the render
    /// thread has died).
    pub fn is_open(&self) -> bool {
        !self.shared.is_closed()
    }

    fn check_open(&self) -> Result<(), String> {
        if self.shared.is_closed() {
            Err("sky: window was closed".to_string())
        } else {
            Ok(())
        }
    }
}

impl Drop for Sky {
    fn drop(&mut self) {
        self.shared.request_shutdown();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

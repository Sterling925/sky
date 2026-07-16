// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! # Sky
//!
//! Renders a window showing two craft flying above a grassy field, in a simple
//! video-game style. The caller drives the game loop: call [`Sky::update`] with
//! new craft locations and [`Sky::render`] with a camera pose; this library only
//! displays. [`Sky::add_markers`] drops persistent arrow markers, e.g. to trace
//! the paths the craft took during a simulation.
//!
//! Rendering runs on a dedicated background thread that owns the window, so the
//! window stays live even if the caller stalls. The public API is fully
//! synchronous - no async runtime is required.
//!
//! ## Interactive fly camera
//!
//! The user can take over the camera and fly around FPS-style, e.g. after the
//! simulation has finished driving it. Pressing a movement key - or moving the
//! mouse while it is captured - takes control: from then on the camera ignores
//! [`Sky::render`] values and is flown relative to craft B's heading, so it
//! orbits and yaws with the craft as it turns (chase-cam style).
//!
//! Controls: click the window to capture the mouse (Esc releases it); mouse
//! look; `W`/`S` forward/back, `A`/`D` strafe, `Q`/`E` down/up; hold Shift to
//! move faster.
//!
//! ## Heads-up display
//!
//! A craft that sets [`CraftFlags::hud`] gets a fighter-jet style HUD panel,
//! drawn translucently in that craft's own [`color`](Craft::color) and anchored
//! in a corner of the window - craft A top left, craft B top right; edit
//! `config::HUD_CORNERS` to move either panel. The flag is per craft and
//! per-frame, so either panel can be switched on and off as the scene runs, and
//! a craft that never sets it never gets one. The color is what says which craft
//! a panel reports; the layout of the two is identical. Each shows scrolling
//! airspeed and altitude tapes either side of a pitch, roll, azimuth and range
//! readout.
//!
//! Altitude, pitch and azimuth come straight from the [`Location`] passed to
//! [`Sky::update`]. Three values are worth knowing about:
//!
//! - **Airspeed is derived**, by differencing the craft's position across
//!   successive [`Sky::update`] calls - there is no speed input. With no wind
//!   model, ground speed and airspeed are the same thing here. It is smoothed,
//!   so it lags a sharp acceleration by a few tenths of a second, and it reads
//!   zero until the craft has moved.
//! - **Roll is the roll that is drawn.** With [`CraftFlags::autobank`] set the
//!   supplied roll is discarded in favor of an inferred bank, and the panel
//!   reports that inferred value, so it always agrees with the picture.
//! - **Range needs a lock.** A panel's range is the straight-line distance to
//!   the other craft in meters, and it reads only while *that panel's own* craft
//!   has [`CraftFlags::lock`] set - the lock is what nominates the other craft
//!   as a target. So the two panels disagree when only one craft is locked on,
//!   even though the beam between them is drawn either way. With no lock the
//!   range reads `---`.
//!
//! ## Coordinate system
//!
//! The world is right-handed ENU: `+x` east, `+y` north, `+z` up (altitude).
//! Azimuth is compass degrees clockwise from true north; pitch is degrees above
//! level; roll is degrees, right-wing-down positive.
//!
//! Positions are `f64` but rendered at `f32` precision - accurate to roughly
//! tens of kilometres from the origin.
//!
//! ## Limitations
//!
//! At most one [`Sky`] may exist per process (the windowing system allows only
//! one event loop).

mod camera;
mod config;
mod fly;
mod gpu;
mod hud;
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
pub use types::{Craft, CraftFlags, CraftMetrics, CraftStyle, Location};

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
    /// Non-blocking; the most recent values win. Each craft's [`CraftFlags`]
    /// select per-frame visual specializers (autobank, lock, hud) and may change
    /// from call to call.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the window has been closed. A craft altitude below the
    /// ground (`z < 0.0`) is clamped up to `0.0` and still applied, but the
    /// call returns `Err` reporting that the Z position was not valid.
    pub fn update(
        &self,
        mut craft_a_location: Location,
        craft_a_flags: CraftFlags,
        mut craft_b_location: Location,
        craft_b_flags: CraftFlags,
    ) -> Result<(), String> {
        self.check_open()?;
        let below_ground = craft_a_location.clamp_to_ground() | craft_b_location.clamp_to_ground();
        {
            let mut scene = self.shared.scene.lock().unwrap();
            scene.craft[0].update_location(craft_a_location, craft_a_flags);
            scene.craft[1].update_location(craft_b_location, craft_b_flags);
        }
        if below_ground {
            return Err(
                "sky: craft Z below ground (z < 0.0) is not valid; clamped to 0.0".to_string(),
            );
        }
        Ok(())
    }

    /// Publishes the camera pose for the render thread's next frame.
    ///
    /// Non-blocking; this does not synchronously draw a frame - the render
    /// thread redraws continuously at the display refresh rate.
    ///
    /// Once the user takes over the camera in the window (see the crate docs
    /// on the interactive fly camera), subsequent camera values are ignored;
    /// the call still succeeds.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the window has been closed. A camera altitude below the
    /// ground (`z < 0.0`) is clamped up to `0.0` and still applied, but the
    /// call returns `Err` reporting that the Z position was not valid.
    pub fn render(&self, mut camera_location: Location) -> Result<(), String> {
        self.check_open()?;
        let below_ground = camera_location.clamp_to_ground();
        self.shared.scene.lock().unwrap().camera = camera_location;
        if below_ground {
            return Err(
                "sky: camera Z below ground (z < 0.0) is not valid; clamped to 0.0".to_string(),
            );
        }
        Ok(())
    }

    /// Adds persistent arrow markers to the scene.
    ///
    /// Draws a 3D arrow of length `size` (meters) centered on each location's
    /// `x`/`y`/`z` (meters, ENU world frame), pointing along the location's
    /// nose direction (pitch/azimuth/roll, the same convention as the craft).
    /// Markers accumulate across calls and are never removed for the lifetime
    /// of the `Sky` - intended for visualizing the paths craft took during a
    /// simulation. `color` follows the same convention as [`Craft::color`].
    /// Non-blocking.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the window has been closed, if `size` is not finite
    /// and positive, or if any location field is not finite. A marker altitude
    /// below the ground (`z < 0.0`) is clamped up to `0.0` and the marker is
    /// still added, but the call returns `Err` reporting an invalid Z position.
    pub fn add_markers(
        &self,
        mut positions: Vec<Location>,
        color: String,
        size: f64,
    ) -> Result<(), String> {
        self.check_open()?;
        if !(size.is_finite() && size > 0.0) {
            return Err(format!(
                "sky: marker size must be finite and positive, got {size}"
            ));
        }
        let finite = |l: &Location| [l.x, l.y, l.z, l.p, l.a, l.r].iter().all(|v| v.is_finite());
        if !positions.iter().all(finite) {
            return Err("sky: marker locations must be finite".to_string());
        }
        let mut below_ground = false;
        for loc in positions.iter_mut() {
            below_ground |= loc.clamp_to_ground();
        }
        {
            let mut scene = self.shared.scene.lock().unwrap();
            scene.add_markers(&positions, &color, size);
        }
        if below_ground {
            return Err(
                "sky: marker Z below ground (z < 0.0) is not valid; clamped to 0.0".to_string(),
            );
        }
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

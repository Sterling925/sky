// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! FPS-style fly camera, posed relative to craft B's heading frame.
//!
//! The camera stays under the simulation's control (via `Sky::render`) until
//! the user presses a movement key or moves the captured mouse; from then on
//! [`FlyCam`] owns the camera. Its pose is stored relative to craft B's
//! heading (azimuth) frame, chase-cam style: the position offset and the view
//! azimuth are both held in that frame, so when craft B turns the camera
//! orbits around it and yaws with it, keeping the same view of the craft.
//! Craft B's pitch and roll are ignored (the camera never tilts with the
//! craft); camera pitch is user-controlled and camera roll is always zero.
//!
//! This module is pure math with no winit types - the render thread
//! translates key codes into [`MoveKey`] values - so it unit-tests cleanly.

use glam::DVec3;

use crate::types::Location;

#[cfg(test)]
mod test;

/// Movement speed with no modifier held, meters per second.
pub const BASE_SPEED: f64 = 10.0;
/// Speed multiplier while Shift is held.
pub const FAST_MULTIPLIER: f64 = 5.0;
/// View rotation per count of raw mouse delta, degrees.
pub const MOUSE_SENSITIVITY: f64 = 0.1;
/// Pitch clamp, degrees; just under straight up/down so the horizontal
/// forward direction used by W/S stays well defined.
pub const PITCH_LIMIT: f64 = 89.9;
/// Longest time step integrated per frame, seconds; avoids a position jump
/// after a stall (e.g. the window was minimized).
pub const MAX_DT: f64 = 0.1;

/// A movement control the user can hold down (the W S A D Q E keys).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoveKey {
    /// W: along the view's horizontal forward.
    Forward,
    /// S: opposite [`MoveKey::Forward`].
    Back,
    /// A: strafe left.
    Left,
    /// D: strafe right.
    Right,
    /// Q: straight down (world -z).
    Down,
    /// E: straight up (world +z).
    Up,
}

/// Count of [`MoveKey`] variants, sizing the held-key array.
const MOVE_KEYS: usize = 6;

/// User-flown camera pose, relative to craft B's heading frame.
///
/// Starts inactive; [`FlyCam::take_over`] captures the pose the simulation
/// last published and activates the camera. Once active it never hands
/// control back.
pub struct FlyCam {
    active: bool,
    /// Which movement keys are currently held, indexed by `MoveKey as usize`.
    held: [bool; MOVE_KEYS],
    /// Shift held: multiply speed by [`FAST_MULTIPLIER`].
    fast: bool,
    /// Camera position minus craft B position, in craft B's heading frame.
    offset: DVec3,
    /// Camera azimuth minus craft B azimuth, degrees in `[0, 360)`.
    rel_az: f64,
    /// Absolute camera pitch, degrees, clamped to +/-[`PITCH_LIMIT`].
    pitch: f64,
}

impl FlyCam {
    /// An inactive camera; the simulation keeps control until
    /// [`FlyCam::take_over`] is called.
    pub fn new() -> FlyCam {
        FlyCam {
            active: false,
            held: [false; MOVE_KEYS],
            fast: false,
            offset: DVec3::ZERO,
            rel_az: 0.0,
            pitch: 0.0,
        }
    }

    /// Whether the user has taken over the camera.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Takes over from the simulation camera: derives the pose relative to
    /// craft B's heading frame from the current world camera and craft B
    /// poses. No-op when already active.
    pub fn take_over(&mut self, camera: &Location, craft_b: &Location) {
        if self.active {
            return;
        }
        let world_offset = DVec3::new(
            camera.x - craft_b.x,
            camera.y - craft_b.y,
            camera.z - craft_b.z,
        );
        self.offset = to_heading_frame(world_offset, craft_b.a);
        self.rel_az = wrap_az(camera.a - craft_b.a);
        self.pitch = camera.p.clamp(-PITCH_LIMIT, PITCH_LIMIT);
        self.active = true;
    }

    /// Records a movement key being held or released. Ignored while inactive.
    pub fn set_key(&mut self, key: MoveKey, pressed: bool) {
        if self.active {
            self.held[key as usize] = pressed;
        }
    }

    /// Sets the speed modifier (Shift held).
    pub fn set_fast(&mut self, fast: bool) {
        self.fast = fast;
    }

    /// Releases all held keys. Call on window focus loss, where the matching
    /// key-release events will never arrive.
    pub fn clear_keys(&mut self) {
        self.held = [false; MOVE_KEYS];
    }

    /// Applies a raw mouse delta (`+dx` right, `+dy` down, winit's raw device
    /// convention): right turns the view clockwise (azimuth increases), up
    /// raises pitch. Ignored while inactive.
    pub fn mouse_look(&mut self, dx: f64, dy: f64) {
        if !self.active {
            return;
        }
        self.rel_az = wrap_az(self.rel_az + dx * MOUSE_SENSITIVITY);
        self.pitch = (self.pitch - dy * MOUSE_SENSITIVITY).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    }

    /// Integrates the held movement keys over `dt` seconds (clamped to
    /// [`MAX_DT`]). No-op while inactive.
    ///
    /// All motion is computed directly in craft B's heading frame: the frame
    /// differs from world space only by a rotation about `z`, so world up is
    /// frame up and speeds are preserved.
    pub fn step(&mut self, dt: f64) {
        if !self.active {
            return;
        }
        let dt = dt.clamp(0.0, MAX_DT);
        let (s, c) = self.rel_az.to_radians().sin_cos();
        // Compass direction `rel_az` in the heading frame, horizontal by
        // construction (this is the FPS convention for W/S).
        let forward = DVec3::new(s, c, 0.0);
        let right = DVec3::new(c, -s, 0.0);

        let axis = |pos: MoveKey, neg: MoveKey| -> f64 {
            (self.held[pos as usize] as i8 - self.held[neg as usize] as i8) as f64
        };
        let dir = forward * axis(MoveKey::Forward, MoveKey::Back)
            + right * axis(MoveKey::Right, MoveKey::Left)
            + DVec3::Z * axis(MoveKey::Up, MoveKey::Down);
        if dir == DVec3::ZERO {
            return;
        }
        // Normalize so diagonals are no faster than a single key.
        let speed = BASE_SPEED * if self.fast { FAST_MULTIPLIER } else { 1.0 };
        self.offset += dir.normalize() * speed * dt;
        debug_assert!(self.offset.is_finite(), "fly offset {:?}", self.offset);
    }

    /// The world-space camera pose given craft B's current location. Only
    /// craft B's position and azimuth are read; its pitch and roll do not
    /// affect the camera. Must not be called while inactive.
    pub fn camera(&self, craft_b: &Location) -> Location {
        debug_assert!(self.active, "camera() on an inactive FlyCam");
        let world_offset = from_heading_frame(self.offset, craft_b.a);
        Location {
            x: craft_b.x + world_offset.x,
            y: craft_b.y + world_offset.y,
            z: craft_b.z + world_offset.z,
            p: self.pitch,
            a: wrap_az(craft_b.a + self.rel_az),
            r: 0.0,
        }
    }
}

/// Heading frame -> world: rotate about `+z` by `-az` (the same yaw sense as
/// `camera::pose_quat`, where azimuth is compass degrees clockwise from
/// north).
fn from_heading_frame(v: DVec3, az_deg: f64) -> DVec3 {
    let (s, c) = az_deg.to_radians().sin_cos();
    DVec3::new(v.x * c + v.y * s, -v.x * s + v.y * c, v.z)
}

/// World -> heading frame: inverse of [`from_heading_frame`].
fn to_heading_frame(v: DVec3, az_deg: f64) -> DVec3 {
    let (s, c) = az_deg.to_radians().sin_cos();
    DVec3::new(v.x * c - v.y * s, v.x * s + v.y * c, v.z)
}

/// Wraps degrees into `[0, 360)`.
fn wrap_az(deg: f64) -> f64 {
    deg.rem_euclid(360.0)
}

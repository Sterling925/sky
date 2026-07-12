// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! State shared between the caller-facing API and the render thread.
//!
//! The scene is a mutex-guarded latest-value snapshot: `update()`/`render()`
//! overwrite it, and the render thread copies a small [`SceneSnapshot`] out
//! each frame. Neither side holds the lock across GPU or windowing calls.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::camera;
use crate::types::{Craft, CraftFlags, CraftMetrics, CraftStyle, Location, parse_color};

/// Autobank's smoothing time constant for the observed azimuth rate.
const AZ_RATE_TAU_S: f64 = 0.4;
/// Cosmetic bank angle limit, degrees.
const MAX_BANK_DEG: f64 = 60.0;
const GRAVITY: f64 = 9.81;

pub(crate) struct Shared {
    pub scene: Mutex<SceneState>,
    /// Set by the render thread: window closed, GPU lost, or panic.
    closed: AtomicBool,
    /// Set by `Sky::drop`; the render thread polls it every frame.
    shutdown: AtomicBool,
}

impl Shared {
    pub fn new(craft_a: &Craft, craft_b: &Craft) -> Shared {
        Shared {
            scene: Mutex::new(SceneState {
                craft: [CraftState::new(craft_a), CraftState::new(craft_b)],
                camera: Location::default(),
                markers: Arc::new(Vec::new()),
                marker_gen: 0,
            }),
            closed: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
        }
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    pub fn set_closed(&self) {
        self.closed.store(true, Ordering::SeqCst);
    }

    pub fn request_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
    }

    pub fn shutdown_requested(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst)
    }

    /// Copies out what the renderer needs for one frame (brief lock).
    pub fn snapshot(&self) -> SceneSnapshot {
        let scene = self.scene.lock().unwrap();
        SceneSnapshot {
            craft: [scene.craft[0].snapshot(), scene.craft[1].snapshot()],
            camera: scene.camera,
            markers: scene.markers.clone(),
            marker_gen: scene.marker_gen,
        }
    }
}

pub(crate) struct SceneState {
    pub craft: [CraftState; 2],
    pub camera: Location,
    /// All path markers added so far; replaced wholesale on append so
    /// snapshots already taken keep seeing a consistent set.
    pub markers: Arc<Vec<MarkerInstance>>,
    /// Bumped on every append; the renderer re-uploads only when it changes.
    pub marker_gen: u64,
}

impl SceneState {
    /// Appends one batch of arrow markers; existing markers are kept forever.
    pub fn add_markers(&mut self, locations: &[Location], color: &str, size: f64) {
        debug_assert!(size.is_finite() && size > 0.0, "marker size {size}");
        if locations.is_empty() {
            return;
        }
        let color = parse_color(color);
        let mut markers = Vec::with_capacity(self.markers.len() + locations.len());
        markers.extend_from_slice(&self.markers);
        for loc in locations {
            markers.push(MarkerInstance {
                position: camera::position(loc).to_array(),
                scale: size as f32,
                rotation: camera::pose_quat(loc).to_array(),
                color,
                _pad: 0.0,
            });
        }
        self.markers = Arc::new(markers);
        self.marker_gen += 1;
    }
}

/// One arrow marker, laid out exactly as the per-instance vertex data the
/// `vs_marker` shader consumes (three Float32x4 attributes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MarkerInstance {
    /// World position of the arrow's center, meters ENU.
    pub position: [f32; 3],
    /// Uniform scale; equals the arrow length because the mesh is unit length.
    pub scale: f32,
    /// Pose quaternion (xyzw) rotating model space into world space.
    pub rotation: [f32; 4],
    /// Linear RGB color.
    pub color: [f32; 3],
    /// Padding out to a vec4 attribute boundary.
    pub _pad: f32,
}

/// One connector line (a "lock" beam), laid out exactly as the per-instance
/// vertex data the `vs_line` shader consumes (three Float32x4 attributes, the
/// same layout as [`MarkerInstance`] so the vertex buffer layout is shared).
///
/// The line mesh is a unit-length `+y` cylinder of fixed radius; the shader
/// scales its length by `center_len.w`, rotates it by `rotation`, and centers
/// it at `center_len.xyz`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct LineInstance {
    /// World position of the beam's center (xyz, meters ENU) and its length (w).
    pub center_len: [f32; 4],
    /// Quaternion (xyzw) rotating the mesh's `+y` axis to the beam direction.
    pub rotation: [f32; 4],
    /// Linear RGB color (xyz) and opacity (w).
    pub color: [f32; 4],
}

/// Live state of one craft, plus visual parameters precomputed from [`Craft`].
pub(crate) struct CraftState {
    loc: Location,
    flags: CraftFlags,
    az_rate_ema_deg_s: f64,
    last_update: Option<Instant>,
    metrics: CraftMetrics,
    style: CraftStyle,
    color: [f32; 3],
    scale: f32,
    glow: f32,
    #[allow(dead_code)] // reserved for future on-screen labels
    name: String,
}

impl CraftState {
    pub fn new(craft: &Craft) -> CraftState {
        CraftState {
            loc: craft.location,
            flags: craft.flags,
            az_rate_ema_deg_s: 0.0,
            last_update: None,
            metrics: craft.metrics,
            style: craft.style,
            color: parse_color(&craft.color),
            scale: mass_scale(craft.metrics.mass),
            glow: thrust_glow(&craft.metrics),
            name: craft.name.clone(),
        }
    }

    pub fn update_location(&mut self, loc: Location, flags: CraftFlags) {
        self.update_location_at(loc, flags, Instant::now());
    }

    fn update_location_at(&mut self, loc: Location, flags: CraftFlags, now: Instant) {
        if let Some(last) = self.last_update {
            let dt = now.duration_since(last).as_secs_f64();
            if dt > 0.0 {
                let raw_rate = wrap_deg(loc.a - self.loc.a) / dt;
                let max = self.metrics.rate_of_turn.abs();
                let rate = raw_rate.clamp(-max, max);
                let alpha = (dt / AZ_RATE_TAU_S).clamp(0.0, 1.0);
                self.az_rate_ema_deg_s += (rate - self.az_rate_ema_deg_s) * alpha;
            }
        }
        self.loc = loc;
        self.flags = flags;
        self.last_update = Some(now);
    }

    /// The roll angle to render: the caller's roll, unless the craft has the
    /// `autobank` flag, in which case a cosmetic coordinated-turn bank is
    /// inferred from the smoothed azimuth rate.
    fn display_roll(&self) -> f64 {
        if !self.flags.autobank {
            return self.loc.r;
        }
        let omega = self.az_rate_ema_deg_s.to_radians();
        (self.metrics.cruz_speed * omega / GRAVITY)
            .atan()
            .to_degrees()
            .clamp(-MAX_BANK_DEG, MAX_BANK_DEG)
    }

    fn snapshot(&self) -> CraftSnapshot {
        CraftSnapshot {
            loc: Location {
                r: self.display_roll(),
                ..self.loc
            },
            style: self.style,
            color: self.color,
            scale: self.scale,
            glow: self.glow,
            lock: self.flags.lock,
        }
    }
}

/// What the renderer needs to draw one craft; roll already resolved.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CraftSnapshot {
    pub loc: Location,
    pub style: CraftStyle,
    pub color: [f32; 3],
    pub scale: f32,
    pub glow: f32,
    /// Whether this craft has the `lock` flag set (draws a connector line).
    pub lock: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct SceneSnapshot {
    pub craft: [CraftSnapshot; 2],
    pub camera: Location,
    pub markers: Arc<Vec<MarkerInstance>>,
    pub marker_gen: u64,
}

/// Wraps an angle difference to [-180, 180), so 359° -> 1° reads as +2°.
fn wrap_deg(d: f64) -> f64 {
    (d + 180.0).rem_euclid(360.0) - 180.0
}

/// Model scale from mass: 1.0 at 1000 kg, cube-root growth, clamped.
fn mass_scale(mass: f64) -> f32 {
    ((mass / 1000.0).cbrt() as f32).clamp(0.5, 3.0)
}

/// Engine glow intensity from thrust-to-weight ratio.
fn thrust_glow(m: &CraftMetrics) -> f32 {
    let weight = m.mass * GRAVITY;
    if weight <= 0.0 {
        return 0.0;
    }
    ((m.max_thrust / weight - 0.3) as f32).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const AUTOBANK: CraftFlags = CraftFlags {
        autobank: true,
        lock: false,
    };
    const NO_FLAGS: CraftFlags = CraftFlags {
        autobank: false,
        lock: false,
    };

    fn test_craft(flags: CraftFlags) -> Craft {
        Craft {
            location: Location::default(),
            metrics: CraftMetrics {
                mass: 1000.0,
                max_thrust: 13_000.0,
                drag_coefficient: 0.3,
                cruz_speed: 60.0,
                rate_of_turn: 20.0,
            },
            name: "test".into(),
            style: CraftStyle::Plane,
            color: "red".into(),
            flags,
        }
    }

    fn at(a_deg: f64) -> Location {
        Location {
            a: a_deg,
            ..Location::default()
        }
    }

    #[test]
    fn wrap_deg_handles_wraparound() {
        assert_eq!(wrap_deg(2.0), 2.0);
        assert_eq!(wrap_deg(-358.0), 2.0); // 359° -> 1° crossing north
        assert_eq!(wrap_deg(358.0), -2.0); // 1° -> 359° crossing north
        // Exactly 180° is direction-ambiguous; magnitude is what matters.
        assert_eq!(wrap_deg(180.0).abs(), 180.0);
        assert_eq!(wrap_deg(-180.0).abs(), 180.0);
        assert_eq!(wrap_deg(720.0), 0.0);
    }

    #[test]
    fn autobank_banks_into_a_right_turn_including_wraparound() {
        let mut c = CraftState::new(&test_craft(AUTOBANK));
        let t0 = Instant::now();
        // Heading crosses north: 358 -> 359 -> 0 -> 1, a steady right turn.
        c.update_location_at(at(358.0), AUTOBANK, t0);
        for (i, heading) in [359.0, 0.0, 1.0, 2.0].iter().enumerate() {
            let t = t0 + Duration::from_millis(100 * (i as u64 + 1));
            c.update_location_at(at(*heading), AUTOBANK, t);
        }
        let roll = c.display_roll();
        assert!(roll > 5.0, "right turn should bank right, got {roll}");
        assert!(roll <= MAX_BANK_DEG);
    }

    #[test]
    fn autobank_rate_is_clamped_by_rate_of_turn() {
        let mut c = CraftState::new(&test_craft(AUTOBANK));
        let t0 = Instant::now();
        c.update_location_at(at(0.0), AUTOBANK, t0);
        // An absurd 170°-in-100ms turn must clamp to rate_of_turn (20°/s).
        for i in 1..=20u64 {
            let heading = wrap_deg(170.0 * i as f64);
            c.update_location_at(at(heading), AUTOBANK, t0 + Duration::from_millis(100 * i));
        }
        let max_expected = (60.0 * 20f64.to_radians() / GRAVITY).atan().to_degrees() + 1e-6;
        assert!(
            c.display_roll() <= max_expected,
            "roll {} exceeds clamped bank {max_expected}",
            c.display_roll()
        );
    }

    #[test]
    fn without_autobank_caller_roll_is_authoritative() {
        let mut c = CraftState::new(&test_craft(NO_FLAGS));
        let t0 = Instant::now();
        c.update_location_at(at(0.0), NO_FLAGS, t0);
        c.update_location_at(
            Location {
                a: 5.0,
                r: -12.5,
                ..Location::default()
            },
            NO_FLAGS,
            t0 + Duration::from_millis(100),
        );
        assert_eq!(c.display_roll(), -12.5);
    }

    #[test]
    fn flags_can_change_per_update() {
        let mut c = CraftState::new(&test_craft(AUTOBANK));
        c.update_location(
            Location {
                r: 30.0,
                ..Location::default()
            },
            NO_FLAGS,
        );
        assert_eq!(c.display_roll(), 30.0, "flag cleared: caller roll wins");
    }

    #[test]
    fn mass_scale_and_glow_are_clamped() {
        assert_eq!(mass_scale(1000.0), 1.0);
        assert_eq!(mass_scale(1.0), 0.5);
        assert_eq!(mass_scale(1e9), 3.0);
        let m = test_craft(NO_FLAGS).metrics;
        let g = thrust_glow(&m);
        assert!(g > 0.0 && g <= 1.0, "glow {g}");
        assert_eq!(
            thrust_glow(&CraftMetrics {
                max_thrust: 0.0,
                ..m
            }),
            0.0
        );
        assert_eq!(thrust_glow(&CraftMetrics { mass: 0.0, ..m }), 0.0);
    }

    #[test]
    fn snapshot_carries_latest_state() {
        let shared = Shared::new(&test_craft(AUTOBANK), &test_craft(NO_FLAGS));
        {
            let mut scene = shared.scene.lock().unwrap();
            scene.craft[1].update_location(
                Location {
                    x: 5.0,
                    z: 100.0,
                    ..Location::default()
                },
                NO_FLAGS,
            );
            scene.camera = Location {
                y: -50.0,
                z: 20.0,
                ..Location::default()
            };
        }
        let snap = shared.snapshot();
        assert_eq!(snap.craft[1].loc.x, 5.0);
        assert_eq!(snap.craft[1].loc.z, 100.0);
        assert_eq!(snap.camera.y, -50.0);
        assert_eq!(snap.craft[0].style, CraftStyle::Plane);
    }

    // The `lock` flag rides through into the snapshot the renderer sees, and
    // tracks the latest per-update flags (it can be set and later cleared).
    #[test]
    fn snapshot_carries_lock_flag() {
        let lock = CraftFlags {
            autobank: false,
            lock: true,
        };
        let shared = Shared::new(&test_craft(lock), &test_craft(NO_FLAGS));
        let snap = shared.snapshot();
        assert!(snap.craft[0].lock);
        assert!(!snap.craft[1].lock);

        shared.scene.lock().unwrap().craft[0].update_location(Location::default(), NO_FLAGS);
        assert!(
            !shared.snapshot().craft[0].lock,
            "cleared flag must propagate"
        );
    }

    #[test]
    fn marker_instance_matches_gpu_vertex_layout() {
        // The instance buffer is uploaded with bytemuck::cast_slice, so the
        // struct must be exactly three Float32x4 attributes with no padding.
        assert_eq!(size_of::<MarkerInstance>(), 48);
    }

    #[test]
    fn add_markers_appends_and_bumps_generation() {
        let shared = Shared::new(&test_craft(NO_FLAGS), &test_craft(NO_FLAGS));
        let px = |x: f64| Location {
            x,
            ..Location::default()
        };
        {
            let mut scene = shared.scene.lock().unwrap();
            assert_eq!(scene.marker_gen, 0);
            scene.add_markers(&[px(1.0), px(2.0), px(3.0)], "red", 2.0);
            assert_eq!(scene.markers.len(), 3);
            assert_eq!(scene.marker_gen, 1);
        }
        // A snapshot taken now must keep seeing 3 markers even after more
        // are appended (the Vec behind the Arc is never mutated in place).
        let snap = shared.snapshot();
        {
            let mut scene = shared.scene.lock().unwrap();
            scene.add_markers(&[px(4.0), px(5.0)], "blue", 2.0);
            assert_eq!(scene.markers.len(), 5);
            assert_eq!(scene.marker_gen, 2);
        }
        assert_eq!(snap.markers.len(), 3);
        assert_eq!(snap.marker_gen, 1);
        assert_eq!(shared.snapshot().markers.len(), 5);
    }

    #[test]
    fn markers_resolve_color_size_and_pose() {
        let shared = Shared::new(&test_craft(NO_FLAGS), &test_craft(NO_FLAGS));
        let loc = Location {
            x: 10.0,
            y: -20.0,
            z: 30.0,
            p: 15.0,
            a: 90.0,
            r: -5.0,
        };
        let mut scene = shared.scene.lock().unwrap();
        scene.add_markers(&[loc], "green", 3.5);
        let m = scene.markers[0];
        assert_eq!(m.position, [10.0, -20.0, 30.0]);
        assert_eq!(m.scale, 3.5);
        assert_eq!(m.color, parse_color("green"));
        // Orientation must match the craft pose convention exactly.
        assert_eq!(m.rotation, camera::pose_quat(&loc).to_array());
    }

    #[test]
    fn empty_marker_batch_is_a_noop() {
        let shared = Shared::new(&test_craft(NO_FLAGS), &test_craft(NO_FLAGS));
        let mut scene = shared.scene.lock().unwrap();
        scene.add_markers(&[], "red", 1.0);
        assert!(scene.markers.is_empty());
        assert_eq!(scene.marker_gen, 0);
    }

    #[test]
    fn closed_and_shutdown_flags() {
        let shared = Shared::new(&test_craft(NO_FLAGS), &test_craft(NO_FLAGS));
        assert!(!shared.is_closed());
        assert!(!shared.shutdown_requested());
        shared.set_closed();
        shared.request_shutdown();
        assert!(shared.is_closed());
        assert!(shared.shutdown_requested());
    }
}

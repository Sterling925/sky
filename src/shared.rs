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
/// Smoothing time constant for the observed speed.
const SPEED_TAU_S: f64 = 0.4;
/// Shortest interval the speed estimate measures over, seconds; below this,
/// timer jitter dominates the measurement. See [`CraftState::update_speed`].
const MIN_SPEED_DT: f64 = 0.05;
/// How long the speed estimate waits for the craft to move before accepting
/// that it has genuinely stopped, seconds. See [`CraftState::update_speed`].
const SPEED_STALL_DT: f64 = 0.5;
/// A measured speed above this multiple of the craft's cruise speed is taken to
/// be a teleport rather than flight, and is capped.
const TELEPORT_FACTOR: f64 = 3.0;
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
    /// Smoothed speed, meters/second, differentiated from the locations the
    /// caller supplies. See [`CraftState::update_speed`].
    speed_ema_mps: f64,
    /// The position and time the current speed sample is measured from.
    speed_ref: Option<(Location, Instant)>,
    metrics: CraftMetrics,
    style: CraftStyle,
    color: [f32; 3],
    scale: f32,
    glow: f32,
}

impl CraftState {
    pub fn new(craft: &Craft) -> CraftState {
        CraftState {
            loc: craft.location,
            flags: craft.flags,
            az_rate_ema_deg_s: 0.0,
            last_update: None,
            speed_ema_mps: 0.0,
            speed_ref: None,
            metrics: craft.metrics,
            style: craft.style,
            color: parse_color(&craft.color),
            scale: mass_scale(craft.metrics.mass),
            glow: thrust_glow(&craft.metrics),
        }
    }

    pub fn update_location(&mut self, loc: Location, flags: CraftFlags) {
        self.update_location_at(loc, flags, Instant::now());
    }

    pub(crate) fn update_location_at(&mut self, loc: Location, flags: CraftFlags, now: Instant) {
        if let Some(last) = self.last_update {
            let dt = now.duration_since(last).as_secs_f64();
            if dt > 0.0 {
                let raw_rate = wrap_deg(loc.a - self.loc.a) / dt;
                let max = self.metrics.rate_of_turn.abs();
                let rate = raw_rate.clamp(-max, max);
                let alpha = (dt / AZ_RATE_TAU_S).clamp(0.0, 1.0);
                // `Sky::update` does not reject non-finite locations, and one
                // folded into the average would poison it permanently.
                if rate.is_finite() {
                    self.az_rate_ema_deg_s += (rate - self.az_rate_ema_deg_s) * alpha;
                }
            }
        }
        self.update_speed(&loc, now);
        self.loc = loc;
        self.flags = flags;
        self.last_update = Some(now);
    }

    /// Updates the speed estimate from how far the craft has moved since the
    /// reference sample, in 3D (so a climb counts).
    ///
    /// The estimate is deliberately decoupled from how often the caller calls
    /// [`Sky::update`](crate::Sky::update), which need not match how often it
    /// steps its simulation. A caller polling faster than it steps repeats the
    /// same location, and taking those repeats at face value would feed a
    /// stream of zero-length deltas into the average and drag it well below the
    /// true speed. So a repeated location is ignored rather than measured -
    /// until [`SPEED_STALL_DT`] passes, at which point the craft really has
    /// stopped and the estimate is allowed to fall to zero.
    fn update_speed(&mut self, loc: &Location, now: Instant) {
        let Some((ref_loc, ref_at)) = self.speed_ref else {
            self.speed_ref = Some((*loc, now));
            return;
        };
        let dt = now.duration_since(ref_at).as_secs_f64();
        if dt < MIN_SPEED_DT {
            return;
        }
        let (dx, dy, dz) = (loc.x - ref_loc.x, loc.y - ref_loc.y, loc.z - ref_loc.z);
        let moved = dx != 0.0 || dy != 0.0 || dz != 0.0;
        if !moved && dt < SPEED_STALL_DT {
            return;
        }
        let raw = (dx * dx + dy * dy + dz * dz).sqrt() / dt;
        // Check finiteness before capping: `f64::min` returns the *other*
        // operand when one is NaN, which would silently turn a NaN sample into
        // the cap instead of discarding it.
        if raw.is_finite() {
            // cruz_speed is a cruise figure rather than a maximum, and is never
            // validated, so only cap when it is a usable reference. Clamping to
            // cruz_speed itself would pin a craft that is simply flying fast.
            let raw = if self.metrics.cruz_speed > 0.0 {
                raw.min(TELEPORT_FACTOR * self.metrics.cruz_speed)
            } else {
                raw
            };
            let alpha = (dt / SPEED_TAU_S).clamp(0.0, 1.0);
            self.speed_ema_mps += (raw - self.speed_ema_mps) * alpha;
        }
        self.speed_ref = Some((*loc, now));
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
            hud: self.flags.hud,
            speed_mps: self.speed_ema_mps,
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
    /// Whether this craft has the `hud` flag set (draws its HUD panel).
    pub hud: bool,
    /// Smoothed speed, meters/second, derived from successive locations. With
    /// no wind model this is both ground speed and airspeed.
    pub speed_mps: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct SceneSnapshot {
    pub craft: [CraftSnapshot; 2],
    pub camera: Location,
    pub markers: Arc<Vec<MarkerInstance>>,
    pub marker_gen: u64,
}

/// Wraps an angle difference to [-180, 180), so 359 deg -> 1 deg reads as +2 deg.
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
        hud: false,
    };
    const NO_FLAGS: CraftFlags = CraftFlags {
        autobank: false,
        lock: false,
        hud: false,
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
        assert_eq!(wrap_deg(-358.0), 2.0); // 359 deg -> 1 deg crossing north
        assert_eq!(wrap_deg(358.0), -2.0); // 1 deg -> 359 deg crossing north
        // Exactly 180 degrees is direction-ambiguous; magnitude is what matters.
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
        // An absurd 170-degree-in-100ms turn must clamp to rate_of_turn (20 deg/s).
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

    /// Drives a craft along +x at a constant speed for `steps` updates of `dt`,
    /// returning the state so its speed estimate can be read.
    fn fly_east(mps: f64, dt: Duration, steps: u32) -> CraftState {
        let mut c = CraftState::new(&test_craft(NO_FLAGS));
        let t0 = Instant::now();
        for i in 0..=steps {
            let t = t0 + dt * i;
            let x = mps * (dt * i).as_secs_f64();
            c.update_location_at(
                Location {
                    x,
                    ..Location::default()
                },
                NO_FLAGS,
                t,
            );
        }
        c
    }

    // The speed estimate converges on the craft's true speed. The EMA needs a
    // few time constants to settle, so this flies long enough to get close.
    #[test]
    fn speed_converges_on_the_true_speed() {
        // 40 m/s for 2 s at 50 Hz - well inside the 3x cruise teleport cap.
        let c = fly_east(40.0, Duration::from_millis(20), 100);
        assert!(
            (c.speed_ema_mps - 40.0).abs() < 1.0,
            "expected ~40 m/s, got {}",
            c.speed_ema_mps
        );
        // A brand new craft has no history to differentiate, so it reads zero.
        let fresh = CraftState::new(&test_craft(NO_FLAGS));
        assert_eq!(fresh.speed_ema_mps, 0.0);
    }

    // A craft that climbs as well as flies level is measured in 3D: the speed
    // is the magnitude of the full displacement, not just its ground track.
    #[test]
    fn speed_includes_the_climb_rate() {
        let mut c = CraftState::new(&test_craft(NO_FLAGS));
        let t0 = Instant::now();
        // 3 m east and 4 m up every 100 ms: a 5 m displacement, so 50 m/s.
        for i in 0..=40u32 {
            c.update_location_at(
                Location {
                    x: 3.0 * i as f64,
                    z: 4.0 * i as f64,
                    ..Location::default()
                },
                NO_FLAGS,
                t0 + Duration::from_millis(100) * i,
            );
        }
        assert!(
            (c.speed_ema_mps - 50.0).abs() < 1.0,
            "expected ~50 m/s from a 3-4-5 climb, got {}",
            c.speed_ema_mps
        );
    }

    // A caller that polls update() far faster than it steps its simulation
    // feeds a stream of repeated positions. Those repeats must be ignored, not
    // measured as zero-length deltas, or they would drag the estimate far below
    // the true speed.
    #[test]
    fn speed_ignores_the_caller_update_rate() {
        let mut c = CraftState::new(&test_craft(NO_FLAGS));
        let t0 = Instant::now();
        // The simulation steps 20 m every 200 ms (100 m/s), but the caller
        // pushes the current position 10 times per step, at 20 ms intervals.
        for step in 0..=30u32 {
            for poll in 0..10u32 {
                let t = t0 + Duration::from_millis(200) * step + Duration::from_millis(20) * poll;
                c.update_location_at(
                    Location {
                        x: 20.0 * step as f64,
                        ..Location::default()
                    },
                    NO_FLAGS,
                    t,
                );
            }
        }
        assert!(
            (c.speed_ema_mps - 100.0).abs() < 5.0,
            "expected ~100 m/s despite over-polling, got {}",
            c.speed_ema_mps
        );
    }

    // A craft that genuinely stops must fall to zero rather than holding its
    // last speed forever - the repeated-location rule that protects against
    // over-polling gives way after SPEED_STALL_DT.
    #[test]
    fn a_stopped_craft_reads_zero() {
        let mut c = fly_east(40.0, Duration::from_millis(20), 100);
        assert!(c.speed_ema_mps > 30.0, "should be flying first");

        // Park it: the same location, pushed for several seconds.
        let t0 = Instant::now();
        let parked = Location {
            x: 40.0 * 2.0,
            ..Location::default()
        };
        for i in 1..=60u32 {
            c.update_location_at(parked, NO_FLAGS, t0 + Duration::from_millis(100) * i);
        }
        assert!(
            c.speed_ema_mps < 1.0,
            "a parked craft still reads {} m/s",
            c.speed_ema_mps
        );
    }

    // A non-finite location must not poison the speed estimate. Sky::update
    // does not validate finiteness, and an EMA that folds in one NaN would read
    // NaN forever after - even once good data resumes.
    #[test]
    fn nan_does_not_poison_the_speed_estimate() {
        let mut c = fly_east(40.0, Duration::from_millis(20), 100);
        let good = c.speed_ema_mps;
        let t0 = Instant::now();

        c.update_location_at(
            Location {
                x: f64::NAN,
                ..Location::default()
            },
            NO_FLAGS,
            t0 + Duration::from_millis(100),
        );
        assert!(c.speed_ema_mps.is_finite(), "NaN reached the average");
        assert_eq!(c.speed_ema_mps, good, "a NaN sample must be discarded");

        // The same guard protects autobank's azimuth rate.
        c.update_location_at(
            Location {
                a: f64::NAN,
                ..Location::default()
            },
            AUTOBANK,
            t0 + Duration::from_millis(200),
        );
        assert!(c.display_roll().is_finite(), "NaN reached the bank angle");
    }

    // A teleport is capped rather than read as an absurd speed, but only when
    // cruz_speed is a usable reference: it is never validated, and clamping to
    // a zero or absent cruise speed would pin the estimate at zero forever.
    #[test]
    fn teleports_are_capped_only_with_a_usable_cruise_speed() {
        let mut c = CraftState::new(&test_craft(NO_FLAGS));
        let t0 = Instant::now();
        // cruz_speed is 60, so the cap is 180 m/s.
        c.update_location_at(Location::default(), NO_FLAGS, t0);
        c.update_location_at(
            Location {
                x: 1e6,
                ..Location::default()
            },
            NO_FLAGS,
            t0 + Duration::from_millis(100),
        );
        assert!(
            c.speed_ema_mps <= TELEPORT_FACTOR * 60.0 + 1e-6,
            "teleport read as {} m/s",
            c.speed_ema_mps
        );

        // With no cruise speed to compare against, the sample passes through
        // uncapped rather than being pinned to zero.
        let mut craft = test_craft(NO_FLAGS);
        craft.metrics.cruz_speed = 0.0;
        let mut c = CraftState::new(&craft);
        c.update_location_at(Location::default(), NO_FLAGS, t0);
        c.update_location_at(
            Location {
                x: 100.0,
                ..Location::default()
            },
            NO_FLAGS,
            t0 + Duration::from_millis(100),
        );
        assert!(
            c.speed_ema_mps > 0.0,
            "a zero cruise speed pinned the estimate at {}",
            c.speed_ema_mps
        );
    }

    // The speed rides through into the snapshot the renderer's HUD reads, for
    // both craft.
    #[test]
    fn snapshot_carries_speed() {
        let shared = Shared::new(&test_craft(NO_FLAGS), &test_craft(NO_FLAGS));
        assert_eq!(shared.snapshot().craft[1].speed_mps, 0.0);
        {
            let mut scene = shared.scene.lock().unwrap();
            let t0 = Instant::now();
            for i in 0..=50u32 {
                scene.craft[1].update_location_at(
                    Location {
                        x: 2.0 * i as f64,
                        ..Location::default()
                    },
                    NO_FLAGS,
                    t0 + Duration::from_millis(100) * i,
                );
            }
        }
        // 2 m every 100 ms is 20 m/s.
        let speed = shared.snapshot().craft[1].speed_mps;
        assert!((speed - 20.0).abs() < 1.0, "expected ~20 m/s, got {speed}");
        assert_eq!(shared.snapshot().craft[0].speed_mps, 0.0, "craft A is idle");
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
            lock: true,
            ..Default::default()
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

    // The `hud` flag rides through into the snapshot the same way, and is what
    // decides whether the renderer draws that craft a panel. It is per craft, so
    // one craft carrying it must not hand the other one a panel.
    #[test]
    fn snapshot_carries_hud_flag() {
        let hud = CraftFlags {
            hud: true,
            ..Default::default()
        };
        let shared = Shared::new(&test_craft(hud), &test_craft(NO_FLAGS));
        let snap = shared.snapshot();
        assert!(snap.craft[0].hud);
        assert!(!snap.craft[1].hud);

        shared.scene.lock().unwrap().craft[0].update_location(Location::default(), NO_FLAGS);
        assert!(
            !shared.snapshot().craft[0].hud,
            "cleared flag must propagate"
        );

        shared.scene.lock().unwrap().craft[1].update_location(Location::default(), hud);
        assert!(shared.snapshot().craft[1].hud, "set flag must propagate");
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

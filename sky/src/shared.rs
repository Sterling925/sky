//! State shared between the caller-facing API and the render thread.
//!
//! The scene is a mutex-guarded latest-value snapshot: `update()`/`render()`
//! overwrite it, and the render thread copies a small [`SceneSnapshot`] out
//! each frame. Neither side holds the lock across GPU or windowing calls.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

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
        }
    }
}

pub(crate) struct SceneState {
    pub craft: [CraftState; 2],
    pub camera: Location,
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
            flags: CraftFlags::parse(&craft.flags),
            az_rate_ema_deg_s: 0.0,
            last_update: None,
            metrics: craft.metrics,
            style: CraftStyle::parse(&craft.style),
            color: parse_color(&craft.color),
            scale: mass_scale(craft.metrics.mass),
            glow: thrust_glow(&craft.metrics),
            name: craft.name.clone(),
        }
    }

    pub fn update_location(&mut self, loc: Location, flags: &str) {
        self.update_location_at(loc, flags, Instant::now());
    }

    fn update_location_at(&mut self, loc: Location, flags: &str, now: Instant) {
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
        self.flags = CraftFlags::parse(flags);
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
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SceneSnapshot {
    pub craft: [CraftSnapshot; 2],
    pub camera: Location,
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

    fn test_craft(flags: &str) -> Craft {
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
            style: "plane".into(),
            color: "red".into(),
            flags: flags.into(),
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
        let mut c = CraftState::new(&test_craft("autobank"));
        let t0 = Instant::now();
        // Heading crosses north: 358 -> 359 -> 0 -> 1, a steady right turn.
        c.update_location_at(at(358.0), "autobank", t0);
        for (i, heading) in [359.0, 0.0, 1.0, 2.0].iter().enumerate() {
            let t = t0 + Duration::from_millis(100 * (i as u64 + 1));
            c.update_location_at(at(*heading), "autobank", t);
        }
        let roll = c.display_roll();
        assert!(roll > 5.0, "right turn should bank right, got {roll}");
        assert!(roll <= MAX_BANK_DEG);
    }

    #[test]
    fn autobank_rate_is_clamped_by_rate_of_turn() {
        let mut c = CraftState::new(&test_craft("autobank"));
        let t0 = Instant::now();
        c.update_location_at(at(0.0), "autobank", t0);
        // An absurd 170°-in-100ms turn must clamp to rate_of_turn (20°/s).
        for i in 1..=20u64 {
            let heading = wrap_deg(170.0 * i as f64);
            c.update_location_at(at(heading), "autobank", t0 + Duration::from_millis(100 * i));
        }
        let max_expected =
            (60.0 * 20f64.to_radians() / GRAVITY).atan().to_degrees() + 1e-6;
        assert!(
            c.display_roll() <= max_expected,
            "roll {} exceeds clamped bank {max_expected}",
            c.display_roll()
        );
    }

    #[test]
    fn without_autobank_caller_roll_is_authoritative() {
        let mut c = CraftState::new(&test_craft(""));
        let t0 = Instant::now();
        c.update_location_at(at(0.0), "", t0);
        c.update_location_at(
            Location {
                a: 5.0,
                r: -12.5,
                ..Location::default()
            },
            "",
            t0 + Duration::from_millis(100),
        );
        assert_eq!(c.display_roll(), -12.5);
    }

    #[test]
    fn flags_can_change_per_update() {
        let mut c = CraftState::new(&test_craft("autobank"));
        c.update_location(Location { r: 30.0, ..Location::default() }, "");
        assert_eq!(c.display_roll(), 30.0, "flag cleared: caller roll wins");
    }

    #[test]
    fn mass_scale_and_glow_are_clamped() {
        assert_eq!(mass_scale(1000.0), 1.0);
        assert_eq!(mass_scale(1.0), 0.5);
        assert_eq!(mass_scale(1e9), 3.0);
        let m = test_craft("").metrics;
        let g = thrust_glow(&m);
        assert!(g > 0.0 && g <= 1.0, "glow {g}");
        assert_eq!(
            thrust_glow(&CraftMetrics { max_thrust: 0.0, ..m }),
            0.0
        );
        assert_eq!(thrust_glow(&CraftMetrics { mass: 0.0, ..m }), 0.0);
    }

    #[test]
    fn snapshot_carries_latest_state() {
        let shared = Shared::new(&test_craft("autobank"), &test_craft(""));
        {
            let mut scene = shared.scene.lock().unwrap();
            scene.craft[1].update_location(
                Location { x: 5.0, z: 100.0, ..Location::default() },
                "",
            );
            scene.camera = Location { y: -50.0, z: 20.0, ..Location::default() };
        }
        let snap = shared.snapshot();
        assert_eq!(snap.craft[1].loc.x, 5.0);
        assert_eq!(snap.craft[1].loc.z, 100.0);
        assert_eq!(snap.camera.y, -50.0);
        assert_eq!(snap.craft[0].style, CraftStyle::Plane);
    }

    #[test]
    fn closed_and_shutdown_flags() {
        let shared = Shared::new(&test_craft(""), &test_craft(""));
        assert!(!shared.is_closed());
        assert!(!shared.shutdown_requested());
        shared.set_closed();
        shared.request_shutdown();
        assert!(shared.is_closed());
        assert!(shared.shutdown_requested());
    }
}

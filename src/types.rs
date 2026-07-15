// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! Public data types and small parsing helpers (colors, flags, styles).

use std::str::FromStr;

/// A position and orientation in the world.
///
/// The world is ENU: `+x` east, `+y` north, `+z` up.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Location {
    /// X coordinate, meters east.
    pub x: f64,
    /// Y coordinate, meters north.
    pub y: f64,
    /// Altitude, meters.
    pub z: f64,
    /// Pitch, degrees above level.
    pub p: f64,
    /// Azimuth, degrees clockwise from true north (0 deg).
    pub a: f64,
    /// Roll, degrees, right-wing-down positive.
    pub r: f64,
}

impl Location {
    /// The ground plane altitude in meters; nothing may sit below it.
    pub(crate) const GROUND_Z: f64 = 0.0;

    /// Raises altitude to the ground plane if it is below it.
    ///
    /// Returns `true` if `z` was below ground and had to be clamped to
    /// [`Location::GROUND_Z`], `false` if it was already at or above ground.
    /// A non-finite `z` (e.g. `NaN`) compares false and is left untouched.
    pub(crate) fn clamp_to_ground(&mut self) -> bool {
        if self.z < Self::GROUND_Z {
            self.z = Self::GROUND_Z;
            true
        } else {
            false
        }
    }
}

/// Physical characteristics of a craft.
///
/// The library performs no physics simulation; these values only drive visual
/// polish (model scale from mass, engine glow from thrust-to-weight, and the
/// bank-angle limit for the `"autobank"` flag).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CraftMetrics {
    /// Mass in kilograms.
    pub mass: f64,
    /// Maximum thrust in newtons.
    pub max_thrust: f64,
    /// Drag coefficient (dimensionless).
    pub drag_coefficient: f64,
    /// Common level-flight speed, meters/second.
    pub cruz_speed: f64,
    /// Degrees per second the craft can turn.
    pub rate_of_turn: f64,
}

/// One of the two craft displayed in the sky.
#[derive(Debug, Clone)]
pub struct Craft {
    /// The initial location of the craft.
    pub location: Location,
    /// Physical characteristics (visual polish only; no simulation).
    pub metrics: CraftMetrics,
    /// A unique name for logging and display.
    pub name: String,
    /// Which mesh to render for this craft. See [`CraftStyle`].
    pub style: CraftStyle,
    /// Render color: a name like `"blue"`, `"red"`, or `"#rrggbb"` hex.
    /// Unknown colors fall back to gray.
    pub color: String,
    /// Visual specializer flags for this craft. See [`CraftFlags`].
    pub flags: CraftFlags,
}

/// Which mesh to render for a [`Craft`].
///
/// Parse one from a name with [`str::parse`] (case-insensitive, surrounding
/// whitespace ignored); any unrecognized name yields [`CraftStyle::Plane`],
/// which is also the [`Default`]:
///
/// ```
/// use sky::CraftStyle;
/// assert_eq!("rocket".parse(), Ok(CraftStyle::Rocket));
/// assert_eq!("balloon".parse(), Ok(CraftStyle::Balloon));
/// assert_eq!("wing-nut".parse(), Ok(CraftStyle::Plane));
/// assert_eq!(CraftStyle::default(), CraftStyle::Plane);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CraftStyle {
    /// A rocket with fins and an engine glow.
    Rocket,
    /// A winged plane. The default, and the fallback for any unrecognized
    /// style name.
    #[default]
    Plane,
    /// A small blimp: a rounded envelope with tail fins and a slung gondola.
    Balloon,
    /// A quadcopter: an X-shaped frame with a propeller at each arm tip.
    Quadcopter,
}

impl FromStr for CraftStyle {
    type Err = std::convert::Infallible;

    /// Maps a style name to its variant, case-insensitively and ignoring
    /// surrounding whitespace; unrecognized names map to [`CraftStyle::Plane`].
    /// Never fails (the error type is [`Infallible`](std::convert::Infallible)).
    fn from_str(style: &str) -> Result<CraftStyle, Self::Err> {
        Ok(match style.trim().to_ascii_lowercase().as_str() {
            "rocket" => CraftStyle::Rocket,
            "balloon" => CraftStyle::Balloon,
            "quadcopter" => CraftStyle::Quadcopter,
            // "plane" reaches the same variant as the fallback, but naming it
            // keeps the mapping from depending on what the fallback happens to be.
            "plane" => CraftStyle::Plane,
            _ => CraftStyle::Plane,
        })
    }
}

/// Visual specializer flags for a craft.
///
/// Construct with a struct literal, filling only the flags you want and letting
/// [`Default`] clear the rest, e.g. `CraftFlags { lock: true, ..Default::default() }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CraftFlags {
    /// Bank cosmetically into turns: a coordinated-turn roll is inferred from
    /// the craft's turn rate and used instead of the caller-supplied roll.
    pub autobank: bool,
    /// Draw a translucent 0.25 m line from this craft to the other craft, in
    /// this craft's color. If both craft set it, each colors its own half of
    /// the line (meeting at the midpoint).
    pub lock: bool,
    /// Draw this craft's heads-up display panel, in this craft's color. Which
    /// corner it is anchored to is fixed at compile time (`config::HUD_CORNERS`);
    /// this flag is only whether the panel is drawn at all.
    pub hud: bool,
}

/// Parses a color name or `#rrggbb` hex string into linear RGB for the shader.
/// Unknown colors fall back to gray.
pub(crate) fn parse_color(color: &str) -> [f32; 3] {
    let name = color.trim().to_ascii_lowercase();
    let srgb: [u8; 3] = match name.as_str() {
        "red" => [230, 41, 41],
        "green" => [46, 204, 64],
        "blue" => [45, 105, 235],
        "yellow" => [255, 220, 0],
        "orange" => [255, 133, 27],
        "purple" => [177, 13, 201],
        "pink" => [241, 128, 190],
        "cyan" => [64, 220, 230],
        "magenta" => [225, 40, 190],
        "white" => [245, 245, 245],
        "black" => [25, 25, 28],
        "brown" => [146, 94, 51],
        "gray" | "grey" => [128, 128, 132],
        _ => parse_hex_color(&name).unwrap_or([128, 128, 132]),
    };
    srgb.map(|c| srgb_to_linear(c as f32 / 255.0))
}

fn parse_hex_color(name: &str) -> Option<[u8; 3]> {
    let hex = name.strip_prefix('#')?;
    if hex.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some([r, g, b])
}

/// sRGB electro-optical transfer function: encoded [0,1] -> linear [0,1].
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // t1: A below-ground altitude is raised to the ground plane and the call
    // reports that it clamped (returns true). Other fields are untouched.
    #[test]
    fn t1() {
        let mut loc = Location {
            x: 3.0,
            y: -4.0,
            z: -12.5,
            p: 10.0,
            a: 90.0,
            r: -5.0,
        };
        assert!(loc.clamp_to_ground());
        assert_eq!(loc.z, 0.0);
        // Nothing but altitude changes.
        assert_eq!(
            (loc.x, loc.y, loc.p, loc.a, loc.r),
            (3.0, -4.0, 10.0, 90.0, -5.0)
        );
    }

    // t2: An altitude exactly at the ground plane is already valid: it is left
    // unchanged and the call reports no clamp (returns false).
    #[test]
    fn t2() {
        let mut loc = Location {
            z: 0.0,
            ..Location::default()
        };
        assert!(!loc.clamp_to_ground());
        assert_eq!(loc.z, 0.0);
    }

    // t3: A positive (above-ground) altitude is valid and left unchanged, and
    // the call reports no clamp (returns false).
    #[test]
    fn t3() {
        let mut loc = Location {
            z: 42.0,
            ..Location::default()
        };
        assert!(!loc.clamp_to_ground());
        assert_eq!(loc.z, 42.0);
    }

    // t4: A non-finite altitude (NaN) compares false against the ground plane,
    // so it is neither clamped nor reported; finiteness is enforced elsewhere.
    #[test]
    fn t4() {
        let mut loc = Location {
            z: f64::NAN,
            ..Location::default()
        };
        assert!(!loc.clamp_to_ground());
        assert!(loc.z.is_nan());
    }

    #[test]
    fn styles_parse_case_insensitively_with_plane_fallback() {
        assert_eq!("rocket".parse(), Ok(CraftStyle::Rocket));
        assert_eq!(" Plane ".parse(), Ok(CraftStyle::Plane));
        assert_eq!("BALLOON".parse(), Ok(CraftStyle::Balloon));
        assert_eq!(" quadcopter".parse(), Ok(CraftStyle::Quadcopter));
        // Only the exact name parses: near-misses fall back like any other
        // unrecognized name.
        assert_eq!("quad_copter".parse(), Ok(CraftStyle::Plane));
        assert_eq!("wing-nut".parse(), Ok(CraftStyle::Plane));
        assert_eq!("".parse(), Ok(CraftStyle::Plane));
        assert_eq!(CraftStyle::default(), CraftStyle::Plane);
    }

    #[test]
    fn named_colors_resolve_and_unknown_falls_back_to_gray() {
        let red = parse_color("red");
        assert!(red[0] > red[1] && red[0] > red[2]);
        let blue = parse_color("Blue");
        assert!(blue[2] > blue[0] && blue[2] > blue[1]);
        assert_eq!(parse_color("no-such-color"), parse_color("gray"));
        assert_eq!(parse_color("grey"), parse_color("gray"));
    }

    #[test]
    fn hex_colors_parse() {
        let white = parse_color("#ffffff");
        for c in white {
            assert!((c - 1.0).abs() < 1e-6);
        }
        let black = parse_color("#000000");
        assert_eq!(black, [0.0, 0.0, 0.0]);
        // Malformed hex falls back to gray.
        assert_eq!(parse_color("#12345"), parse_color("gray"));
        assert_eq!(parse_color("#zzzzzz"), parse_color("gray"));
    }

    #[test]
    fn srgb_conversion_endpoints() {
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-6);
        // Mid gray 0.5 encoded is ~0.214 linear.
        assert!((srgb_to_linear(0.5) - 0.2140).abs() < 1e-3);
    }
}

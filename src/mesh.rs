// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! Procedural, flat-shaded meshes for the ground, craft styles, and path
//! markers.
//!
//! Model space: nose `+y`, up `+z`, right `+x`. Base craft are ~4 m long and
//! get scaled per craft from its mass. Vertices are duplicated per face for
//! hard flat-shaded normals; winding is counter-clockwise seen from outside
//! (wgpu front face).
//!
//! Every craft mesh is closed. Lifting surfaces -- wings, fins, propeller
//! blades -- are solid [`foil`]s with a real airfoil section, not sheets, so
//! they keep a cross-section when seen edge-on.

use glam::Vec3;

use crate::types::CraftStyle;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

#[derive(Debug, Default)]
pub struct MeshData {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u16>,
}

impl MeshData {
    /// Pushes a triangle with its computed face normal, flipping the winding
    /// if needed so the normal points along `outward`.
    fn tri(&mut self, a: Vec3, b: Vec3, c: Vec3, outward: Vec3) {
        let normal = (b - a).cross(c - a).normalize();
        let (b, c, normal) = if normal.dot(outward) < 0.0 {
            (c, b, -normal)
        } else {
            (b, c, normal)
        };
        // Faces never share vertices here, so a mesh burns three of them per
        // triangle and the index type is the real ceiling. `as u16` wraps
        // silently even in debug, and a wrapped index still points somewhere
        // valid, so nothing downstream would catch this.
        debug_assert!(
            self.vertices.len() + 3 <= u16::MAX as usize,
            "mesh too large for u16 indices"
        );
        let base = self.vertices.len() as u16;
        for p in [a, b, c] {
            self.vertices.push(Vertex {
                position: p.to_array(),
                normal: normal.to_array(),
            });
        }
        self.indices.extend([base, base + 1, base + 2]);
    }

    fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, outward: Vec3) {
        self.tri(a, b, c, outward);
        self.tri(a, c, d, outward);
    }
}

/// A flat square ground plane at `z = 0`, centered on the origin.
pub fn ground(half_size: f32) -> MeshData {
    let mut m = MeshData::default();
    let h = half_size;
    m.quad(
        Vec3::new(-h, -h, 0.0),
        Vec3::new(h, -h, 0.0),
        Vec3::new(h, h, 0.0),
        Vec3::new(-h, h, 0.0),
        Vec3::Z,
    );
    m
}

/// A unit-length 3D arrow pointing along `+y`, centered on the origin: a
/// square shaft with a pyramid head, spanning `y = -0.5` (tail) to `y = +0.5`
/// (tip). Markers scale this uniformly by the arrow length in meters.
pub fn arrow() -> MeshData {
    let mut m = MeshData::default();
    let tail_y = -0.5;
    let head_y = 0.2; // where the shaft ends and the head begins
    let tip = Vec3::new(0.0, 0.5, 0.0);
    let shaft = 0.05; // shaft half-width
    let head = 0.12; // head half-width

    // A square of corners at `y`, wound consistently around +y.
    let ring = |half: f32, y: f32| -> [Vec3; 4] {
        [
            Vec3::new(-half, y, -half),
            Vec3::new(half, y, -half),
            Vec3::new(half, y, half),
            Vec3::new(-half, y, half),
        ]
    };
    let tail = ring(shaft, tail_y);
    let neck = ring(shaft, head_y);
    let base = ring(head, head_y);

    // Tail cap and head base both face backward; the head base overlaps the
    // shaft cross-section, which stays hidden inside the solid.
    m.quad(tail[0], tail[1], tail[2], tail[3], -Vec3::Y);
    m.quad(base[0], base[1], base[2], base[3], -Vec3::Y);
    for i in 0..4 {
        let j = (i + 1) % 4;
        let radial = (tail[i] + tail[j]) * Vec3::new(0.5, 0.0, 0.5);
        // Shaft side panel.
        m.quad(tail[i], tail[j], neck[j], neck[i], radial);
        // Head panel up to the tip.
        m.tri(base[i], base[j], tip, radial);
    }
    debug_assert_eq!(m.indices.len(), 16 * 3, "arrow triangle count");
    m
}

/// Radius of the connector line ("lock" beam), meters: half its 0.25 m diameter.
pub const LINE_RADIUS: f32 = 0.125;

/// A unit-length cylinder pointing along `+y`, centered on the origin (spanning
/// `y = -0.5` to `y = +0.5`), of radius [`LINE_RADIUS`]. The lock-beam instance
/// scales this along `+y` by the beam length in meters and leaves the radius
/// fixed, so the drawn line is always [`LINE_RADIUS`] * 2 = 0.25 m thick.
///
/// Side panels only (no end caps): the beam is unlit and its ends sit inside
/// the craft, so caps would never be seen.
pub fn line() -> MeshData {
    let mut m = MeshData::default();
    const SIDES: usize = 8;
    let ring = |y: f32| -> Vec<Vec3> {
        (0..SIDES)
            .map(|i| {
                let theta = i as f32 / SIDES as f32 * std::f32::consts::TAU;
                Vec3::new(LINE_RADIUS * theta.cos(), y, LINE_RADIUS * theta.sin())
            })
            .collect()
    };
    let bottom = ring(-0.5);
    let top = ring(0.5);
    for i in 0..SIDES {
        let j = (i + 1) % SIDES;
        // Outward radial direction for this panel (flat in the x-z plane).
        let radial = (bottom[i] + bottom[j]) * Vec3::new(0.5, 0.0, 0.5);
        m.quad(bottom[i], bottom[j], top[j], top[i], radial);
    }
    debug_assert_eq!(m.indices.len(), SIDES * 2 * 3, "line triangle count");
    m
}

pub fn craft(style: CraftStyle) -> MeshData {
    match style {
        CraftStyle::Rocket => rocket(),
        CraftStyle::Plane => plane(),
        CraftStyle::Balloon => balloon(),
        CraftStyle::Quadcopter => quadcopter(),
    }
}

/// Half-thickness of a symmetric NACA 4-digit section at chord fraction `x`
/// (0 at the leading edge, 1 at the trailing edge), for a section whose maximum
/// thickness is `t` as a fraction of the chord. Both the result and `t` are
/// fractions of the chord, so callers scale by the chord length.
///
/// The last coefficient is the *open* trailing edge (-0.1015), not the closed
/// variant (-0.1036), and that choice is load-bearing: the closed form is
/// exactly zero at `x = 1`, which would collapse the trailing-edge quad to zero
/// area and give it a NaN normal. The open form leaves 0.0105 * `t` there --
/// invisibly thin, but never degenerate.
fn naca_half_thickness(x: f32, t: f32) -> f32 {
    5.0 * t
        * (0.2969 * x.sqrt() - 0.1260 * x - 0.3516 * x * x + 0.2843 * x * x * x
            - 0.1015 * x * x * x * x)
}

/// Chord fractions sampled per section, cosine-spaced so points cluster at the
/// rounded leading edge where the curvature is highest. Nine of them also lands
/// a sample within 0.03% of the section's peak thickness, near 30% chord.
const CHORD_SAMPLES: usize = 9;

/// The `k`th sampled chord fraction, 0 at the leading edge and 1 at the
/// trailing edge. Both ends come out exact.
fn chord_fraction(k: usize) -> f32 {
    let theta = k as f32 / (CHORD_SAMPLES - 1) as f32 * std::f32::consts::PI;
    0.5 * (1.0 - theta.cos())
}

/// One spanwise station of a [`foil`]: a chord line running from `le` (leading
/// edge) to `te` (trailing edge), thickened normal to the foil's plane.
struct Station {
    le: Vec3,
    te: Vec3,
    /// Maximum section thickness, as a fraction of this station's chord length.
    thickness: f32,
}

/// A solid lifting surface -- wing, fin, or propeller blade -- lofted through
/// `stations` and given a symmetric NACA section normal to its plane. Every
/// station's chord line must lie in one common plane, which is what fixes the
/// thickness direction; the chord direction itself is taken per station, so a
/// swept foil keeps its chords streamwise.
///
/// Both ends are capped, so the result is closed and reads as solid from any
/// angle -- unlike the zero-thickness sheets these surfaces used to be, which
/// vanished edge-on.
fn foil(m: &mut MeshData, stations: &[Station]) {
    debug_assert!(stations.len() >= 2, "foil: needs at least two stations");
    for s in stations {
        debug_assert!(s.le != s.te, "foil: zero chord");
        debug_assert!(s.thickness > 0.0, "foil: zero thickness");
    }
    for pair in stations.windows(2) {
        debug_assert!(pair[0].le != pair[1].le, "foil: repeated station");
    }

    let first = &stations[0];
    let span = stations[stations.len() - 1].le - first.le;
    let root_chord = (first.te - first.le).normalize();
    debug_assert!(
        root_chord.cross(span).length() > 1e-4,
        "foil: span runs along the chord"
    );
    // Thickness direction, common to the whole foil. Its sign is arbitrary and
    // flips between mirrored instances -- the right wing takes +z, the left -z.
    // That is harmless: the section is symmetric, and every outward hint below
    // is derived from `up`, so both mirror images come out identical.
    let up = root_chord.cross(span).normalize();
    for s in stations {
        for p in [s.le, s.te] {
            debug_assert!(
                (p - first.le).dot(up).abs() < 1e-5,
                "foil: stations are not coplanar"
            );
        }
    }

    // Section outlines, built once and indexed below. Adjacent faces have to
    // share bit-identical corners for the foil to come out closed, so no point
    // here may be recomputed at its second use.
    let sections: Vec<(Vec<Vec3>, Vec<Vec3>)> = stations
        .iter()
        .map(|s| {
            let chord = s.te - s.le;
            let len = chord.length();
            let dir = chord / len;
            let mut upper = Vec::with_capacity(CHORD_SAMPLES);
            let mut lower = Vec::with_capacity(CHORD_SAMPLES);
            for k in 0..CHORD_SAMPLES {
                let x = chord_fraction(k);
                let mid = s.le + dir * (x * len);
                let half = up * (naca_half_thickness(x, s.thickness) * len);
                // At the leading edge the half-thickness is zero, so these two
                // coincide exactly: the nose is a single line, not a seam.
                upper.push(mid + half);
                lower.push(mid - half);
            }
            (upper, lower)
        })
        .collect();

    for (i, pair) in sections.windows(2).enumerate() {
        let (lo_up, lo_dn) = (&pair[0].0, &pair[0].1);
        let (hi_up, hi_dn) = (&pair[1].0, &pair[1].1);
        for k in 0..CHORD_SAMPLES - 1 {
            // Each surface is a graph of +/- the section height over the
            // planform plane, so its faces always lean the way the surface
            // does: `up` is correctly signed for every panel of every foil,
            // however swept or tapered, and never runs perpendicular.
            m.quad(lo_up[k], lo_up[k + 1], hi_up[k + 1], hi_up[k], up);
            m.quad(lo_dn[k], lo_dn[k + 1], hi_dn[k + 1], hi_dn[k], -up);
        }
        // Trailing edge: a thin planar strip closing the two surfaces. It is
        // only 0.0105 * thickness * chord wide -- see `naca_half_thickness`.
        let tail = CHORD_SAMPLES - 1;
        let chord_dir = (stations[i].te - stations[i].le).normalize();
        m.quad(
            lo_up[tail],
            lo_dn[tail],
            hi_dn[tail],
            hi_up[tail],
            chord_dir,
        );
    }

    // End caps. Roots are not reliably buried in a body -- the rocket's fin root
    // runs outside the hex body's inradius -- and an uncapped foil is a hole you
    // see straight through, so cap both ends. A foil lofted right through a body
    // (the plane's wings) caps only its two tips, which is the other way to keep
    // a root from being seen.
    for (at, neighbour) in [(0, 1), (stations.len() - 1, stations.len() - 2)] {
        let (upper, lower) = &sections[at];
        let chord_dir = (stations[at].te - stations[at].le).normalize();
        // A cap lies in the plane of its own chord and `up`, so this is its
        // exact normal and only the sign is in question. Take that against the
        // neighbouring station, which points along the span towards the middle
        // of the foil -- so the cap faces the other way.
        let n = up.cross(chord_dir);
        let outward = if n.dot(stations[neighbour].le - stations[at].le) > 0.0 {
            -n
        } else {
            n
        };
        // The leading edge is a single point, so the first panel is a triangle.
        m.tri(upper[0], upper[1], lower[1], outward);
        for k in 1..CHORD_SAMPLES - 1 {
            m.quad(upper[k], upper[k + 1], lower[k + 1], lower[k], outward);
        }
    }
}

/// A solid rectangular beam from `start` to `end`, with a `half_width` by
/// `half_height` cross-section. `half_height` is measured along world up where
/// the beam is not vertical, so a `+y` beam is the axis-aligned box.
///
/// Unlike the radial hints elsewhere in this file, the corner ordering here is
/// already counter-clockwise seen from outside, so [`MeshData::tri`] never has
/// to flip it; the hints are the exact face normals.
fn beam(m: &mut MeshData, start: Vec3, end: Vec3, half_width: f32, half_height: f32) {
    debug_assert!(start != end, "beam: zero length");
    debug_assert!(
        half_width > 0.0 && half_height > 0.0,
        "beam: flat cross-section"
    );
    let axis = (end - start).normalize();
    // A vertical beam has no "side" to take against +z; fall back to +y.
    let reference = if axis.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
    let side_dir = axis.cross(reference).normalize();
    let up_dir = side_dir.cross(axis); // (side, axis, up) is right-handed
    let side = side_dir * half_width;
    let up = up_dir * half_height;

    // Corners wound counter-clockwise around the axis, seen from `end`.
    let corners = |at: Vec3| {
        [
            at - side - up,
            at + side - up,
            at + side + up,
            at - side + up,
        ]
    };
    let s = corners(start);
    let e = corners(end);
    for (i, hint) in [-up_dir, side_dir, up_dir, -side_dir]
        .into_iter()
        .enumerate()
    {
        let j = (i + 1) % 4;
        m.quad(s[i], e[i], e[j], s[j], hint);
    }
    m.quad(s[0], s[1], s[2], s[3], -axis); // start cap
    m.quad(e[0], e[3], e[2], e[1], axis); // end cap
}

/// An elongated tetrahedron: nose at `nose_y`, triangular base at `base_y` with
/// the apex of the base pointing up. `base_y` is the station itself, so it is
/// behind the nose and therefore negative.
fn elongated_tetra(m: &mut MeshData, nose_y: f32, base_y: f32, half_width: f32, height: f32) {
    debug_assert!(base_y < nose_y, "elongated_tetra: base ahead of the nose");
    let nose = Vec3::new(0.0, nose_y, 0.0);
    let left = Vec3::new(-half_width, base_y, 0.0);
    let right = Vec3::new(half_width, base_y, 0.0);
    let top = Vec3::new(0.0, base_y, height);
    m.tri(nose, right, left, -Vec3::Z); // belly
    m.tri(nose, left, top, -Vec3::X); // left side
    m.tri(nose, top, right, Vec3::X); // right side
    m.tri(left, right, top, -Vec3::Y); // base cap
}

/// Nose of the plane's fuselage, and the tail station its base sits on.
const PLANE_NOSE_Y: f32 = 2.0;
const PLANE_TAIL_Y: f32 = -2.0;
/// Half-width of the fuselage's belly at the base, and the height of its ridge
/// there. Both taper linearly to zero at the nose.
const PLANE_HALF_WIDTH: f32 = 0.3;
const PLANE_RIDGE_Z: f32 = 0.4;

/// Chord plane of the main wings: the height every wing station sits at.
const PLANE_WING_Z: f32 = 0.08;

/// The greatest `|x|` the plane's fuselage skin reaches at station `y` and
/// height `z` -- zero where the body does not reach that point at all, which
/// includes everything ahead of the nose, behind the base, and above the ridge.
///
/// The body is a tetrahedron tapering to a point at the nose, so this shrinks
/// both forwards and upwards, and a root buried at some `(y, z)` must sit
/// strictly inside it. Nothing enforced that before, and the wings drifted
/// outside the skin over their whole root chord; [`balloon_radius`] plays the
/// same part for the balloon's fins. See [`plane`] and the tests.
fn plane_body_half_width(y: f32, z: f32) -> f32 {
    if !(PLANE_TAIL_Y..=PLANE_NOSE_Y).contains(&y) || z < 0.0 {
        return 0.0;
    }
    // Taper from a point at the nose to the full section at the base.
    let t = (PLANE_NOSE_Y - y) / (PLANE_NOSE_Y - PLANE_TAIL_Y);
    // The side face runs from the belly corner up to the ridge apex, so the
    // section narrows with height at a fixed half_width/ridge slope.
    (PLANE_HALF_WIDTH * t - z * PLANE_HALF_WIDTH / PLANE_RIDGE_Z).max(0.0)
}

/// Least clearance a buried root keeps from any face of the fuselage, meters.
/// The wing's center section sets it: 0.0097 out to the sides at ~15% chord,
/// where its section is fattest and the sides have closed in overhead.
const PLANE_ROOT_MARGIN: f32 = 0.008;

/// The first point of `s`'s section outline that is not buried inside the
/// fuselage by [`PLANE_ROOT_MARGIN`], or `None` when the whole section is. `up`
/// is the direction the section thickens in.
///
/// A root that yields a point here stands outside the skin, and the eye reads
/// that as a gap where the surface meets the body -- which is what the wings
/// used to do over their whole root chord.
fn plane_root_proud_of_skin(s: &Station, up: Vec3) -> Option<Vec3> {
    let chord = s.te - s.le;
    let len = chord.length();
    let dir = chord / len;
    (0..CHORD_SAMPLES)
        .flat_map(|k| {
            let x = chord_fraction(k);
            let mid = s.le + dir * (x * len);
            let half = up * (naca_half_thickness(x, s.thickness) * len);
            [mid + half, mid - half]
        })
        .find(|p| {
            // The belly is the flat z = 0 face, which the half-width query
            // cannot speak for: it takes z as given and answers only for the
            // two sloping sides.
            p.z <= PLANE_ROOT_MARGIN
                || p.x.abs() + PLANE_ROOT_MARGIN >= plane_body_half_width(p.y, p.z)
        })
}

/// Center station of the main wings, on the fuselage centerline. Its chord
/// extends the wings' straight leading- and trailing-edge sweep lines inboard
/// from where the roots used to stand, so the planform outboard of the body is
/// the one this shape has always had.
const PLANE_WING_CENTER: Station = Station {
    le: Vec3::new(0.0, 0.725, PLANE_WING_Z),
    te: Vec3::new(0.0, -0.445, PLANE_WING_Z),
    thickness: 0.10,
};

/// Root station of the vertical fin, buried under the ridge.
const PLANE_FIN_ROOT: Station = Station {
    le: Vec3::new(0.0, -1.4, 0.27),
    te: Vec3::new(0.0, -2.0, 0.26),
    thickness: 0.12,
};

/// A slim fuselage with swept main wings and a tail.
///
/// Each surface used to be a triangle running to a point. A tip of zero chord
/// carries no section, so every tip here now has a short chord straddling where
/// that apex used to be -- half ahead of it, half behind -- which keeps the
/// planform and, more importantly, the span the eye reads it by.
///
/// Every root is buried inside the fuselage, so each surface emerges from the
/// skin rather than floating beside it. `t1` holds the two that had to move for
/// that to be true to [`plane_body_half_width`].
fn plane() -> MeshData {
    let mut m = MeshData::default();
    elongated_tetra(
        &mut m,
        PLANE_NOSE_Y,
        PLANE_TAIL_Y,
        PLANE_HALF_WIDTH,
        PLANE_RIDGE_Z,
    );
    // Both roots below are hand-placed against a body that tapers to a point,
    // which is easy to get wrong and impossible to see in a mesh that is closed
    // and correctly wound either way. `t1` says the same thing with better
    // diagnostics; this catches a bad edit from any caller that renders.
    debug_assert!(
        plane_root_proud_of_skin(&PLANE_WING_CENTER, Vec3::Z).is_none(),
        "plane: wing center section is not buried in the fuselage"
    );
    debug_assert!(
        plane_root_proud_of_skin(&PLANE_FIN_ROOT, Vec3::X).is_none(),
        "plane: fin root is not buried in the fuselage"
    );

    // Swept main wings: one surface running tip to tip through the centerline,
    // rather than a pair rooted against the body. The fuselage tapers to a point
    // at the nose, so by the wings' leading edge it is far too slim to meet a
    // root standing off the centerline -- the roots used to hang 0.105 clear of
    // the skin there, and read as a gap. Threaded through the middle instead,
    // the wing has no root to see: it is one solid the body swallows whole at
    // x = 0 and it emerges through the skin either side.
    //
    // A 10% section rather than the tails' 12%: on the 1.17 m center chord that
    // keeps the lower surface at z = 0.0215, clear of the belly at z = 0, while
    // the upper stays 0.0129 under the ridge.
    let z = PLANE_WING_Z;
    foil(
        &mut m,
        &[
            Station {
                le: Vec3::new(-1.9, -0.86, z),
                te: Vec3::new(-1.9, -1.14, z),
                thickness: 0.10,
            },
            PLANE_WING_CENTER,
            Station {
                le: Vec3::new(1.9, -0.86, z),
                te: Vec3::new(1.9, -1.14, z),
                thickness: 0.10,
            },
        ],
    );

    for side in [1.0f32, -1.0] {
        // Horizontal tail. Its root is far enough aft that the body has widened
        // to swallow it where it stands, so it needs no such treatment.
        foil(
            &mut m,
            &[
                Station {
                    le: Vec3::new(side * 0.08, -1.5, 0.15),
                    te: Vec3::new(side * 0.08, -2.0, 0.15),
                    thickness: 0.12,
                },
                Station {
                    le: Vec3::new(side * 0.85, -1.95, 0.15),
                    te: Vec3::new(side * 0.85, -2.15, 0.15),
                    thickness: 0.12,
                },
            ],
        );
    }
    // Vertical tail fin, spanning up the x = 0 plane, so it thickens across x.
    // The ridge it roots on is a narrow crest, and the section is at its fattest
    // around 15% chord, so the root sits well down inside the body: level with
    // the crest it would stand 0.018 proud of the skin at its widest.
    foil(
        &mut m,
        &[
            PLANE_FIN_ROOT,
            Station {
                le: Vec3::new(0.0, -1.95, 1.0),
                te: Vec3::new(0.0, -2.15, 1.0),
                thickness: 0.12,
            },
        ],
    );
    m
}

/// A hexagonal-prism body with a cone nose and three tail fins.
fn rocket() -> MeshData {
    let mut m = MeshData::default();
    const SIDES: usize = 6;
    let radius = 0.38;
    let tail_y = -2.0;
    let shoulder_y = 1.0;
    let tip = Vec3::new(0.0, 2.2, 0.0);

    let ring = |y: f32| -> Vec<Vec3> {
        (0..SIDES)
            .map(|i| {
                let theta = i as f32 / SIDES as f32 * std::f32::consts::TAU;
                Vec3::new(radius * theta.cos(), y, radius * theta.sin())
            })
            .collect()
    };
    let bottom = ring(tail_y);
    let top = ring(shoulder_y);

    for i in 0..SIDES {
        let j = (i + 1) % SIDES;
        let radial = (bottom[i] + bottom[j]) * Vec3::new(0.5, 0.0, 0.5);
        // Body side panel.
        m.quad(bottom[i], bottom[j], top[j], top[i], radial);
        // Nose cone panel.
        m.tri(top[i], top[j], tip, radial);
        // Base cap fan.
        m.tri(bottom[i], bottom[j], Vec3::new(0.0, tail_y, 0.0), -Vec3::Y);
    }

    // Three fins, evenly spaced around the tail. Each thickens along `dir x Y`,
    // which slides along the flat hex face it sits on rather than away from it,
    // so the section costs no clearance against the body.
    for i in 0..3 {
        let theta = i as f32 / 3.0 * std::f32::consts::TAU + std::f32::consts::FRAC_PI_2;
        let dir = Vec3::new(theta.cos(), 0.0, theta.sin());
        let at = |radial: f32, y: f32| dir * radial + Vec3::new(0.0, y, 0.0);
        foil(
            &mut m,
            &[
                Station {
                    le: at(0.3, -0.9),
                    te: at(0.35, -2.0),
                    thickness: 0.10,
                },
                Station {
                    le: at(1.0, -1.8),
                    te: at(1.0, -2.3),
                    thickness: 0.10,
                },
            ],
        );
    }
    m
}

/// Half-length of the balloon envelope along `y`; also its nose and tail poles.
const BALLOON_HALF_LEN: f32 = 2.0;
/// Radius of the balloon envelope at its widest (`y = 0`).
const BALLOON_RADIUS: f32 = 0.75;

/// Radius of the balloon envelope at `y`, tracing an ellipse. Zero at the
/// poles, so callers must stay strictly inside `|y| < BALLOON_HALF_LEN`.
fn balloon_radius(y: f32) -> f32 {
    let t = y / BALLOON_HALF_LEN;
    BALLOON_RADIUS * (1.0 - t * t).max(0.0).sqrt()
}

/// A small blimp: a rounded envelope of revolution about `y`, four cruciform
/// tail fins, and a gondola slung under the belly.
fn balloon() -> MeshData {
    let mut m = MeshData::default();
    const SIDES: usize = 10;
    // Ring stations as a fraction of the half-length. These must stay strictly
    // inside -1..1: a ring at +/-1 has zero radius, collapsing to a point and
    // making both its panels and the pole fan zero-area (a NaN normal).
    const STATIONS: [f32; 7] = [-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9];

    let ring = |t: f32| -> Vec<Vec3> {
        let y = BALLOON_HALF_LEN * t;
        let radius = balloon_radius(y);
        (0..SIDES)
            .map(|i| {
                let theta = i as f32 / SIDES as f32 * std::f32::consts::TAU;
                Vec3::new(radius * theta.cos(), y, radius * theta.sin())
            })
            .collect()
    };
    let rings: Vec<Vec<Vec3>> = STATIONS.iter().map(|&t| ring(t)).collect();
    let nose = Vec3::new(0.0, BALLOON_HALF_LEN, 0.0);
    let tail = Vec3::new(0.0, -BALLOON_HALF_LEN, 0.0);
    let first = rings.first().expect("stations are non-empty");
    let last = rings.last().expect("stations are non-empty");

    for i in 0..SIDES {
        let j = (i + 1) % SIDES;
        for pair in rings.windows(2) {
            let (lo, hi) = (&pair[0], &pair[1]);
            // Outward radial for this panel, flattened into the x-z plane.
            let radial = (lo[i] + lo[j]) * Vec3::new(0.5, 0.0, 0.5);
            m.quad(lo[i], lo[j], hi[j], hi[i], radial);
        }
        // Pole fans. The caps are blunt (the end rings are wider than they are
        // far from their pole), so the faces lean along y far more than they do
        // radially -- unlike the rocket's pointy nose cone, which takes a
        // radial hint.
        m.tri(last[i], last[j], nose, Vec3::Y);
        m.tri(first[i], first[j], tail, -Vec3::Y);
    }

    // Four cruciform tail fins, swept back from a root chord that tracks the
    // envelope radius. The radius collapses toward the tail, so a
    // constant-radius root (as the rocket uses on its cylindrical body) would
    // sink into the skin at the front of the chord and lift off it at the back.
    // The root chord is a straight line under a curve that falls away, so it
    // stays inside the envelope for its whole length. The section thickens
    // tangentially, which is the one direction that costs no radius, so these
    // margins hold with the fins solid.
    let (fore_y, aft_y) = (-1.1, -1.9);
    let span = 0.9;
    for i in 0..4 {
        let theta = i as f32 / 4.0 * std::f32::consts::TAU;
        let dir = Vec3::new(theta.cos(), 0.0, theta.sin());
        let at = |radial: f32, y: f32| dir * radial + Vec3::new(0.0, y, 0.0);
        foil(
            &mut m,
            &[
                Station {
                    le: at(balloon_radius(fore_y) - 0.05, fore_y),
                    te: at(balloon_radius(aft_y) - 0.02, aft_y),
                    thickness: 0.10,
                },
                Station {
                    le: at(span, fore_y - 0.35),
                    te: at(span, aft_y - 0.05),
                    thickness: 0.10,
                },
            ],
        );
    }

    // Gondola, slung under the belly. Its top must stay above the belly over
    // the gondola's whole length or the ends hang in space: the belly rises
    // from z = -0.75 at the middle to -0.70 by |y| = 0.7, and the gondola's
    // top sits at -0.66.
    beam(
        &mut m,
        Vec3::new(0.0, -0.7, -0.94),
        Vec3::new(0.0, 0.7, -0.94),
        0.18,
        0.28,
    );
    m
}

/// A quadcopter: an X-shaped frame of four arms with a propeller at each tip.
fn quadcopter() -> MeshData {
    let mut m = MeshData::default();
    // Reach along each arm. At 45 degrees this puts the tips at y = +/-1.56,
    // sizing the frame like its ~4 m siblings independently of the props.
    let reach = 2.2;

    // Hub, elongated along y: an X frame is otherwise symmetric fore and aft,
    // so this is what reads as a nose.
    beam(
        &mut m,
        Vec3::new(0.0, -0.45, 0.0),
        Vec3::new(0.0, 0.55, 0.0),
        0.25,
        0.14,
    );

    for i in 0..4 {
        let theta = i as f32 / 4.0 * std::f32::consts::TAU + std::f32::consts::FRAC_PI_4;
        let dir = Vec3::new(theta.cos(), theta.sin(), 0.0);
        let side = Vec3::new(-theta.sin(), theta.cos(), 0.0);
        let tip = dir * reach;

        // Arm, started at the origin so its end cap stays buried in the hub
        // rather than z-fighting against a hub face.
        beam(&mut m, Vec3::ZERO, tip, 0.09, 0.06);
        // Motor pod: a short, thicker beam along the arm at the tip.
        beam(&mut m, tip - dir * 0.18, tip + dir * 0.06, 0.14, 0.13);

        // Propeller: four blades radiating from a small inner radius, in a
        // plane clear of the motor pod's top face. Two crossed full-length
        // blades would be coplanar where they overlap and z-fight.
        //
        // A blade's chord is its short across-axis, not its long one, so the
        // fat 30% section here is what a 0.1 m chord needs to read as a solid
        // paddle -- and the propeller disc is horizontal, so these are the
        // surfaces a near-level camera catches edge-on most often.
        let hub = tip + Vec3::Z * 0.17;
        for k in 0..4 {
            let phi = k as f32 / 4.0 * std::f32::consts::TAU;
            let (c, s) = (phi.cos(), phi.sin());
            let blade = dir * c + side * s; // the blade's own long axis
            let across = (dir * -s + side * c) * 0.05; // half its width
            foil(
                &mut m,
                &[
                    Station {
                        le: hub + blade * 0.06 - across,
                        te: hub + blade * 0.06 + across,
                        thickness: 0.30,
                    },
                    Station {
                        le: hub + blade * 0.5 - across * 0.6,
                        te: hub + blade * 0.5 + across * 0.6,
                        thickness: 0.30,
                    },
                ],
            );
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    /// A vertex position keyed for exact matching. Adding zero folds `-0.0` to
    /// `+0.0` (IEEE), so a mirrored instance keys the same as its twin.
    fn vertex_key(p: [f32; 3]) -> [u32; 3] {
        p.map(|c| (c + 0.0).to_bits())
    }

    /// Asserts `m` is a closed surface: every undirected edge traversed exactly
    /// twice, once in each direction. That is what makes the mesh solid rather
    /// than a sheet, and -- because a triangle's winding is what decides which
    /// way it faces -- it also proves every outward hint in the mesh was signed
    /// correctly. A missing cap, a hole, a doubled face, or two triangles of
    /// one quad disagreeing all show up here.
    fn assert_closed(name: &str, m: &MeshData) {
        let mut edges: HashMap<([u32; 3], [u32; 3]), usize> = HashMap::new();
        for t in m.indices.chunks(3) {
            let k = [t[0], t[1], t[2]].map(|i| vertex_key(m.vertices[i as usize].position));
            for i in 0..3 {
                *edges.entry((k[i], k[(i + 1) % 3])).or_default() += 1;
            }
        }
        for (&(a, b), &count) in &edges {
            assert_eq!(count, 1, "{name}: edge traversed {count} times one way");
            let back = edges.get(&(b, a)).copied().unwrap_or(0);
            assert_eq!(back, 1, "{name}: edge has {back} matching reverse edges");
        }
    }

    /// A plain rectangular foil: chord 1 along -y, span 1 along +x, so its
    /// thickness direction works out to +z.
    fn test_foil(thickness: f32) -> MeshData {
        let mut m = MeshData::default();
        foil(
            &mut m,
            &[
                Station {
                    le: Vec3::new(0.0, 0.5, 0.0),
                    te: Vec3::new(0.0, -0.5, 0.0),
                    thickness,
                },
                Station {
                    le: Vec3::new(1.0, 0.5, 0.0),
                    te: Vec3::new(1.0, -0.5, 0.0),
                    thickness,
                },
            ],
        );
        m
    }

    #[test]
    fn foil_is_closed_and_carries_its_section_thickness() {
        let thickness = 0.12;
        let m = test_foil(thickness);
        // 2 surfaces * 8 chord panels * 2 tris, + 2 for the trailing edge,
        // + 2 caps * (1 nose tri + 7 quads).
        assert_eq!(m.indices.len() / 3, 64, "foil triangle count");
        assert_closed("foil", &m);
        // The whole point of the change: the surface stands off its chord plane
        // by half the section thickness, so it never disappears edge-on. Chord
        // is 1 here, and thickness is a fraction of chord.
        let peak = m
            .vertices
            .iter()
            .map(|v| v.position[2].abs())
            .fold(f32::MIN, f32::max);
        assert!(
            (peak - 0.5 * thickness).abs() < 1e-3,
            "half-thickness {peak}, want {}",
            0.5 * thickness
        );
    }

    /// The plane's wing and fin roots must sit inside its fuselage, so that each
    /// surface emerges from the skin instead of floating beside it. Walks both
    /// section outlines and demands real clearance, not a bare inequality, so a
    /// future tweak fails here before it grazes the skin and reopens the gap.
    ///
    /// This is the one thing `craft_meshes_are_closed` cannot see: it checks each
    /// part alone, and a wing floating clear of the body is still a perfectly
    /// closed solid. The wings did float, over their whole root chord.
    #[test]
    fn t1() {
        // Each root's section thickens normal to its own plane: the fin spans up
        // the x = 0 plane and so thickens across x, the wings lie flat and
        // thicken across z.
        let roots = [
            ("wing center", PLANE_WING_CENTER, Vec3::Z),
            ("fin root", PLANE_FIN_ROOT, Vec3::X),
        ];
        for (name, s, up) in roots {
            if let Some(p) = plane_root_proud_of_skin(&s, up) {
                panic!(
                    "{name}: point {p:?} stands {:.4} off the centerline and \
                     {:.4} above the belly, but the body reaches only {:.4} \
                     wide there",
                    p.x.abs(),
                    p.z,
                    plane_body_half_width(p.y, p.z)
                );
            }
        }
    }

    #[test]
    fn craft_meshes_are_closed() {
        // Craft only: `ground` is a single open quad, `line` deliberately has
        // no end caps, and `arrow`'s neck rim is left open. The craft's parts
        // interpenetrate but never share a vertex, so the union's edges are
        // just the sum of the parts' and each part being closed is enough.
        for style in [
            CraftStyle::Plane,
            CraftStyle::Rocket,
            CraftStyle::Balloon,
            CraftStyle::Quadcopter,
        ] {
            assert_closed(&format!("{style:?}"), &craft(style));
        }
    }

    fn all_meshes() -> Vec<(&'static str, MeshData)> {
        vec![
            ("ground", ground(2000.0)),
            ("plane", craft(CraftStyle::Plane)),
            ("rocket", craft(CraftStyle::Rocket)),
            ("balloon", craft(CraftStyle::Balloon)),
            ("quadcopter", craft(CraftStyle::Quadcopter)),
            ("arrow", arrow()),
            ("line", line()),
        ]
    }

    #[test]
    fn naca_section_is_closed_at_the_nose_and_open_at_the_tail() {
        let t = 0.12;
        // The leading edge is a single point: both surfaces meet there.
        assert_eq!(naca_half_thickness(0.0, t), 0.0);
        // The trailing edge must stay strictly open, or its closing quad has
        // zero area and a NaN normal. This is why the section uses the -0.1015
        // coefficient rather than the closed -0.1036 one.
        let tail = naca_half_thickness(1.0, t);
        assert!(tail > 0.0, "trailing edge closed ({tail})");
        assert!((tail - 0.0105 * t).abs() < 1e-4, "trailing edge {tail}");
        // Maximum thickness is `t`, so half of it is t/2, at ~30% chord.
        let peak = (0..=1000)
            .map(|i| naca_half_thickness(i as f32 / 1000.0, t))
            .fold(f32::MIN, f32::max);
        assert!((peak - 0.5 * t).abs() < 1e-3, "peak half-thickness {peak}");
    }

    #[test]
    fn meshes_are_well_formed() {
        for (name, m) in all_meshes() {
            assert!(!m.vertices.is_empty(), "{name}: no vertices");
            assert_eq!(m.indices.len() % 3, 0, "{name}: partial triangle");
            // Indices are u16 and no face shares a vertex, so this is a real
            // ceiling -- the foil-heavy quadcopter spends ~3400 of it. The
            // `as u16` in `tri` wraps rather than panicking, and a wrapped
            // index still lands in range, so the check below cannot see it.
            assert!(
                m.vertices.len() <= u16::MAX as usize,
                "{name}: {} vertices overflows u16 indices",
                m.vertices.len()
            );
            for &i in &m.indices {
                assert!(
                    (i as usize) < m.vertices.len(),
                    "{name}: index out of range"
                );
            }
            for v in &m.vertices {
                let len = Vec3::from_array(v.normal).length();
                assert!((len - 1.0).abs() < 1e-4, "{name}: non-unit normal {len}");
                for c in v.position {
                    assert!(c.is_finite(), "{name}: non-finite position");
                }
            }
        }
    }

    #[test]
    fn craft_noses_point_along_positive_y() {
        for style in [
            CraftStyle::Plane,
            CraftStyle::Rocket,
            CraftStyle::Balloon,
            CraftStyle::Quadcopter,
        ] {
            let m = craft(style);
            let max_y = m
                .vertices
                .iter()
                .map(|v| v.position[1])
                .fold(f32::MIN, f32::max);
            let min_y = m
                .vertices
                .iter()
                .map(|v| v.position[1])
                .fold(f32::MAX, f32::min);
            // Craft straddle the origin, nose forward and tail aft, so a pose
            // rotation spins them about their middle and not their tail.
            assert!(
                max_y > 0.0,
                "{style:?}: no nose ahead of the origin ({max_y})"
            );
            assert!(
                min_y < 0.0,
                "{style:?}: no tail behind the origin ({min_y})"
            );
            // Meshes are authored around a ~4 m base and scaled per craft from
            // its mass, so this floor is not a style budget -- it only catches a
            // mesh that collapsed or was never authored.
            let length = max_y - min_y;
            assert!(length >= 0.25, "{style:?}: too short ({length} m)");
        }
    }

    #[test]
    fn arrow_is_unit_length_and_slim() {
        // The marker arrow must span exactly y = -0.5..0.5 (unit length, so
        // the instance scale equals the arrow length in meters) and stay
        // narrow relative to its length.
        let m = arrow();
        let max_y = m
            .vertices
            .iter()
            .map(|v| v.position[1])
            .fold(f32::MIN, f32::max);
        let min_y = m
            .vertices
            .iter()
            .map(|v| v.position[1])
            .fold(f32::MAX, f32::min);
        assert_eq!(max_y, 0.5);
        assert_eq!(min_y, -0.5);
        for axis in [0usize, 2] {
            let extent = m
                .vertices
                .iter()
                .map(|v| v.position[axis].abs())
                .fold(f32::MIN, f32::max);
            assert!(extent <= 0.15, "axis {axis} half-width {extent}");
        }
    }

    // The lock-beam cylinder must be unit length along y (so the instance
    // scale equals the beam length in meters) and stay exactly LINE_RADIUS
    // from the axis in x/z (so the drawn thickness is a fixed 0.25 m).
    #[test]
    fn line_is_unit_length_and_fixed_radius() {
        let m = line();
        let max_y = m
            .vertices
            .iter()
            .map(|v| v.position[1])
            .fold(f32::MIN, f32::max);
        let min_y = m
            .vertices
            .iter()
            .map(|v| v.position[1])
            .fold(f32::MAX, f32::min);
        assert_eq!(max_y, 0.5);
        assert_eq!(min_y, -0.5);
        for v in &m.vertices {
            let r = (v.position[0].powi(2) + v.position[2].powi(2)).sqrt();
            assert!(
                (r - LINE_RADIUS).abs() < 1e-6,
                "radius {r} != {LINE_RADIUS}"
            );
        }
    }

    #[test]
    fn ground_is_flat_and_faces_up() {
        let m = ground(100.0);
        for v in &m.vertices {
            assert_eq!(v.position[2], 0.0);
            assert_eq!(v.normal, [0.0, 0.0, 1.0]);
        }
    }

    #[test]
    fn triangle_winding_matches_outward_normals() {
        // For every triangle, the CCW-computed normal must equal the stored
        // (outward) normal -- otherwise back-face culling would hide it.
        for (name, m) in all_meshes() {
            for t in m.indices.chunks(3) {
                let [a, b, c] =
                    [t[0], t[1], t[2]].map(|i| Vec3::from_array(m.vertices[i as usize].position));
                let winding_normal = (b - a).cross(c - a).normalize();
                let stored = Vec3::from_array(m.vertices[t[0] as usize].normal);
                assert!(
                    winding_normal.dot(stored) > 0.99,
                    "{name}: winding disagrees with normal"
                );
            }
        }
    }
}

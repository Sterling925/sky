// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! Procedural, flat-shaded meshes for the ground, craft styles, and path
//! markers.
//!
//! Model space: nose `+y`, up `+z`, right `+x`. Base craft are ~4 m long and
//! get scaled per craft from its mass. Vertices are duplicated per face for
//! hard flat-shaded normals; winding is counter-clockwise seen from outside
//! (wgpu front face), with thin surfaces (wings, fins) emitted double-sided.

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
        let base = self.vertices.len() as u16;
        for p in [a, b, c] {
            self.vertices.push(Vertex {
                position: p.to_array(),
                normal: normal.to_array(),
            });
        }
        self.indices.extend([base, base + 1, base + 2]);
    }

    /// A thin surface visible from both sides (culling stays on).
    fn tri_double(&mut self, a: Vec3, b: Vec3, c: Vec3) {
        let normal = (b - a).cross(c - a).normalize();
        self.tri(a, b, c, normal);
        self.tri(a, c, b, -normal);
    }

    fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, outward: Vec3) {
        self.tri(a, b, c, outward);
        self.tri(a, c, d, outward);
    }

    fn quad_double(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3) {
        self.tri_double(a, b, c);
        self.tri_double(a, c, d);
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
        CraftStyle::Dart => dart(),
    }
}

/// Default style: a plain elongated 3D triangle (a stretched tetrahedron).
fn dart() -> MeshData {
    let mut m = MeshData::default();
    elongated_tetra(&mut m, 2.2, 1.8, 0.7, 0.55);
    m
}

/// An elongated tetrahedron: nose on `+y`, triangular base at `-y` with the
/// apex of the base pointing up.
fn elongated_tetra(m: &mut MeshData, nose_y: f32, base_y: f32, half_width: f32, height: f32) {
    let nose = Vec3::new(0.0, nose_y, 0.0);
    let left = Vec3::new(-half_width, -base_y, 0.0);
    let right = Vec3::new(half_width, -base_y, 0.0);
    let top = Vec3::new(0.0, -base_y, height);
    m.tri(nose, right, left, -Vec3::Z); // belly
    m.tri(nose, left, top, -Vec3::X); // left side
    m.tri(nose, top, right, Vec3::X); // right side
    m.tri(left, right, top, -Vec3::Y); // base cap
}

/// A slim fuselage with swept main wings and a tail.
fn plane() -> MeshData {
    let mut m = MeshData::default();
    elongated_tetra(&mut m, 2.0, 2.0, 0.3, 0.4);

    // Swept main wings: thin double-sided triangles just above the belly.
    let z = 0.08;
    for side in [1.0f32, -1.0] {
        m.tri_double(
            Vec3::new(side * 0.15, 0.6, z),
            Vec3::new(side * 0.15, -0.5, z),
            Vec3::new(side * 1.9, -1.0, z),
        );
        // Horizontal tail.
        m.tri_double(
            Vec3::new(side * 0.08, -1.5, 0.15),
            Vec3::new(side * 0.08, -2.0, 0.15),
            Vec3::new(side * 0.85, -2.05, 0.15),
        );
    }
    // Vertical tail fin in the x = 0 plane.
    m.tri_double(
        Vec3::new(0.0, -1.4, 0.35),
        Vec3::new(0.0, -2.0, 0.3),
        Vec3::new(0.0, -2.05, 1.0),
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

    // Three fins, evenly spaced around the tail.
    for i in 0..3 {
        let theta = i as f32 / 3.0 * std::f32::consts::TAU + std::f32::consts::FRAC_PI_2;
        let dir = Vec3::new(theta.cos(), 0.0, theta.sin());
        let at = |radial: f32, y: f32| dir * radial + Vec3::new(0.0, y, 0.0);
        m.quad_double(at(0.3, -0.9), at(0.35, -2.0), at(1.0, -2.3), at(1.0, -1.8));
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_meshes() -> Vec<(&'static str, MeshData)> {
        vec![
            ("ground", ground(2000.0)),
            ("dart", craft(CraftStyle::Dart)),
            ("plane", craft(CraftStyle::Plane)),
            ("rocket", craft(CraftStyle::Rocket)),
            ("arrow", arrow()),
            ("line", line()),
        ]
    }

    #[test]
    fn meshes_are_well_formed() {
        for (name, m) in all_meshes() {
            assert!(!m.vertices.is_empty(), "{name}: no vertices");
            assert_eq!(m.indices.len() % 3, 0, "{name}: partial triangle");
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
        for style in [CraftStyle::Dart, CraftStyle::Plane, CraftStyle::Rocket] {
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
            assert!(max_y > 1.5, "{style:?}: nose too short ({max_y})");
            assert!(min_y < -1.5, "{style:?}: tail too short ({min_y})");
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

// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! Pure pose and camera math (no wgpu types).
//!
//! World: right-handed ENU -- `+x` east, `+y` north, `+z` up.
//! Model space: nose `+y`, up `+z`, right `+x`.
//! Azimuth is compass degrees clockwise from north, which is a *negative*
//! rotation about `+z` in a right-handed frame.

use glam::{Mat4, Quat, Vec3};

use crate::types::Location;

pub const FOV_Y_DEG: f32 = 60.0;
pub const Z_NEAR: f32 = 0.5;
pub const Z_FAR: f32 = 20_000.0;

/// Orientation of a pose as a rotation from model space to world space.
///
/// Applied nose-first: yaw (azimuth), then pitch about the body x axis, then
/// roll about the body y (nose) axis.
pub fn pose_quat(l: &Location) -> Quat {
    Quat::from_rotation_z(-(l.a.to_radians() as f32))
        * Quat::from_rotation_x(l.p.to_radians() as f32)
        * Quat::from_rotation_y(l.r.to_radians() as f32)
}

/// World-space position of a pose (f64 -> f32 at this boundary).
pub fn position(l: &Location) -> Vec3 {
    Vec3::new(l.x as f32, l.y as f32, l.z as f32)
}

/// Model-to-world matrix for a craft at `l` with uniform `scale`.
pub fn model_matrix(l: &Location, scale: f32) -> Mat4 {
    Mat4::from_scale_rotation_translation(Vec3::splat(scale), pose_quat(l), position(l))
}

/// View matrix for a camera at `cam`, looking along its nose direction.
///
/// Built from the pose quaternion rather than a fixed world-up, so pitch +-90
/// degrees has no gimbal problem.
pub fn view_matrix(cam: &Location) -> Mat4 {
    let q = pose_quat(cam);
    glam::camera::rh::view::look_to_mat4(position(cam), q * Vec3::Y, q * Vec3::Z)
}

/// Perspective projection with wgpu's clip-space conventions (y-up, 0..1
/// depth -- glam calls this the `directx` convention).
pub fn projection(aspect: f32) -> Mat4 {
    glam::camera::rh::proj::directx::perspective(
        FOV_Y_DEG.to_radians(),
        aspect.max(1e-6),
        Z_NEAR,
        Z_FAR,
    )
}

/// Combined view-projection matrix.
pub fn view_proj(cam: &Location, aspect: f32) -> Mat4 {
    projection(aspect) * view_matrix(cam)
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-5;

    fn loc(x: f64, y: f64, z: f64, p: f64, a: f64, r: f64) -> Location {
        Location { x, y, z, p, a, r }
    }

    fn assert_vec3_eq(actual: Vec3, expected: Vec3) {
        assert!(
            actual.distance(expected) < 1e-4,
            "expected {expected:?}, got {actual:?}"
        );
    }

    #[test]
    fn azimuth_zero_points_north() {
        let q = pose_quat(&loc(0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
        assert_vec3_eq(q * Vec3::Y, Vec3::Y); // nose north
        assert_vec3_eq(q * Vec3::Z, Vec3::Z); // up stays up
    }

    #[test]
    fn azimuth_90_points_east() {
        let q = pose_quat(&loc(0.0, 0.0, 0.0, 0.0, 90.0, 0.0));
        assert_vec3_eq(q * Vec3::Y, Vec3::X); // nose east
        assert_vec3_eq(q * Vec3::Z, Vec3::Z);
    }

    #[test]
    fn pitch_90_points_up() {
        let q = pose_quat(&loc(0.0, 0.0, 0.0, 90.0, 0.0, 0.0));
        assert_vec3_eq(q * Vec3::Y, Vec3::Z); // nose straight up
    }

    #[test]
    fn positive_roll_drops_right_wing() {
        // Heading north, roll +90: the craft's up tilts east (right wing down).
        let q = pose_quat(&loc(0.0, 0.0, 0.0, 0.0, 0.0, 90.0));
        assert_vec3_eq(q * Vec3::Z, Vec3::X);
        assert_vec3_eq(q * Vec3::Y, Vec3::Y); // nose unchanged by roll
    }

    #[test]
    fn point_ahead_projects_to_clip_center() {
        for (az, target) in [
            (0.0, Vec3::new(0.0, 100.0, 0.0)),    // north
            (90.0, Vec3::new(100.0, 0.0, 0.0)),   // east
            (180.0, Vec3::new(0.0, -100.0, 0.0)), // south
        ] {
            let vp = view_proj(&loc(0.0, 0.0, 0.0, 0.0, az, 0.0), 16.0 / 9.0);
            let clip = vp * target.extend(1.0);
            let ndc = clip.truncate() / clip.w;
            assert!(ndc.x.abs() < EPS, "az {az}: ndc.x = {}", ndc.x);
            assert!(ndc.y.abs() < EPS, "az {az}: ndc.y = {}", ndc.y);
            assert!(ndc.z > 0.0 && ndc.z < 1.0, "az {az}: ndc.z = {}", ndc.z);
        }
    }

    #[test]
    fn point_above_projects_upward_in_clip_space() {
        let vp = view_proj(&loc(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 1.0);
        let clip = vp * glam::Vec4::new(0.0, 100.0, 10.0, 1.0);
        let ndc_y = clip.y / clip.w;
        assert!(ndc_y > 0.0, "point above the view axis must have +y in NDC");
    }

    #[test]
    fn model_matrix_places_nose_forward_and_scales() {
        // Craft at (10, 20, 30) heading east, scale 2: model-space nose (0,1,0)
        // lands 2m east of the position.
        let m = model_matrix(&loc(10.0, 20.0, 30.0, 0.0, 90.0, 0.0), 2.0);
        let nose = m.transform_point3(Vec3::Y);
        assert_vec3_eq(nose, Vec3::new(12.0, 20.0, 30.0));
    }

    #[test]
    fn projection_uses_zero_to_one_depth() {
        let p = projection(1.0);
        // A point at the near plane maps to depth 0, far plane to depth 1.
        let near = p * glam::Vec4::new(0.0, 0.0, -Z_NEAR, 1.0);
        let far = p * glam::Vec4::new(0.0, 0.0, -Z_FAR, 1.0);
        assert!((near.z / near.w).abs() < 1e-4);
        assert!((far.z / far.w - 1.0).abs() < 1e-4);
    }
}

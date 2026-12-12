//! Shared 2D affine transform data type (neutral module).
//!
//! Holds the persisted `Transform` fields plus its egui-independent
//! normalization/flip/scale logic. egui-typed convenience methods
//! (`from_position`, `pos`, `local_to_world`, ...) remain as inherent impls
//! in `crate::shapes`, preserving existing call syntax.

use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

pub const EPS: f32 = 1e-5;
pub const MIN_SCALE: f32 = 1e-3;

fn default_scale() -> [f32; 2] {
    [1.0, 1.0]
}

#[inline]
pub fn clean_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

#[inline]
pub fn normalize_angle_rad(mut angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    angle %= TAU;
    if angle > PI {
        angle -= TAU;
    } else if angle <= -PI {
        angle += TAU;
    }
    angle
}

#[inline]
pub fn sanitize_scale_component(s: f32) -> f32 {
    if !s.is_finite() {
        return 1.0;
    }
    if s.abs() < MIN_SCALE {
        if s.is_sign_negative() {
            -MIN_SCALE
        } else {
            MIN_SCALE
        }
    } else {
        s.clamp(-1000.0, 1000.0)
    }
}

/// Independent 2D affine transform: `world = Translate(position) * Rotate(rotation) * Scale(scale) * local`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    pub position: [f32; 2],
    /// Rotation in radians around `position`.
    #[serde(default)]
    pub rotation: f32,
    /// Local scale factors (negative sign represents reflection/flip).
    #[serde(default = "default_scale")]
    pub scale: [f32; 2],
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0],
            rotation: 0.0,
            scale: [1.0, 1.0],
        }
    }
}

impl Transform {
    pub fn normalize(&mut self) {
        self.position[0] = clean_f32(self.position[0], 0.0);
        self.position[1] = clean_f32(self.position[1], 0.0);
        self.rotation = normalize_angle_rad(self.rotation);
        self.scale[0] = sanitize_scale_component(self.scale[0]);
        self.scale[1] = sanitize_scale_component(self.scale[1]);
    }
    /// Exact algebraic horizontal mirror across the vertical axis `x = pivot_x`.
    /// Preserves exact reflected world coordinates even when rotated and non-uniformly scaled.
    pub fn flip_horizontal_around(&mut self, pivot_x: f32) {
        let px = clean_f32(pivot_x, 0.0);
        self.position[0] = 2.0 * px - self.position[0];
        self.rotation = normalize_angle_rad(-self.rotation);
        self.scale[0] = -self.scale[0];
    }
    /// Exact algebraic vertical mirror across the horizontal axis `y = pivot_y`.
    /// Preserves exact reflected world coordinates even when rotated and non-uniformly scaled.
    pub fn flip_vertical_around(&mut self, pivot_y: f32) {
        let py = clean_f32(pivot_y, 0.0);
        self.position[1] = 2.0 * py - self.position[1];
        self.rotation = normalize_angle_rad(-self.rotation);
        self.scale[1] = -self.scale[1];
    }
    /// Mean absolute scale factor (useful for stroke width scaling or tolerance projection).
    pub fn mean_abs_scale(&self) -> f32 {
        (self.scale[0].abs() + self.scale[1].abs()) * 0.5
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

// Scene shader: one pipeline draws the ground and the craft, branching on
// params.y (shading mode). Colors are linear; the sRGB target encodes them.

struct Globals {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    time: f32,
    sun_dir: vec3<f32>, // unit vector pointing toward the sun
    _pad: f32,
};

struct ModelU {
    model: mat4x4<f32>,
    color: vec4<f32>,
    // x: engine glow 0..1, y: shading mode (0 = craft, 1 = grass)
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> globals: Globals;
@group(1) @binding(0) var<uniform> obj: ModelU;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) model_y: f32,
};

@vertex
fn vs_main(@location(0) pos: vec3<f32>, @location(1) normal: vec3<f32>) -> VsOut {
    var out: VsOut;
    let world = obj.model * vec4<f32>(pos, 1.0);
    out.clip = globals.view_proj * world;
    out.world_pos = world.xyz;
    // Rigid + uniform scale, so rotating the normal by the model matrix is fine.
    out.normal = normalize((obj.model * vec4<f32>(normal, 0.0)).xyz);
    out.model_y = pos.y;
    return out;
}

fn hash2(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

const SKY_HORIZON: vec3<f32> = vec3<f32>(0.55, 0.75, 0.95);

fn grass_color(world_xy: vec2<f32>) -> vec3<f32> {
    // Video-game field: 4 m noise cells over a faint 32 m checker.
    let cell = floor(world_xy / 4.0);
    let n = hash2(cell);
    let tile = floor(world_xy / 32.0);
    let checker = f32((i32(tile.x) + i32(tile.y)) & 1);
    var base = mix(vec3<f32>(0.06, 0.26, 0.05), vec3<f32>(0.11, 0.38, 0.08), n);
    return base * (1.0 + 0.12 * checker);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let diffuse = max(dot(n, globals.sun_dir), 0.0);
    let light = 0.35 + 0.75 * diffuse;

    var base: vec3<f32>;
    if (obj.params.y > 0.5) {
        base = grass_color(in.world_pos.xy);
    } else {
        base = obj.color.rgb;
    }
    var color = base * light;

    // Engine glow: warm emissive confined to the tail (model -y), craft only.
    if (obj.params.y < 0.5 && obj.params.x > 0.0) {
        let tail = clamp((-in.model_y - 1.3) / 0.9, 0.0, 1.0);
        color += vec3<f32>(1.0, 0.5, 0.15) * tail * tail * obj.params.x * 0.55;
    }

    // Distance haze toward the horizon color.
    let dist = length(in.world_pos - globals.camera_pos);
    let fog = 1.0 - exp(-dist / 4000.0);
    color = mix(color, SKY_HORIZON, fog);

    return vec4<f32>(color, 1.0);
}

// --- Path markers: instanced arrows sharing only the globals bind group ---

// Rotates v by the unit quaternion q (xyzw).
fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

struct MarkerOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

@vertex
fn vs_marker(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // Per-instance attributes; see MarkerInstance in shared.rs.
    @location(2) i_pos_scale: vec4<f32>, // xyz world position, w uniform scale
    @location(3) i_rot: vec4<f32>,       // pose quaternion, xyzw
    @location(4) i_color: vec4<f32>,     // rgb used, w is padding
) -> MarkerOut {
    var out: MarkerOut;
    let world = quat_rotate(i_rot, pos) * i_pos_scale.w + i_pos_scale.xyz;
    out.clip = globals.view_proj * vec4<f32>(world, 1.0);
    out.world_pos = world;
    // Rigid rotation + uniform scale, so rotating the normal is exact.
    out.normal = quat_rotate(i_rot, normal);
    out.color = i_color.rgb;
    return out;
}

@fragment
fn fs_marker(in: MarkerOut) -> @location(0) vec4<f32> {
    // Same diffuse-plus-fog shading as fs_main, minus grass and engine glow.
    let n = normalize(in.normal);
    let light = 0.35 + 0.75 * max(dot(n, globals.sun_dir), 0.0);
    var color = in.color * light;
    let dist = length(in.world_pos - globals.camera_pos);
    let fog = 1.0 - exp(-dist / 4000.0);
    color = mix(color, SKY_HORIZON, fog);
    return vec4<f32>(color, 1.0);
}

// --- Lock beams: instanced translucent HUD lines between the two craft ---

struct LineOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>, // rgb + opacity, passed straight through
};

@vertex
fn vs_line(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>, // unused: the beam is unlit
    // Per-instance attributes; see LineInstance in shared.rs.
    @location(2) i_center_len: vec4<f32>, // xyz beam center, w beam length
    @location(3) i_rot: vec4<f32>,        // quaternion +y -> beam direction, xyzw
    @location(4) i_color: vec4<f32>,      // rgb color, w opacity
) -> LineOut {
    var out: LineOut;
    // Stretch the unit cylinder along its own +y by the beam length (the
    // radius in x/z stays fixed), then orient and place it in the world.
    let stretched = vec3<f32>(pos.x, pos.y * i_center_len.w, pos.z);
    let world = quat_rotate(i_rot, stretched) + i_center_len.xyz;
    out.clip = globals.view_proj * vec4<f32>(world, 1.0);
    out.color = i_color;
    return out;
}

@fragment
fn fs_line(in: LineOut) -> @location(0) vec4<f32> {
    // Flat, unlit, no fog: a constant-color HUD beam. Blended at its opacity.
    return in.color;
}

// --- HUD: screen-space stroke quads drawn over everything ---

struct HudOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>, // rgb + opacity, passed straight through
};

@vertex
fn vs_hud(
    // See HudVertex in hud/mod.rs. Positions arrive already in normalized
    // device coordinates - the HUD is laid out in pixels on the CPU, which is
    // where the window size is known - so there is nothing to transform and
    // this pipeline reads no uniforms.
    @location(0) pos: vec2<f32>,
    @location(1) color: vec4<f32>,
) -> HudOut {
    var out: HudOut;
    out.clip = vec4<f32>(pos, 0.0, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fs_hud(in: HudOut) -> @location(0) vec4<f32> {
    // Flat, unlit, no fog: constant-color strokes. Blended at their opacity.
    return in.color;
}

// --- Sky background: a fullscreen triangle shaded by view direction ---

struct SkyOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) i: u32) -> SkyOut {
    // One triangle covering the whole screen: (-1,-1), (3,-1), (-1,3).
    let ndc = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    var out: SkyOut;
    out.clip = vec4<f32>(ndc, 0.0, 1.0);
    out.ndc = ndc;
    return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    // Unproject to a world-space view ray for a pitch-correct gradient.
    let far = globals.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let dir = normalize(far.xyz / far.w - globals.camera_pos);

    let zenith = vec3<f32>(0.07, 0.32, 0.77);
    let elevation = smoothstep(0.0, 0.45, dir.z);
    var color = mix(SKY_HORIZON, zenith, elevation);
    // Soft sun glow.
    let toward_sun = max(dot(dir, globals.sun_dir), 0.0);
    color += vec3<f32>(1.0, 0.9, 0.7) * pow(toward_sun, 64.0) * 0.45;
    return vec4<f32>(color, 1.0);
}

// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! The wgpu renderer: pipelines, uniforms, and the per-frame draw path shared
//! by the window surface and offscreen textures.

use glam::{Mat4, Quat, Vec3};

use crate::camera;
use crate::mesh::{self, MeshData, Vertex};
use crate::shared::{LineInstance, MarkerInstance, SceneSnapshot};
use crate::types::CraftStyle;

/// Ground plane half-extent, meters.
const GROUND_HALF_SIZE: f32 = 4000.0;
/// Sky clear color (linear RGB).
pub(crate) const SKY_COLOR: wgpu::Color = wgpu::Color {
    r: 0.13,
    g: 0.35,
    b: 0.78,
    a: 1.0,
};
/// Dynamic-offset stride per object slot; 256 satisfies every device's
/// `min_uniform_buffer_offset_alignment`.
const OBJECT_SLOT: u64 = 256;
/// Object slots: ground, craft a, craft b.
const OBJECT_COUNT: u64 = 3;
/// Opacity of the "lock" connector beams (0 = transparent, 1 = opaque).
const LINE_OPACITY: f32 = 0.5;
/// Most connector beams drawn at once: one per craft (both may set `lock`).
const MAX_LINES: usize = 2;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 3],
    time: f32,
    sun_dir: [f32; 3],
    _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ModelUniform {
    model: [[f32; 4]; 4],
    color: [f32; 4],
    /// x: engine glow, y: shading mode (0 = craft, 1 = grass).
    params: [f32; 4],
}

struct GpuMesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
}

impl GpuMesh {
    fn new(device: &wgpu::Device, data: &MeshData, label: &str) -> GpuMesh {
        use wgpu::util::DeviceExt;
        GpuMesh {
            vertices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(&data.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            }),
            indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(&data.indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
            index_count: data.indices.len() as u32,
        }
    }
}

pub(crate) struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    globals_buf: wgpu::Buffer,
    globals_bg: wgpu::BindGroup,
    objects_buf: wgpu::Buffer,
    objects_bg: wgpu::BindGroup,
    /// Slot order matches the object slots: [ground, craft_a, craft_b].
    meshes: [GpuMesh; 3],
    marker_pipeline: wgpu::RenderPipeline,
    marker_mesh: GpuMesh,
    /// Per-instance marker data; `None` until the first batch arrives, then
    /// grown by doubling.
    marker_instances: Option<wgpu::Buffer>,
    /// Capacity of `marker_instances`, in instances.
    marker_capacity: usize,
    marker_count: u32,
    /// Scene generation of the last instance-buffer upload.
    last_marker_gen: u64,
    /// Translucent always-on-top pipeline for the "lock" connector beams.
    line_pipeline: wgpu::RenderPipeline,
    line_mesh: GpuMesh,
    /// Per-instance beam data, rebuilt every frame (capacity [`MAX_LINES`]).
    line_instances: wgpu::Buffer,
    line_count: u32,
    sample_count: u32,
    /// Lazily (re)created whenever the target size changes.
    depth: Option<((u32, u32), wgpu::TextureView)>,
    msaa: Option<((u32, u32), wgpu::TextureView)>,
    format: wgpu::TextureFormat,
}

impl Renderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        sample_count: u32,
        styles: [CraftStyle; 2],
    ) -> Renderer {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky-scene-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/scene.wgsl").into()),
        });

        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky-globals-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let objects_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky-objects-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(size_of::<ModelUniform>() as u64),
                },
                count: None,
            }],
        });

        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sky-globals"),
            size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let objects_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sky-objects"),
            size: OBJECT_SLOT * OBJECT_COUNT,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky-globals-bg"),
            layout: &globals_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: globals_buf.as_entire_binding(),
            }],
        });
        let objects_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky-objects-bg"),
            layout: &objects_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &objects_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(size_of::<ModelUniform>() as u64),
                }),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky-pipeline-layout"),
            bind_group_layouts: &[Some(&globals_layout), Some(&objects_layout)],
            ..Default::default()
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky-scene-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                ..Default::default()
            },
            multiview_mask: None,
            cache: None,
        });

        // The sky background: no vertex buffers, no depth interaction, only
        // the globals bind group.
        let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky-background-layout"),
            bind_group_layouts: &[Some(&globals_layout)],
            ..Default::default()
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky-background-pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_sky"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_sky"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                ..Default::default()
            },
            multiview_mask: None,
            cache: None,
        });

        // Path markers: one arrow mesh drawn instanced; per-instance data
        // rides in a second vertex buffer, so like the sky background this
        // pipeline needs only the globals bind group.
        let marker_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky-marker-pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_marker"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<MarkerInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![
                            2 => Float32x4, 3 => Float32x4, 4 => Float32x4
                        ],
                    }),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_marker"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                ..Default::default()
            },
            multiview_mask: None,
            cache: None,
        });

        // Lock beams: the same instanced cylinder as a marker, but translucent
        // (alpha blended) and always-on-top (depth test always passes and never
        // writes), so the beam reads as a HUD line over the scene. Shares the
        // marker's vertex-buffer layout (mesh verts + three Float32x4 instance
        // attributes) and the globals-only bind group.
        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky-line-pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_line"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<LineInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![
                            2 => Float32x4, 3 => Float32x4, 4 => Float32x4
                        ],
                    }),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_line"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                ..Default::default()
            },
            multiview_mask: None,
            cache: None,
        });

        let meshes = [
            GpuMesh::new(device, &mesh::ground(GROUND_HALF_SIZE), "sky-ground"),
            GpuMesh::new(device, &mesh::craft(styles[0]), "sky-craft-a"),
            GpuMesh::new(device, &mesh::craft(styles[1]), "sky-craft-b"),
        ];
        let marker_mesh = GpuMesh::new(device, &mesh::arrow(), "sky-marker");
        let line_mesh = GpuMesh::new(device, &mesh::line(), "sky-line");
        let line_instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sky-line-instances"),
            size: (MAX_LINES * size_of::<LineInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Renderer {
            device: device.clone(),
            queue: queue.clone(),
            pipeline,
            sky_pipeline,
            globals_buf,
            globals_bg,
            objects_buf,
            objects_bg,
            meshes,
            marker_pipeline,
            marker_mesh,
            marker_instances: None,
            marker_capacity: 0,
            marker_count: 0,
            last_marker_gen: 0,
            line_pipeline,
            line_mesh,
            line_instances,
            line_count: 0,
            sample_count,
            depth: None,
            msaa: None,
            format,
        }
    }

    /// Renders one frame of the scene into `target`.
    pub fn render_frame(
        &mut self,
        target: &wgpu::TextureView,
        size: (u32, u32),
        snap: &SceneSnapshot,
    ) {
        if size.0 == 0 || size.1 == 0 {
            return;
        }
        self.ensure_targets(size);

        let aspect = size.0 as f32 / size.1 as f32;
        let view_proj = camera::view_proj(&snap.camera, aspect);
        let globals = Globals {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            camera_pos: camera::position(&snap.camera).to_array(),
            time: 0.0,
            sun_dir: glam::Vec3::new(0.4, 0.25, 0.88).normalize().to_array(),
            _pad: 0.0,
        };
        self.queue
            .write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));

        let objects = [
            ModelUniform {
                model: Mat4::IDENTITY.to_cols_array_2d(),
                color: [0.0, 0.0, 0.0, 1.0], // grass color is procedural
                params: [0.0, 1.0, 0.0, 0.0],
            },
            craft_uniform(&snap.craft[0]),
            craft_uniform(&snap.craft[1]),
        ];
        let mut object_bytes = vec![0u8; (OBJECT_SLOT * OBJECT_COUNT) as usize];
        for (i, obj) in objects.iter().enumerate() {
            let start = i * OBJECT_SLOT as usize;
            let bytes = bytemuck::bytes_of(obj);
            object_bytes[start..start + bytes.len()].copy_from_slice(bytes);
        }
        self.queue.write_buffer(&self.objects_buf, 0, &object_bytes);

        if snap.marker_gen != self.last_marker_gen {
            self.upload_markers(&snap.markers);
            self.last_marker_gen = snap.marker_gen;
        }

        // Lock beams depend on the craft's live positions, so they are rebuilt
        // every frame (there are at most MAX_LINES of them).
        self.upload_lines(&line_instances(snap));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sky-frame"),
            });
        {
            let (color_view, resolve_target) = match &self.msaa {
                Some((_, msaa_view)) => (msaa_view, Some(target)),
                None => (target, None),
            };
            let depth_view = &self.depth.as_ref().expect("ensured above").1;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sky-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    depth_slice: None,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(SKY_COLOR),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            pass.set_bind_group(0, &self.globals_bg, &[]);
            pass.set_pipeline(&self.sky_pipeline);
            pass.draw(0..3, 0..1);

            pass.set_pipeline(&self.pipeline);
            for (i, gpu_mesh) in self.meshes.iter().enumerate() {
                pass.set_bind_group(1, &self.objects_bg, &[(i as u32) * OBJECT_SLOT as u32]);
                pass.set_vertex_buffer(0, gpu_mesh.vertices.slice(..));
                pass.set_index_buffer(gpu_mesh.indices.slice(..), wgpu::IndexFormat::Uint16);
                pass.draw_indexed(0..gpu_mesh.index_count, 0, 0..1);
            }

            // All path markers in one instanced draw; the globals bind
            // group set above is the only one this pipeline uses.
            if self.marker_count > 0 {
                let instances = self.marker_instances.as_ref().expect("uploaded above");
                pass.set_pipeline(&self.marker_pipeline);
                pass.set_vertex_buffer(0, self.marker_mesh.vertices.slice(..));
                pass.set_vertex_buffer(1, instances.slice(..));
                pass.set_index_buffer(
                    self.marker_mesh.indices.slice(..),
                    wgpu::IndexFormat::Uint16,
                );
                pass.draw_indexed(0..self.marker_mesh.index_count, 0, 0..self.marker_count);
            }

            // Lock beams last: translucent and always-on-top, so they composite
            // over the opaque scene and the markers. Reuses the globals bind
            // group set above.
            if self.line_count > 0 {
                pass.set_pipeline(&self.line_pipeline);
                pass.set_vertex_buffer(0, self.line_mesh.vertices.slice(..));
                pass.set_vertex_buffer(1, self.line_instances.slice(..));
                pass.set_index_buffer(self.line_mesh.indices.slice(..), wgpu::IndexFormat::Uint16);
                pass.draw_indexed(0..self.line_mesh.index_count, 0, 0..self.line_count);
            }
        }
        self.queue.submit([encoder.finish()]);
    }

    /// Uploads the marker instances, growing the buffer by doubling when the
    /// (append-only) set no longer fits.
    fn upload_markers(&mut self, markers: &[MarkerInstance]) {
        if markers.len() > self.marker_capacity {
            self.marker_capacity = markers.len().next_power_of_two().max(64);
            self.marker_instances = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sky-marker-instances"),
                size: (self.marker_capacity * size_of::<MarkerInstance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(buf) = &self.marker_instances {
            self.queue
                .write_buffer(buf, 0, bytemuck::cast_slice(markers));
        }
        self.marker_count = markers.len() as u32;
    }

    /// Writes this frame's lock beams into the fixed-capacity instance buffer.
    fn upload_lines(&mut self, lines: &[LineInstance]) {
        debug_assert!(
            lines.len() <= MAX_LINES,
            "too many lock beams: {}",
            lines.len()
        );
        if !lines.is_empty() {
            self.queue
                .write_buffer(&self.line_instances, 0, bytemuck::cast_slice(lines));
        }
        self.line_count = lines.len() as u32;
    }

    /// (Re)creates the depth and MSAA textures when the target size changes.
    fn ensure_targets(&mut self, size: (u32, u32)) {
        if self.depth.as_ref().is_some_and(|(s, _)| *s == size) {
            return;
        }
        let extent = wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        };
        let depth = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sky-depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: self.sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        self.depth = Some((size, depth.create_view(&Default::default())));

        self.msaa = (self.sample_count > 1).then(|| {
            let msaa = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("sky-msaa"),
                size: extent,
                mip_level_count: 1,
                sample_count: self.sample_count,
                dimension: wgpu::TextureDimension::D2,
                format: self.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            (size, msaa.create_view(&Default::default()))
        });
    }
}

fn craft_uniform(craft: &crate::shared::CraftSnapshot) -> ModelUniform {
    ModelUniform {
        model: camera::model_matrix(&craft.loc, craft.scale).to_cols_array_2d(),
        color: [craft.color[0], craft.color[1], craft.color[2], 1.0],
        params: [craft.glow, 0.0, 0.0, 0.0],
    }
}

/// Builds the "lock" connector beams for the current frame from the two craft.
///
/// A craft with `lock` set draws a beam to the other craft in its own color; if
/// both craft are locked, each beam stops at the A<->B midpoint so the two
/// colors split the line at the middle. Coincident-craft beams are skipped.
/// Kept GPU-free so the split-at-midpoint logic can be unit tested.
fn line_instances(snap: &SceneSnapshot) -> Vec<LineInstance> {
    let (a, b) = (&snap.craft[0], &snap.craft[1]);
    if !a.lock && !b.lock {
        return Vec::new();
    }
    let pa = camera::position(&a.loc);
    let pb = camera::position(&b.loc);
    let both = a.lock && b.lock;
    let mid = (pa + pb) * 0.5;
    let mut lines = Vec::with_capacity(MAX_LINES);
    if a.lock {
        lines.extend(beam(pa, if both { mid } else { pb }, a.color));
    }
    if b.lock {
        lines.extend(beam(pb, if both { mid } else { pa }, b.color));
    }
    lines
}

/// One beam from `from` to `to` in linear-RGB `color`, or `None` if the two
/// endpoints coincide (nothing meaningful to draw).
fn beam(from: Vec3, to: Vec3, color: [f32; 3]) -> Option<LineInstance> {
    let delta = to - from;
    let length = delta.length();
    if length <= 1e-4 {
        return None;
    }
    let rotation = Quat::from_rotation_arc(Vec3::Y, delta / length);
    let center = (from + to) * 0.5;
    Some(LineInstance {
        center_len: [center.x, center.y, center.z, length],
        rotation: rotation.to_array(),
        color: [color[0], color[1], color[2], LINE_OPACITY],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::{CraftSnapshot, SceneSnapshot};
    use crate::types::Location;
    use std::sync::Arc;

    const RED: [f32; 3] = [1.0, 0.0, 0.0];
    const BLUE: [f32; 3] = [0.0, 0.0, 1.0];

    fn craft_at(x: f64, color: [f32; 3], lock: bool) -> CraftSnapshot {
        CraftSnapshot {
            loc: Location {
                x,
                z: 10.0,
                ..Location::default()
            },
            style: CraftStyle::Dart,
            color,
            scale: 1.0,
            glow: 0.0,
            lock,
        }
    }

    fn snap(a: CraftSnapshot, b: CraftSnapshot) -> SceneSnapshot {
        SceneSnapshot {
            craft: [a, b],
            camera: Location::default(),
            markers: Arc::new(Vec::new()),
            marker_gen: 0,
        }
    }

    // t1: With neither craft locked, no connector beams are produced.
    #[test]
    fn t1() {
        let s = snap(craft_at(-10.0, RED, false), craft_at(10.0, BLUE, false));
        assert!(line_instances(&s).is_empty());
    }

    // t2: One craft locked yields a single full-length beam in that craft's
    // color at the configured opacity, centered on the A<->B midpoint.
    #[test]
    fn t2() {
        let s = snap(craft_at(-10.0, RED, true), craft_at(10.0, BLUE, false));
        let lines = line_instances(&s);
        assert_eq!(lines.len(), 1);
        let l = lines[0];
        assert_eq!(l.color, [1.0, 0.0, 0.0, LINE_OPACITY]);
        // Full separation is 20 m; the beam center sits at the origin midpoint.
        assert!(
            (l.center_len[3] - 20.0).abs() < 1e-3,
            "length {}",
            l.center_len[3]
        );
        assert!(l.center_len[0].abs() < 1e-3, "center x {}", l.center_len[0]);
    }

    // t3: Both craft locked yields two half-length beams, one per craft color,
    // that meet at the A<->B midpoint (red on A's side, blue on B's side).
    #[test]
    fn t3() {
        let s = snap(craft_at(-10.0, RED, true), craft_at(10.0, BLUE, true));
        let lines = line_instances(&s);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].color, [1.0, 0.0, 0.0, LINE_OPACITY]);
        assert_eq!(lines[1].color, [0.0, 0.0, 1.0, LINE_OPACITY]);
        for l in &lines {
            assert!(
                (l.center_len[3] - 10.0).abs() < 1e-3,
                "half length {}",
                l.center_len[3]
            );
        }
        assert!(
            (lines[0].center_len[0] + 5.0).abs() < 1e-3,
            "red x {}",
            lines[0].center_len[0]
        );
        assert!(
            (lines[1].center_len[0] - 5.0).abs() < 1e-3,
            "blue x {}",
            lines[1].center_len[0]
        );
    }

    // t4: A locked craft coincident with the other produces no beam (the
    // degenerate zero-length segment is skipped).
    #[test]
    fn t4() {
        let s = snap(craft_at(0.0, RED, true), craft_at(0.0, BLUE, false));
        assert!(line_instances(&s).is_empty());
    }
}

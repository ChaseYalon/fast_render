use std::sync::{Arc, OnceLock};

use cudarc::driver::CudaStream;
use ffmpeg_next::Rational;

use crate::Kernels;
use crate::cost_weights;
use crate::nodes::{
    Node, Processor,
    blur::Blur,
    color_change::ColorChange,
    concat::Concat,
    crop::Crop,
    fps_change::FpsChange,
    load::{self, Load},
    output::{EncodeSettings, Output},
    pancake::Pancake,
    saturation_change::SaturationChange,
    split::{END_OF_CLIP, Side, Split},
    transform::{Transform, TransformConfig},
    transition::{Transition, TransitionKind},
    trim::Trim,
};
use crate::project::ProjectConfig;

#[derive(Clone)]
pub struct Plan {
    pub op: Op,
    pub inputs: Vec<Arc<Plan>>,
    ///the device where the output buffer is
    pub output_on: Processor,
}

/// Which node a plan is, and only its own settings.
#[derive(Clone)]
pub enum Op {
    Load {
        file: String,
        /// (fps, frame count), read from the file header the first time it's needed
        meta: OnceLock<(Rational, u64)>,
    },
    Output {
        file: String,
        config: ProjectConfig,
    },
    Concat,
    ColorChange(f32),
    SaturationChange(f32),
    ///blur radius (sigma)
    Blur(f32),
    Transform(TransformConfig),
    Crop {
        lx: usize,
        ly: usize,
        rx: usize,
        ry: usize,
    },
    Trim {
        start: usize,
        end: usize,
    },
    /// One half of `SPLIT(input, at)`.
    Split {
        at: f64,
        side: Side,
    },
    FpsChange(Rational),
    Pancake,
    Transition {
        kind: TransitionKind,
        seconds: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevicePreference {
    CpuOnly,
    GpuOnly,
    PrefersCpu,
    PrefersGpu,
    Agnostic,
}

///What the node does to the clip (for reordering purposes)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeEffect {
    /// picks, drops or repeats whole frames; pixels untouched (Trim, Split, FpsChange)
    FrameSelection,
    /// changes pixel values in place (ColorChange, SaturationChange)
    PixelColor,
    /// moves pixels to new positions (Transform)
    PixelPosition,
    /// changes which pixels are visible through alpha (Crop)
    AlphaMask,
    /// can't be reordered at all (Load, Output, Blur, Pancake, Transition, Concat)
    Fixed,
}

/// What the optimizer needs to know about a node, so it never has to match on which node it is.
#[derive(Debug, Clone, Copy)]
pub struct NodeTraits {
    ///this means the value of ALL pixels are entirely independent of the values of all other pixels
    pub pixel_independent: bool,
    ///this means the value of ALL frames are entirely independent of all other frames
    pub frame_independent: bool,
    ///this represents what device the node runs on.
    pub device_preference: DevicePreference,
    ///this represents weather the node alters the number of frames in a clip
    pub alters_frame_count: bool,
    /// what this node changes
    pub effect: NodeEffect,
    /// effects this node can swap order with without changing the output
    pub swaps_with: &'static [NodeEffect], //this is a sucky data structure, TODO: make it a vec
    /// Merges this plan with a plan upstream of it into one op, if they can be:
    /// `fuse(this, upstream)`. None here means this node never fuses.
    pub fuse: Option<fn(&Plan, &Plan) -> Option<Op>>,
    /// Whether this op passes its input through unchanged, so it can be removed.
    pub does_nothing: Option<fn(&Op) -> bool>,
}

impl NodeTraits {
    /// Traits for a node that can't be reordered, fused or removed.
    pub fn new(
        pixel_independent: bool,
        frame_independent: bool,
        device_preference: DevicePreference,
        alters_frame_count: bool,
    ) -> NodeTraits {
        return NodeTraits {
            pixel_independent,
            frame_independent,
            device_preference,
            alters_frame_count,
            effect: NodeEffect::Fixed, //fallback value, gets overridden
            swaps_with: &[],
            fuse: None,
            does_nothing: None,
        };
    }
}

/// Frame index `seconds` in at `fps`.
fn frames_at(seconds: usize, fps: Rational) -> u64 {
    return seconds as u64 * fps.numerator() as u64 / fps.denominator() as u64;
}

/// Frames left of an input of `frames` frames after trimming it to [start, end) seconds.
fn trimmed(frames: u64, fps: Rational, start: usize, end: usize) -> u64 {
    return frames
        .min(frames_at(end, fps))
        .saturating_sub(frames_at(start, fps));
}

impl Plan {
    /// default is CPU output, optimizer will move to GPU if possible
    pub fn new(op: Op, inputs: Vec<Arc<Plan>>) -> Plan {
        return Plan {
            op,
            inputs,
            output_on: Processor::Cpu,
        };
    }

    pub fn load(file: &str) -> Plan {
        return Plan::new(
            Op::Load {
                file: file.to_string(),
                meta: OnceLock::new(),
            },
            vec![],
        );
    }

    pub fn with_inputs(&self, inputs: Vec<Arc<Plan>>) -> Plan {
        return Plan {
            inputs,
            ..self.clone()
        };
    }

    pub fn with_output_on(&self, output_on: Processor) -> Plan {
        return Plan {
            output_on,
            ..self.clone()
        };
    }

    pub fn traits(&self) -> NodeTraits {
        use DevicePreference::*;
        use NodeEffect::*;
        return match &self.op {
            Op::Load { .. } => NodeTraits::new(true, false, PrefersGpu, false),
            Op::Output { .. } => NodeTraits::new(false, false, PrefersGpu, false),
            Op::Blur(_) => NodeTraits::new(false, true, GpuOnly, false),
            Op::Pancake => NodeTraits::new(true, true, GpuOnly, false),
            Op::Transition { .. } => NodeTraits::new(true, true, GpuOnly, true),
            Op::Concat => NodeTraits::new(true, true, Agnostic, true),
            Op::ColorChange(strength) => NodeTraits {
                effect: PixelColor,
                // brightening turns a transform's transparent fill (Y=16) grey
                swaps_with: if *strength <= 0.5 {
                    &[FrameSelection, PixelColor, PixelPosition, AlphaMask]
                } else {
                    &[FrameSelection, PixelColor, AlphaMask]
                },
                // both darken or both brighten
                fuse: Some(|this, up| {
                    let (Op::ColorChange(a1), Op::ColorChange(a2)) = (&this.op, &up.op) else {
                        return None;
                    };
                    if *a1 <= 0.5 && *a2 <= 0.5 {
                        return Some(Op::ColorChange(2.0 * a1 * a2));
                    }
                    if *a1 >= 0.5 && *a2 >= 0.5 {
                        let k = 1.0 - (1.0 - (2.0 * a1 - 1.0)) * (1.0 - (2.0 * a2 - 1.0));
                        return Some(Op::ColorChange(0.5 + k / 2.0));
                    }
                    return None;
                }),
                does_nothing: Some(|op| matches!(op, Op::ColorChange(s) if *s == 0.5)),
                ..NodeTraits::new(true, true, GpuOnly, false)
            },
            Op::SaturationChange(factor) => NodeTraits {
                effect: PixelColor,
                // boosting clamps, so it no longer swaps with other color changes
                swaps_with: if *factor <= 1.0 {
                    &[FrameSelection, PixelColor, PixelPosition, AlphaMask]
                } else {
                    &[FrameSelection, PixelPosition, AlphaMask]
                },
                // c -> 128 + (c - 128) * f, so two multiply; only exact when the upstream one
                // can't clamp (f2 <= 1), since one merged pass never clamps in between
                fuse: Some(|this, up| match (&this.op, &up.op) {
                    (Op::SaturationChange(f1), Op::SaturationChange(f2)) if *f2 <= 1.0 => {
                        Some(Op::SaturationChange(f1 * f2))
                    }
                    _ => None,
                }),
                does_nothing: Some(|op| matches!(op, Op::SaturationChange(f) if *f == 1.0)),
                ..NodeTraits::new(true, true, GpuOnly, false)
            },
            Op::Transform(_) => NodeTraits {
                effect: PixelPosition,
                swaps_with: &[FrameSelection, PixelColor],
                fuse: Some(|this, up| {
                    let (Op::Transform(c1), Op::Transform(c2)) = (&this.op, &up.op) else {
                        return None;
                    };
                    let (mx, my) = c1.inverse_map(0.0, 0.0);
                    let (sx, sy) = c2.inverse_map(mx, my);
                    return Some(Op::Transform(TransformConfig {
                        trans_x: -sx,
                        trans_y: -sy,
                        rot_x: 0.0,
                        rot_y: 0.0,
                        scale_x: 0.0,
                        scale_y: 0.0,
                        deg_of_rot: c1.deg_of_rot + c2.deg_of_rot,
                        scale_factor: c1.scale_factor * c2.scale_factor,
                    }));
                }),
                ..NodeTraits::new(false, true, GpuOnly, false)
            },
            Op::Crop { .. } => NodeTraits {
                effect: AlphaMask,
                swaps_with: &[FrameSelection, PixelColor],
                // one crop of the overlap
                fuse: Some(|this, up| {
                    let (
                        Op::Crop {
                            lx: lx1,
                            ly: ly1,
                            rx: rx1,
                            ry: ry1,
                        },
                        Op::Crop {
                            lx: lx2,
                            ly: ly2,
                            rx: rx2,
                            ry: ry2,
                        },
                    ) = (&this.op, &up.op)
                    else {
                        return None;
                    };
                    let (lx, ly) = (*lx1.max(lx2), *ly1.max(ly2));
                    let (rx, ry) = (*rx1.min(rx2), *ry1.min(ry2));
                    if lx >= rx || ly >= ry {
                        return None; // empty, which a Crop can't represent
                    }
                    return Some(Op::Crop { lx, ly, rx, ry });
                }),
                ..NodeTraits::new(true, true, GpuOnly, false)
            },
            Op::Trim { .. } => NodeTraits {
                effect: FrameSelection,
                swaps_with: &[PixelColor, PixelPosition, AlphaMask],
                fuse: Some(|this, up| {
                    let (Op::Trim { start: s1, end: e1 }, Op::Trim { start: s2, end: e2 }) =
                        (&this.op, &up.op)
                    else {
                        return None;
                    };
                    // seconds -> frames is floored, which only adds up at a whole-number fps
                    if up.inputs[0].fps().denominator() != 1 {
                        return None;
                    }
                    // the outer trim is relative to where the inner one starts
                    let start = s2 + s1;
                    let end = (s2 + e1).min(*e2);
                    if start >= end {
                        return None; // empty, which a Trim can't represent
                    }
                    return Some(Op::Trim { start, end });
                }),
                ..NodeTraits::new(true, true, Agnostic, true)
            },
            Op::FpsChange(_) => NodeTraits {
                effect: FrameSelection,
                swaps_with: &[PixelColor, PixelPosition, AlphaMask],
                // when the inner rate is a whole multiple of the outer one
                fuse: Some(|this, up| {
                    let (Op::FpsChange(outer), Op::FpsChange(inner)) = (&this.op, &up.op) else {
                        return None;
                    };
                    let num = inner.numerator() as i64 * outer.denominator() as i64;
                    let den = inner.denominator() as i64 * outer.numerator() as i64;
                    if num % den != 0 {
                        return None;
                    }
                    return Some(Op::FpsChange(*outer));
                }),
                ..NodeTraits::new(true, true, Agnostic, true)
            },
            Op::Split { .. } => NodeTraits {
                effect: FrameSelection,
                swaps_with: &[PixelColor, PixelPosition, AlphaMask],
                ..NodeTraits::new(true, true, Agnostic, true)
            },
        };
    }

    /// Builds the nodes that carry out this plan. Every call builds a fresh graph.
    pub fn to_graph(&self, stream: &Arc<CudaStream>, kernels: &Kernels) -> Node {
        let mut inputs: Vec<Node> = self
            .inputs
            .iter()
            .map(|i| i.to_graph(stream, kernels))
            .collect();
        let s = stream.clone();
        let out = self.output_on;
        // most nodes have exactly one input
        let mut input = || inputs.remove(0);
        return match &self.op {
            Op::Load { file, .. } => {
                Node::Load(Load::new(file, kernels.nv12_to_422.clone(), s, out))
            }
            Op::Output { file, config } => {
                let expect_on = self.inputs[0].output_on;
                let settings = EncodeSettings {
                    quality: 19,
                    b_frames: 2,
                };
                let to_nv12 = kernels.to_nv12.clone();
                Node::Output(Output::new(
                    file,
                    input(),
                    *config,
                    settings,
                    to_nv12,
                    s,
                    expect_on,
                ))
            }
            Op::Concat => Node::Concat(Concat::new(inputs, s, out)),
            Op::ColorChange(strength) => Node::ColorChange(ColorChange::new(
                input(),
                *strength,
                kernels.color_change.clone(),
                s,
                out,
            )),
            Op::SaturationChange(factor) => Node::SaturationChange(SaturationChange::new(
                input(),
                *factor,
                kernels.saturation.clone(),
                s,
                out,
            )),
            Op::Blur(sigma) => Node::Blur(Blur::new(input(), *sigma, kernels.blur.clone(), s, out)),
            Op::Transform(config) => Node::Transform(Transform::new(
                input(),
                *config,
                kernels.transform.clone(),
                s,
                out,
            )),
            Op::Crop { lx, ly, rx, ry } => Node::Crop(Crop::new(
                input(),
                *lx,
                *ly,
                *rx,
                *ry,
                kernels.crop.clone(),
                s,
                out,
            )),
            Op::Trim { start, end } => Node::Trim(Trim::new(input(), *start, *end, s, out)),
            Op::Split { at, side } => {
                let (first, second) = Split::new(input(), *at, s, out);
                match side {
                    Side::First => first,
                    Side::Second => second,
                }
            }
            Op::FpsChange(target) => Node::FpsChange(FpsChange::new(input(), *target, s, out)),
            Op::Pancake => {
                let bottom = input();
                let top = input();
                Node::Pancake(Pancake::new(bottom, top, kernels.pancake.clone(), s, out))
            }
            Op::Transition { kind, seconds } => {
                let a = input();
                let b = input();
                Node::Transition(Transition::new(
                    a,
                    b,
                    *kind,
                    *seconds,
                    kernels.transition.clone(),
                    s,
                    out,
                ))
            }
        };
    }

    pub fn fps(&self) -> Rational {
        return match &self.op {
            Op::Load { file, meta } => meta.get_or_init(|| load::probe(file)).0,
            Op::FpsChange(target) => *target,
            _ => {
                let fps = self.inputs.first().expect("node has no inputs").fps();
                for i in &self.inputs {
                    assert_eq!(fps, i.fps(), "inputs must have the same fps");
                }
                fps
            }
        };
    }

    /// Frames this plan will produce, worked out from file durations and fps without decoding.
    pub fn frame_count(&self) -> u64 {
        let input = || self.inputs[0].frame_count();
        let fps = || self.inputs[0].fps();
        return match &self.op {
            Op::Load { file, meta } => meta.get_or_init(|| load::probe(file)).1,
            Op::Concat => self.inputs.iter().map(|i| i.frame_count()).sum(),
            Op::Trim { start, end } => trimmed(input(), fps(), *start, *end),
            Op::Split { at, side } => {
                let at = *at as usize;
                match side {
                    Side::First if at == 0 => 0,
                    // a cut at 0 is handled above, so the trim is never empty
                    Side::First => trimmed(input(), fps(), 0, at.max(1)),
                    Side::Second => trimmed(input(), fps(), at, END_OF_CLIP),
                }
            }
            Op::FpsChange(target) => {
                let src = fps();
                // output frame n exists while input frame floor(n * src / target) does
                let num = input() as u128 * target.numerator() as u128 * src.denominator() as u128;
                let den = target.denominator() as u128 * src.numerator() as u128;
                num.div_ceil(den) as u64
            }
            Op::Pancake => input().max(self.inputs[1].frame_count()),
            Op::Transition { seconds, .. } => {
                let overlap = frames_at(*seconds, self.fps());
                let (a, b) = (input(), self.inputs[1].frame_count());
                a + b - overlap.min(a).min(b)
            }
            _ => input(),
        };
    }

    /// Frames this node does real work on: pancake only composites where both inputs have a
    /// frame, transition only blends the overlap; everything else works on every frame.
    pub fn costed_frames(&self) -> u64 {
        return match &self.op {
            Op::Pancake => self.inputs[0]
                .frame_count()
                .min(self.inputs[1].frame_count()),
            Op::Transition { seconds, .. } => frames_at(*seconds, self.fps()).min(
                self.inputs[0]
                    .frame_count()
                    .min(self.inputs[1].frame_count()),
            ),
            _ => self.frame_count(),
        };
    }

    /// Whether the frames this plan outputs carry an alpha plane.
    pub fn has_alpha(&self) -> bool {
        return match &self.op {
            Op::Crop { .. } | Op::Transform(_) | Op::Pancake | Op::Transition { .. } => true,
            _ => self.inputs.iter().any(|i| i.has_alpha()),
        };
    }

    /// Bytes per pixel of the frames this plan outputs: Y plus 4:2:2 U and V, and alpha if any.
    /// Assumes
    pub fn bytes_per_pixel(&self) -> f32 {
        return if self.has_alpha() { 3.0 } else { 2.0 };
    }

    /// Estimated us this node spends moving frames between CPU and GPU, over the whole clip.
    pub fn transfer_cost(&self, megapixel_count: f32) -> f32 {
        let convert = |p: &Plan, from: Processor, to: Processor| match (from, to) {
            (Processor::Cpu, Processor::Gpu) => {
                megapixel_count * cost_weights::eval("upload", &[p.bytes_per_pixel()])
            }
            (Processor::Gpu, Processor::Cpu) => {
                megapixel_count * cost_weights::eval("download", &[p.bytes_per_pixel()])
            }
            _ => 0.0,
        };
        let frames = self.frame_count() as f32;
        if let Op::Output { .. } = self.op {
            return 0.0; // the output/output_cpu cost keys already include it
        }
        if self.traits().device_preference == DevicePreference::Agnostic {
            // passes frames through, converting each one it hands on
            let converted = match self.op {
                Op::FpsChange(_) => self.inputs[0].frame_count() as f32,
                _ => frames,
            };
            return convert(self, self.inputs[0].output_on, self.output_on) * converted;
        }
        // runs on the GPU: uploads what arrives on the CPU, downloads if handing on to the CPU
        let ups: f32 = self
            .inputs
            .iter()
            .map(|i| convert(i, i.output_on, Processor::Gpu))
            .sum();
        return ups * self.costed_frames() as f32
            + convert(self, Processor::Gpu, self.output_on) * frames;
    }

    /// Name this node's weights are stored under in cost_weights.json.
    pub fn cost_key(&self) -> &'static str {
        let on_gpu = |p: Processor| p == Processor::Gpu;
        return match &self.op {
            Op::Load { .. } if on_gpu(self.output_on) => "load_gpu",
            Op::Load { .. } => "load",
            Op::Output { .. } if on_gpu(self.inputs[0].output_on) => "output",
            Op::Output { .. } => "output_cpu",
            Op::Concat => "concat",
            Op::ColorChange(_) => "color_change",
            Op::Trim { .. } => "trim",
            Op::Transform(_) => "transform",
            Op::Crop { .. } => "crop",
            Op::Pancake => "pancake",
            Op::Blur(_) => "blur",
            Op::SaturationChange(_) => "saturation_change",
            Op::Split { .. } => "split",
            Op::FpsChange(_) => "fps_change",
            Op::Transition { .. } => "transition",
        };
    }

    /// Shape of the cost: kernel_cost = Σ weight_i * feature_i.
    pub fn cost_features(&self) -> Vec<f32> {
        return match &self.op {
            Op::Blur(sigma) => vec![*sigma, 1.0],
            Op::ColorChange(strength) => vec![*strength, 1.0],
            Op::SaturationChange(factor) => vec![1.0, *factor],
            // [1, coverage, coverage * |sin 2θ|, coverage / scale_factor]
            Op::Transform(config) => {
                let cov = config.coverage(1920.0, 1080.0);
                let sin2 = (2.0 * config.deg_of_rot.to_radians()).sin().abs();
                vec![1.0, cov, cov * sin2, cov / config.scale_factor]
            }
            _ => vec![1.0],
        };
    }

    /// Estimated us per frame for frames of `megapixel_count` MP; weights come from `--tune`.
    pub fn cost(&self, megapixel_count: f32) -> f32 {
        return megapixel_count * cost_weights::eval(self.cost_key(), &self.cost_features());
    }

    /// Estimated one-off us for this node (opening files, starting decoders, filling pipelines).
    pub fn fixed_cost(&self) -> f32 {
        return cost_weights::fixed(self.cost_key(), self.cost_features().len());
    }

    /// Estimated us to run this plan and everything upstream of it.
    pub fn total_cost(&self, megapixel_count: f32) -> f32 {
        let own = self.cost(megapixel_count) * self.costed_frames() as f32
            + self.fixed_cost()
            + self.transfer_cost(megapixel_count);
        return own
            + self
                .inputs
                .iter()
                .map(|i| i.total_cost(megapixel_count))
                .sum::<f32>();
    }
}

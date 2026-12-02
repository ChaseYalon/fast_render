use std::sync::{Arc, OnceLock};

use cudarc::driver::CudaStream;
use ffmpeg_next::Rational;

use crate::Kernels;
use crate::cost_weights;
use crate::nodes::{
    Node, Processor,
    blur::Blur,
    buffer::Buffer,
    color_change::ColorChange,
    concat::Concat,
    crop::Crop,
    fps_change::FpsChange,
    load::{self, Load},
    output::Output,
    pancake::Pancake,
    saturation_change::SaturationChange,
    split::{END_OF_CLIP, Side, Split},
    transform::{Transform, TransformConfig},
    transition::{Transition, TransitionKind},
    trim::Trim,
};
use crate::project::ProjectConfig;

/// What a graph will do, without any of the state needed to do it: no decoders, GPU buffers or
/// streams. Inputs are shared `Arc`s, so cloning a plan is cheap and a rewrite only rebuilds the
/// nodes between the root and what it changed. `to_graph` turns a plan into nodes that can run.
#[derive(Clone)]
pub enum Plan {
    Load {
        file: String,
        /// (fps, frame count), read from the file header the first time it's needed
        meta: OnceLock<(Rational, u64)>,
        output_on: Processor,
    },
    Output {
        file: String,
        input: Arc<Plan>,
        config: ProjectConfig,
        expect_on: Processor,
    },
    Concat {
        inputs: Vec<Arc<Plan>>,
        expect_on: Processor,
        output_on: Processor,
    },
    ColorChange {
        input: Arc<Plan>,
        strength: f32,
        expect_on: Processor,
        output_on: Processor,
    },
    Trim {
        input: Arc<Plan>,
        start: usize,
        end: usize,
        expect_on: Processor,
        output_on: Processor,
    },
    Transform {
        input: Arc<Plan>,
        config: TransformConfig,
        expect_on: Processor,
        output_on: Processor,
    },
    Crop {
        input: Arc<Plan>,
        left_x: usize,
        left_y: usize,
        right_x: usize,
        right_y: usize,
        expect_on: Processor,
        output_on: Processor,
    },
    Pancake {
        bottom: Arc<Plan>,
        top: Arc<Plan>,
        expect_bottom_on: Processor,
        expect_top_on: Processor,
        output_on: Processor,
    },
    Blur {
        input: Arc<Plan>,
        sigma: f32,
        expect_on: Processor,
        output_on: Processor,
    },
    SaturationChange {
        input: Arc<Plan>,
        factor: f32,
        expect_on: Processor,
        output_on: Processor,
    },
    /// One half of `SPLIT(input, at)`.
    Split {
        input: Arc<Plan>,
        at: f64,
        side: Side,
        expect_on: Processor,
        output_on: Processor,
    },
    FpsChange {
        input: Arc<Plan>,
        target: Rational,
        expect_on: Processor,
        output_on: Processor,
    },
    Transition {
        a: Arc<Plan>,
        b: Arc<Plan>,
        kind: TransitionKind,
        seconds: usize,
        expect_a_on: Processor,
        expect_b_on: Processor,
        output_on: Processor,
    },
    /// Runs `input` on its own thread, up to `depth` frames ahead of whatever reads it. It
    /// doesn't move frames between devices: it outputs on whatever its input outputs on.
    Buffer { input: Arc<Plan>, depth: usize },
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
    pub fn load(file: &str) -> Plan {
        return Plan::Load {
            file: file.to_string(),
            meta: OnceLock::new(),
            output_on: Processor::Cpu,
        };
    }

    /// The plans this one reads frames from, in input order.
    pub fn inputs(&self) -> Vec<&Arc<Plan>> {
        return match self {
            Plan::Load { .. } => vec![],
            Plan::Concat { inputs, .. } => inputs.iter().collect(),
            Plan::Pancake { bottom, top, .. } => vec![bottom, top],
            Plan::Transition { a, b, .. } => vec![a, b],
            Plan::Output { input, .. }
            | Plan::ColorChange { input, .. }
            | Plan::Trim { input, .. }
            | Plan::Transform { input, .. }
            | Plan::Crop { input, .. }
            | Plan::Blur { input, .. }
            | Plan::SaturationChange { input, .. }
            | Plan::Split { input, .. }
            | Plan::FpsChange { input, .. }
            | Plan::Buffer { input, .. } => vec![input],
        };
    }

    /// This plan with its inputs swapped for `new`, in the order `inputs` gives them.
    pub fn with_inputs(&self, new: Vec<Arc<Plan>>) -> Plan {
        assert_eq!(new.len(), self.inputs().len(), "wrong number of inputs");
        let mut new = new.into_iter();
        let mut next = || new.next().unwrap();
        let mut plan = self.clone();
        match &mut plan {
            Plan::Load { .. } => {}
            Plan::Concat { inputs, .. } => inputs.iter_mut().for_each(|i| *i = next()),
            Plan::Pancake { bottom, top, .. } => {
                *bottom = next();
                *top = next();
            }
            Plan::Transition { a, b, .. } => {
                *a = next();
                *b = next();
            }
            Plan::Output { input, .. }
            | Plan::ColorChange { input, .. }
            | Plan::Trim { input, .. }
            | Plan::Transform { input, .. }
            | Plan::Crop { input, .. }
            | Plan::Blur { input, .. }
            | Plan::SaturationChange { input, .. }
            | Plan::Split { input, .. }
            | Plan::FpsChange { input, .. }
            | Plan::Buffer { input, .. } => *input = next(),
        }
        return plan;
    }

    pub fn with_output_on(&self, d: Processor) -> Plan {
        let mut plan = self.clone();
        match &mut plan {
            Plan::Output { .. } => panic!("output writes to disk, it has no output device"),
            // a buffer outputs wherever its input does
            Plan::Buffer { input, .. } => *input = Arc::new(input.with_output_on(d)),
            Plan::Load { output_on, .. }
            | Plan::Concat { output_on, .. }
            | Plan::ColorChange { output_on, .. }
            | Plan::Trim { output_on, .. }
            | Plan::Transform { output_on, .. }
            | Plan::Crop { output_on, .. }
            | Plan::Pancake { output_on, .. }
            | Plan::Blur { output_on, .. }
            | Plan::SaturationChange { output_on, .. }
            | Plan::Split { output_on, .. }
            | Plan::FpsChange { output_on, .. }
            | Plan::Transition { output_on, .. } => *output_on = d,
        }
        return plan;
    }

    /// Same order as `inputs`/`expects`.
    pub fn with_expects(&self, new: Vec<Processor>) -> Plan {
        assert_eq!(new.len(), self.inputs().len(), "wrong number of devices");
        let mut new = new.into_iter();
        let mut next = || new.next().unwrap();
        let mut plan = self.clone();
        match &mut plan {
            Plan::Load { .. } => {}
            // it expects its input on whatever the input outputs on; there's nothing to set
            Plan::Buffer { .. } => {}
            Plan::Concat { expect_on, .. } => *expect_on = next(),
            Plan::Pancake {
                expect_bottom_on,
                expect_top_on,
                ..
            } => {
                *expect_bottom_on = next();
                *expect_top_on = next();
            }
            Plan::Transition {
                expect_a_on,
                expect_b_on,
                ..
            } => {
                *expect_a_on = next();
                *expect_b_on = next();
            }
            Plan::Output { expect_on, .. }
            | Plan::ColorChange { expect_on, .. }
            | Plan::Trim { expect_on, .. }
            | Plan::Transform { expect_on, .. }
            | Plan::Crop { expect_on, .. }
            | Plan::Blur { expect_on, .. }
            | Plan::SaturationChange { expect_on, .. }
            | Plan::Split { expect_on, .. }
            | Plan::FpsChange { expect_on, .. } => *expect_on = next(),
        }
        return plan;
    }

    pub fn output_on(&self) -> Processor {
        return match self {
            Plan::Output { .. } => panic!("output writes to disk, it has no output device"),
            Plan::Buffer { input, .. } => input.output_on(),
            Plan::Load { output_on, .. }
            | Plan::Concat { output_on, .. }
            | Plan::ColorChange { output_on, .. }
            | Plan::Trim { output_on, .. }
            | Plan::Transform { output_on, .. }
            | Plan::Crop { output_on, .. }
            | Plan::Pancake { output_on, .. }
            | Plan::Blur { output_on, .. }
            | Plan::SaturationChange { output_on, .. }
            | Plan::Split { output_on, .. }
            | Plan::FpsChange { output_on, .. }
            | Plan::Transition { output_on, .. } => *output_on,
        };
    }

    /// The device this plan expects each input on, in the order `inputs` gives them.
    pub fn expects(&self) -> Vec<Processor> {
        return match self {
            Plan::Load { .. } => vec![],
            Plan::Buffer { input, .. } => vec![input.output_on()],
            Plan::Concat {
                inputs, expect_on, ..
            } => vec![*expect_on; inputs.len()],
            Plan::Pancake {
                expect_bottom_on,
                expect_top_on,
                ..
            } => {
                vec![*expect_bottom_on, *expect_top_on]
            }
            Plan::Transition {
                expect_a_on,
                expect_b_on,
                ..
            } => vec![*expect_a_on, *expect_b_on],
            Plan::Output { expect_on, .. }
            | Plan::ColorChange { expect_on, .. }
            | Plan::Trim { expect_on, .. }
            | Plan::Transform { expect_on, .. }
            | Plan::Crop { expect_on, .. }
            | Plan::Blur { expect_on, .. }
            | Plan::SaturationChange { expect_on, .. }
            | Plan::Split { expect_on, .. }
            | Plan::FpsChange { expect_on, .. } => vec![*expect_on],
        };
    }

    /// Builds the nodes that carry out this plan. Every call builds a fresh graph.
    pub fn to_graph(&self, stream: &Arc<CudaStream>, kernels: &Kernels) -> Node {
        for (input, expect) in self.inputs().into_iter().zip(self.expects()) {
            assert_eq!(
                input.output_on(),
                expect,
                "{} expects its input on {expect:?} but {} outputs on {:?}",
                self.cost_key(),
                input.cost_key(),
                input.output_on()
            );
        }
        let graph = |p: &Arc<Plan>| p.to_graph(stream, kernels);
        return match self {
            Plan::Load {
                file, output_on, ..
            } => Node::Load(Load::new(
                file,
                kernels.nv12_to_422.clone(),
                stream.clone(),
                *output_on,
            )),
            Plan::Output {
                file,
                input,
                config,
                expect_on,
            } => Node::Output(Output::new(
                file,
                graph(input),
                *config,
                kernels.to_nv12.clone(),
                stream.clone(),
                *expect_on,
            )),
            Plan::Concat {
                inputs, output_on, ..
            } => Node::Concat(Concat::new(
                inputs.iter().map(graph).collect(),
                stream.clone(),
                *output_on,
            )),
            Plan::ColorChange {
                input,
                strength,
                output_on,
                ..
            } => Node::ColorChange(ColorChange::new(
                graph(input),
                *strength,
                kernels.color_change.clone(),
                stream.clone(),
                *output_on,
            )),
            Plan::Trim {
                input,
                start,
                end,
                output_on,
                ..
            } => Node::Trim(Trim::new(
                graph(input),
                *start,
                *end,
                stream.clone(),
                *output_on,
            )),
            Plan::Transform {
                input,
                config,
                output_on,
                ..
            } => Node::Transform(Transform::new(
                graph(input),
                *config,
                kernels.transform.clone(),
                stream.clone(),
                *output_on,
            )),
            Plan::Crop {
                input,
                left_x,
                left_y,
                right_x,
                right_y,
                output_on,
                ..
            } => Node::Crop(Crop::new(
                graph(input),
                *left_x,
                *left_y,
                *right_x,
                *right_y,
                kernels.crop.clone(),
                stream.clone(),
                *output_on,
            )),
            Plan::Pancake {
                bottom,
                top,
                output_on,
                ..
            } => Node::Pancake(Pancake::new(
                graph(bottom),
                graph(top),
                kernels.pancake.clone(),
                stream.clone(),
                *output_on,
            )),
            Plan::Blur {
                input,
                sigma,
                output_on,
                ..
            } => Node::Blur(Blur::new(
                graph(input),
                *sigma,
                kernels.blur.clone(),
                stream.clone(),
                *output_on,
            )),
            Plan::SaturationChange {
                input,
                factor,
                output_on,
                ..
            } => Node::SaturationChange(SaturationChange::new(
                graph(input),
                *factor,
                kernels.saturation.clone(),
                stream.clone(),
                *output_on,
            )),
            Plan::Split {
                input,
                at,
                side,
                output_on,
                ..
            } => {
                let (first, second) = Split::new(graph(input), *at, stream.clone(), *output_on);
                match side {
                    Side::First => first,
                    Side::Second => second,
                }
            }
            Plan::FpsChange {
                input,
                target,
                output_on,
                ..
            } => Node::FpsChange(FpsChange::new(
                graph(input),
                *target,
                stream.clone(),
                *output_on,
            )),
            Plan::Transition {
                a,
                b,
                kind,
                seconds,
                output_on,
                ..
            } => Node::Transition(Transition::new(
                graph(a),
                graph(b),
                *kind,
                *seconds,
                kernels.transition.clone(),
                stream.clone(),
                *output_on,
            )),
            Plan::Buffer { input, depth } => {
                // the worker builds its own copy of the input, on its own stream, so its GPU
                // work isn't queued behind (or in front of) the reader's
                let ctx = stream.context().clone();
                let (input, kernels) = (input.clone(), kernels.clone());
                let build: crate::nodes::buffer::Build = Arc::new(move || {
                    ctx.bind_to_thread().unwrap();
                    input.to_graph(&ctx.new_stream().unwrap(), &kernels)
                });
                Node::Buffer(Buffer::new(build, *depth, self.fps(), self.frame_count()))
            }
        };
    }

    pub fn fps(&self) -> Rational {
        return match self {
            Plan::Load { file, meta, .. } => meta.get_or_init(|| load::probe(file)).0,
            Plan::FpsChange { target, .. } => *target,
            Plan::Concat { inputs, .. } => {
                let first = inputs.first().expect("concat has no inputs").fps();
                for i in inputs {
                    assert_eq!(first, i.fps(), "concat inputs must have the same fps");
                }
                first
            }
            Plan::Pancake {
                bottom: a, top: b, ..
            }
            | Plan::Transition { a, b, .. } => {
                let fps = a.fps();
                assert_eq!(fps, b.fps(), "inputs must have the same fps");
                fps
            }
            _ => self.inputs()[0].fps(),
        };
    }

    /// Frames this plan will produce, worked out from file durations and fps without decoding.
    pub fn frame_count(&self) -> u64 {
        return match self {
            Plan::Load { file, meta, .. } => meta.get_or_init(|| load::probe(file)).1,
            Plan::Concat { inputs, .. } => inputs.iter().map(|i| i.frame_count()).sum(),
            Plan::Trim {
                input, start, end, ..
            } => trimmed(input.frame_count(), input.fps(), *start, *end),
            Plan::Split {
                input, at, side, ..
            } => {
                let at = *at as usize;
                match side {
                    Side::First if at == 0 => 0,
                    // a cut at 0 is handled above, so the trim is never empty
                    Side::First => trimmed(input.frame_count(), input.fps(), 0, at.max(1)),
                    Side::Second => trimmed(input.frame_count(), input.fps(), at, END_OF_CLIP),
                }
            }
            Plan::FpsChange { input, target, .. } => {
                let src = input.fps();
                // output frame n exists while input frame floor(n * src / target) does
                let num = input.frame_count() as u128
                    * target.numerator() as u128
                    * src.denominator() as u128;
                let den = target.denominator() as u128 * src.numerator() as u128;
                num.div_ceil(den) as u64
            }
            Plan::Pancake { bottom, top, .. } => bottom.frame_count().max(top.frame_count()),
            Plan::Transition { a, b, seconds, .. } => {
                let overlap = frames_at(*seconds, self.fps());
                let (a, b) = (a.frame_count(), b.frame_count());
                a + b - overlap.min(a).min(b)
            }
            _ => self.inputs()[0].frame_count(),
        };
    }

    /// Frames this node does real work on: pancake only composites where both inputs have a
    /// frame, transition only blends the overlap; everything else works on every frame.
    pub fn costed_frames(&self) -> u64 {
        return match self {
            Plan::Pancake { bottom, top, .. } => bottom.frame_count().min(top.frame_count()),
            Plan::Transition { a, b, seconds, .. } => frames_at(*seconds, self.fps())
                .min(a.frame_count())
                .min(b.frame_count()),
            _ => self.frame_count(),
        };
    }

    /// Whether the frames this plan outputs carry an alpha plane.
    pub fn has_alpha(&self) -> bool {
        return match self {
            Plan::Load { .. } => false,
            Plan::Crop { .. }
            | Plan::Transform { .. }
            | Plan::Pancake { .. }
            | Plan::Transition { .. } => true,
            _ => self.inputs().iter().any(|i| i.has_alpha()),
        };
    }

    /// Bytes per pixel of the frames this plan outputs: Y plus 4:2:2 U and V, and alpha if any.
    pub fn bytes_per_pixel(&self) -> f32 {
        return if self.has_alpha() { 3.0 } else { 2.0 };
    }

    /// Estimated us this node spends moving frames between CPU and GPU, over the whole clip.
    pub fn transfer_cost(&self, megapixel_count: f32) -> f32 {
        let up = |p: &Plan| megapixel_count * cost_weights::eval("upload", &[p.bytes_per_pixel()]);
        let down =
            |p: &Plan| megapixel_count * cost_weights::eval("download", &[p.bytes_per_pixel()]);
        let frames = self.frame_count() as f32;
        let convert = |p: &Plan, from: Processor, to: Processor| match (from, to) {
            (Processor::Cpu, Processor::Gpu) => up(p),
            (Processor::Gpu, Processor::Cpu) => down(p),
            _ => 0.0,
        };
        return match self {
            Plan::Load { output_on, .. } => convert(self, Processor::Gpu, *output_on) * frames,
            Plan::Output { .. } | Plan::Buffer { .. } => 0.0,
            Plan::Trim {
                expect_on,
                output_on,
                ..
            }
            | Plan::Split {
                expect_on,
                output_on,
                ..
            }
            | Plan::Concat {
                expect_on,
                output_on,
                ..
            } => convert(self, *expect_on, *output_on) * frames,
            Plan::FpsChange {
                input,
                expect_on,
                output_on,
                ..
            } => convert(self, *expect_on, *output_on) * input.frame_count() as f32,
            _ => {
                let ups: f32 = self
                    .inputs()
                    .iter()
                    .zip(self.expects())
                    .map(|(i, d)| convert(i, d, Processor::Gpu))
                    .sum();
                ups * self.costed_frames() as f32
                    + convert(self, Processor::Gpu, self.output_on()) * frames
            }
        };
    }

    /// Name this node's weights are stored under in cost_weights.json.
    pub fn cost_key(&self) -> &'static str {
        return match self {
            Plan::Load {
                output_on: Processor::Cpu,
                ..
            } => "load",
            Plan::Load {
                output_on: Processor::Gpu,
                ..
            } => "load_gpu",
            Plan::Output {
                expect_on: Processor::Gpu,
                ..
            } => "output",
            Plan::Output {
                expect_on: Processor::Cpu,
                ..
            } => "output_cpu",
            Plan::Concat { .. } => "concat",
            Plan::ColorChange { .. } => "color_change",
            Plan::Trim { .. } => "trim",
            Plan::Transform { .. } => "transform",
            Plan::Crop { .. } => "crop",
            Plan::Pancake { .. } => "pancake",
            Plan::Blur { .. } => "blur",
            Plan::SaturationChange { .. } => "saturation_change",
            Plan::Split { .. } => "split",
            Plan::FpsChange { .. } => "fps_change",
            Plan::Transition { .. } => "transition",
            Plan::Buffer { .. } => "buffer",
        };
    }

    /// Shape of the cost: kernel_cost = Σ weight_i * feature_i.
    pub fn cost_features(&self) -> Vec<f32> {
        return match self {
            Plan::Blur { sigma, .. } => vec![*sigma, 1.0],
            Plan::ColorChange { strength, .. } => vec![*strength, 1.0],
            Plan::SaturationChange { factor, .. } => vec![1.0, *factor],
            // [1, coverage, coverage * |sin 2θ|, coverage / scale_factor]
            Plan::Transform { config, .. } => {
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
                .inputs()
                .iter()
                .map(|i| i.total_cost(megapixel_count))
                .sum::<f32>();
    }
}

use std::sync::{Arc, OnceLock};

use cudarc::driver::CudaContext;
use ffmpeg_next::Rational;

use crate::Kernels;
use crate::cost_weights;
use crate::nodes::{
    Node,
    blur::Blur,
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
    },
    Output {
        file: String,
        input: Arc<Plan>,
        config: ProjectConfig,
    },
    Concat {
        inputs: Vec<Arc<Plan>>,
    },
    ColorChange {
        input: Arc<Plan>,
        strength: f32,
    },
    Trim {
        input: Arc<Plan>,
        start: usize,
        end: usize,
    },
    Transform {
        input: Arc<Plan>,
        config: TransformConfig,
    },
    Crop {
        input: Arc<Plan>,
        left_x: usize,
        left_y: usize,
        right_x: usize,
        right_y: usize,
    },
    Pancake {
        bottom: Arc<Plan>,
        top: Arc<Plan>,
    },
    Blur {
        input: Arc<Plan>,
        sigma: f32,
    },
    SaturationChange {
        input: Arc<Plan>,
        factor: f32,
    },
    /// One half of `SPLIT(input, at)`.
    Split {
        input: Arc<Plan>,
        at: f64,
        side: Side,
    },
    FpsChange {
        input: Arc<Plan>,
        target: Rational,
    },
    Transition {
        a: Arc<Plan>,
        b: Arc<Plan>,
        kind: TransitionKind,
        seconds: usize,
    },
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
        };
    }

    /// The plans this one reads frames from, in input order.
    pub fn inputs(&self) -> Vec<&Arc<Plan>> {
        return match self {
            Plan::Load { .. } => vec![],
            Plan::Concat { inputs } => inputs.iter().collect(),
            Plan::Pancake { bottom, top } => vec![bottom, top],
            Plan::Transition { a, b, .. } => vec![a, b],
            Plan::Output { input, .. }
            | Plan::ColorChange { input, .. }
            | Plan::Trim { input, .. }
            | Plan::Transform { input, .. }
            | Plan::Crop { input, .. }
            | Plan::Blur { input, .. }
            | Plan::SaturationChange { input, .. }
            | Plan::Split { input, .. }
            | Plan::FpsChange { input, .. } => vec![input],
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
            Plan::Concat { inputs } => inputs.iter_mut().for_each(|i| *i = next()),
            Plan::Pancake { bottom, top } => {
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
            | Plan::FpsChange { input, .. } => *input = next(),
        }
        return plan;
    }

    /// Builds the nodes that carry out this plan. Every call builds a fresh graph.
    pub fn to_graph(&self, ctx: &Arc<CudaContext>, kernels: &Kernels) -> Node {
        let graph = |p: &Arc<Plan>| p.to_graph(ctx, kernels);
        let stream = || ctx.new_stream().unwrap();
        return match self {
            Plan::Load { file, .. } => {
                Node::Load(Load::new(file, kernels.nv12_to_422.clone(), stream()))
            }
            Plan::Output {
                file,
                input,
                config,
            } => Node::Output(Output::new(
                file,
                graph(input),
                *config,
                kernels.to_nv12.clone(),
                stream(),
            )),
            Plan::Concat { inputs } => {
                Node::Concat(Concat::new(inputs.iter().map(graph).collect()))
            }
            Plan::ColorChange { input, strength } => Node::ColorChange(ColorChange::new(
                graph(input),
                *strength,
                kernels.color_change.clone(),
                stream(),
            )),
            Plan::Trim { input, start, end } => Node::Trim(Trim::new(graph(input), *start, *end)),
            Plan::Transform { input, config } => Node::Transform(Transform::new(
                graph(input),
                *config,
                kernels.transform.clone(),
                stream(),
            )),
            Plan::Crop {
                input,
                left_x,
                left_y,
                right_x,
                right_y,
            } => Node::Crop(Crop::new(
                graph(input),
                *left_x,
                *left_y,
                *right_x,
                *right_y,
                kernels.crop.clone(),
                stream(),
            )),
            Plan::Pancake { bottom, top } => Node::Pancake(Pancake::new(
                graph(bottom),
                graph(top),
                kernels.pancake.clone(),
                stream(),
            )),
            Plan::Blur { input, sigma } => Node::Blur(Blur::new(
                graph(input),
                *sigma,
                kernels.blur.clone(),
                stream(),
            )),
            Plan::SaturationChange { input, factor } => Node::SaturationChange(
                SaturationChange::new(graph(input), *factor, kernels.saturation.clone(), stream()),
            ),
            Plan::Split { input, at, side } => {
                let (first, second) = Split::new(graph(input), *at);
                match side {
                    Side::First => first,
                    Side::Second => second,
                }
            }
            Plan::FpsChange { input, target } => {
                Node::FpsChange(FpsChange::new(graph(input), *target))
            }
            Plan::Transition {
                a,
                b,
                kind,
                seconds,
            } => Node::Transition(Transition::new(
                graph(a),
                graph(b),
                *kind,
                *seconds,
                kernels.transition.clone(),
                stream(),
            )),
        };
    }

    pub fn fps(&self) -> Rational {
        return match self {
            Plan::Load { file, meta } => meta.get_or_init(|| load::probe(file)).0,
            Plan::FpsChange { target, .. } => *target,
            Plan::Concat { inputs } => {
                let first = inputs.first().expect("concat has no inputs").fps();
                for i in inputs {
                    assert_eq!(first, i.fps(), "concat inputs must have the same fps");
                }
                first
            }
            Plan::Pancake { bottom: a, top: b } | Plan::Transition { a, b, .. } => {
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
            Plan::Load { file, meta } => meta.get_or_init(|| load::probe(file)).1,
            Plan::Concat { inputs } => inputs.iter().map(|i| i.frame_count()).sum(),
            Plan::Trim { input, start, end } => {
                trimmed(input.frame_count(), input.fps(), *start, *end)
            }
            Plan::Split { input, at, side } => {
                let at = *at as usize;
                match side {
                    Side::First if at == 0 => 0,
                    // a cut at 0 is handled above, so the trim is never empty
                    Side::First => trimmed(input.frame_count(), input.fps(), 0, at.max(1)),
                    Side::Second => trimmed(input.frame_count(), input.fps(), at, END_OF_CLIP),
                }
            }
            Plan::FpsChange { input, target } => {
                let src = input.fps();
                // output frame n exists while input frame floor(n * src / target) does
                let num = input.frame_count() as u128
                    * target.numerator() as u128
                    * src.denominator() as u128;
                let den = target.denominator() as u128 * src.numerator() as u128;
                num.div_ceil(den) as u64
            }
            Plan::Pancake { bottom, top } => bottom.frame_count().max(top.frame_count()),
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
            Plan::Pancake { bottom, top } => bottom.frame_count().min(top.frame_count()),
            Plan::Transition { a, b, seconds, .. } => frames_at(*seconds, self.fps())
                .min(a.frame_count())
                .min(b.frame_count()),
            _ => self.frame_count(),
        };
    }

    /// Name this node's weights are stored under in cost_weights.json.
    pub fn cost_key(&self) -> &'static str {
        return match self {
            Plan::Load { .. } => "load",
            Plan::Output { .. } => "output",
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
        let own = self.cost(megapixel_count) * self.costed_frames() as f32 + self.fixed_cost();
        return own
            + self
                .inputs()
                .iter()
                .map(|i| i.total_cost(megapixel_count))
                .sum::<f32>();
    }
}

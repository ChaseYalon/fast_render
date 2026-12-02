use std::sync::Arc;
use std::time::{Duration, Instant};

use cudarc::driver::CudaContext;

use crate::Kernels;
use crate::nodes::transform::TransformConfig;
use crate::nodes::{Node, Processor};
use crate::plan::Plan;

pub struct Rule {
    name: String,
    /// Returns None if the rule doesn't apply at this node. Otherwise returns the whole new
    /// section to plug in where it was: the replacement node and everything upstream of it.
    apply: fn(&Plan) -> Option<Arc<Plan>>,
}
impl Rule {
    /// budget is in microseconds. Returns the rewritten plan (the input is left untouched)
    /// and the number of times the optimization was applied.
    pub fn execute(&self, plan: &Arc<Plan>, budget: u64) -> (Arc<Plan>, u64) {
        let deadline = Instant::now() + Duration::from_micros(budget);
        let mut optimization_count = 0;
        let out = self.walk(plan, deadline, &mut optimization_count);
        return (out, optimization_count);
    }

    fn walk(&self, plan: &Arc<Plan>, deadline: Instant, count: &mut u64) -> Arc<Plan> {
        if Instant::now() >= deadline {
            return plan.clone();
        }
        let plan = match (self.apply)(plan) {
            Some(new) => {
                *count += 1;
                new
            }
            None => plan.clone(),
        };
        // the rewritten node itself isn't matched again, only what's upstream of it
        let old = plan.inputs();
        let new: Vec<Arc<Plan>> = old.iter().map(|i| self.walk(i, deadline, count)).collect();
        if new.iter().zip(&old).all(|(n, o)| Arc::ptr_eq(n, o)) {
            return plan.clone(); // nothing upstream changed, keep sharing it
        }
        return Arc::new(plan.with_inputs(new));
    }
}
/// Frames a buffer after a Load decodes ahead of what reads it.
const LOAD_BUFFER_DEPTH: usize = 3;
/// Frames a buffer before the Output renders ahead of the encoder.
const OUTPUT_BUFFER_DEPTH: usize = 3;

pub struct Optimizer {
    rules: Vec<Rule>,
    /// Put a Buffer after every Load and before the Output (`--no-buffer` turns it off).
    pub buffer: bool,
}
impl Optimizer {
    pub fn new() -> Optimizer {
        // TRIM(X(input)) -> X(TRIM(input)) for per-frame X, so X only runs on frames that are kept
        let push_trim_earlier = Rule {
            name: "Push Trim Earlier".to_string(),
            apply: |plan| {
                let Plan::Trim {
                    input: x,
                    start,
                    end,
                    ..
                } = plan
                else {
                    return None;
                };
                if !matches!(
                    **x,
                    Plan::ColorChange { .. }
                        | Plan::Transform { .. }
                        | Plan::Crop { .. }
                        | Plan::Blur { .. }
                        | Plan::SaturationChange { .. }
                ) {
                    return None;
                }
                let trim = Arc::new(Plan::Trim {
                    input: x.inputs()[0].clone(),
                    start: *start,
                    end: *end,
                    expect_on: x.expects()[0],
                    output_on: x.expects()[0],
                });
                return Some(Arc::new(x.with_inputs(vec![trim])));
            },
        };
        let condense_adjacent_transforms = Rule {
            name: "Condense Adjacent Transforms".to_string(),
            apply: |plan| {
                // plan is the downstream transform; walk upstream looking for another one
                let Plan::Transform { config: c1, .. } = plan else {
                    return None;
                };
                let mut next = plan.inputs()[0].clone();
                let mut skipped: Vec<Arc<Plan>> = vec![]; // nodes between the two, top first
                loop {
                    match &*next {
                        Plan::Transform {
                            input: base,
                            config: c2,
                            ..
                        } => {
                            let (mx, my) = c1.inverse_map(0.0, 0.0);
                            let (sx, sy) = c2.inverse_map(mx, my);
                            let new_config = TransformConfig {
                                trans_x: -sx,
                                trans_y: -sy,
                                rot_x: 0.0,
                                rot_y: 0.0,
                                scale_x: 0.0,
                                scale_y: 0.0,
                                deg_of_rot: c1.deg_of_rot + c2.deg_of_rot,
                                scale_factor: c1.scale_factor * c2.scale_factor,
                            };
                            // drop the upstream transform: re-stack the skipped nodes on its input
                            let mut input = base.clone();
                            for node in skipped.iter().rev() {
                                input = Arc::new(node.with_inputs(vec![input]));
                            }
                            return Some(Arc::new(Plan::Transform {
                                expect_on: input.output_on(),
                                output_on: plan.output_on(),
                                input,
                                config: new_config,
                            }));
                        }
                        // safe to skip: frame-level only, or leaves the transform's
                        // transparent-black fill (Y=16, UV=128) unchanged
                        Plan::Trim { .. }
                        | Plan::Split { .. }
                        | Plan::FpsChange { .. }
                        | Plan::SaturationChange { .. } => {}
                        // brightening (> 0.5) turns the Y=16 fill grey
                        Plan::ColorChange { strength, .. } if *strength <= 0.5 => {}
                        _ => return None,
                    }
                    // every skippable node has exactly one input
                    let upstream = next.inputs()[0].clone();
                    skipped.push(next);
                    next = upstream;
                }
            },
        };
        let condense_adjacent_sat_changes = Rule {
            name: "Condense Adjacent Saturation Changes".to_string(),
            apply: |plan| {
                // plan is the downstream saturation change; walk upstream looking for another one
                let Plan::SaturationChange { factor: f1, .. } = plan else {
                    return None;
                };
                let mut next = plan.inputs()[0].clone();
                let mut skipped: Vec<Arc<Plan>> = vec![]; // nodes between the two, top first
                loop {
                    match &*next {
                        // c -> 128 + (c - 128) * f, so two of them multiply. Only exact when the
                        // upstream one can't clamp (f2 <= 1): one merged pass never clamps in between.
                        Plan::SaturationChange {
                            input: base,
                            factor: f2,
                            ..
                        } if *f2 <= 1.0 => {
                            let new_factor = f1 * f2;
                            let mut input = base.clone();
                            for node in skipped.iter().rev() {
                                input = Arc::new(node.with_inputs(vec![input]));
                            }
                            if new_factor == 1.0 {
                                return Some(input); // they cancel out
                            }
                            return Some(Arc::new(Plan::SaturationChange {
                                expect_on: input.output_on(),
                                output_on: plan.output_on(),
                                input,
                                factor: new_factor,
                            }));
                        }
                        Plan::Trim { .. }
                        | Plan::Split { .. }
                        | Plan::FpsChange { .. }
                        | Plan::Transform { .. }
                        | Plan::ColorChange { .. } => {}
                        _ => return None,
                    }
                    // every skippable node has exactly one input
                    let upstream = next.inputs()[0].clone();
                    skipped.push(next);
                    next = upstream;
                }
            },
        };
        let condense_adjacent_color_changes = Rule {
            name: "Condense Adjacent Color Changes".to_string(),
            apply: |plan| {
                // plan is the downstream color change; walk upstream looking for another one
                let Plan::ColorChange { strength: a1, .. } = plan else {
                    return None;
                };
                let mut next = plan.inputs()[0].clone();
                let mut skipped: Vec<Arc<Plan>> = vec![]; // nodes between the two, top first
                loop {
                    match &*next {
                        Plan::ColorChange {
                            input: base,
                            strength: a2,
                            ..
                        } => {
                            let new_strength = if *a1 <= 0.5 && *a2 <= 0.5 {
                                2.0 * a1 * a2
                            } else if *a1 >= 0.5 && *a2 >= 0.5 {
                                let k = 1.0 - (1.0 - (2.0 * a1 - 1.0)) * (1.0 - (2.0 * a2 - 1.0));
                                0.5 + k / 2.0
                            } else {
                                return None;
                            };
                            let mut input = base.clone();
                            for node in skipped.iter().rev() {
                                input = Arc::new(node.with_inputs(vec![input]));
                            }
                            if new_strength == 0.5 {
                                return Some(input); // no-op
                            }
                            return Some(Arc::new(Plan::ColorChange {
                                expect_on: input.output_on(),
                                output_on: plan.output_on(),
                                input,
                                strength: new_strength,
                            }));
                        }
                        Plan::Trim { .. } | Plan::Split { .. } | Plan::FpsChange { .. } => {}
                        Plan::SaturationChange { factor, .. } if *factor <= 1.0 => {}
                        Plan::Transform { .. } if *a1 <= 0.5 => {}
                        _ => return None,
                    }
                    let upstream = next.inputs()[0].clone();
                    skipped.push(next);
                    next = upstream;
                }
            },
        };
        let condense_adjacent_trims = Rule {
            name: "Condense Adjacent Trims".to_string(),
            apply: |plan| {
                let Plan::Trim {
                    input,
                    start: s1,
                    end: e1,
                    ..
                } = plan
                else {
                    return None;
                };
                let Plan::Trim {
                    input: base,
                    start: s2,
                    end: e2,
                    ..
                } = &**input
                else {
                    return None;
                };
                // seconds -> frames is floored, which only adds up exactly at a whole-number fps
                if base.fps().denominator() != 1 {
                    return None;
                }
                // the outer trim is relative to where the inner one starts
                let start = s2 + s1;
                let end = (s2 + e1).min(*e2);
                if start >= end {
                    return None; // empty, which a Trim can't represent
                }
                return Some(Arc::new(Plan::Trim {
                    input: base.clone(),
                    start,
                    end,
                    expect_on: input.expects()[0],
                    output_on: plan.output_on(),
                }));
            },
        };
        let condense_adjacent_fps_changes = Rule {
            name: "Condense Adjacent Fps Changes".to_string(),
            apply: |plan| {
                let Plan::FpsChange {
                    input,
                    target: outer,
                    ..
                } = plan
                else {
                    return None;
                };
                let Plan::FpsChange {
                    input: base,
                    target: inner,
                    ..
                } = &**input
                else {
                    return None;
                };
                let num = inner.numerator() as i64 * outer.denominator() as i64;
                let den = inner.denominator() as i64 * outer.numerator() as i64;
                if num % den != 0 {
                    return None;
                }
                return Some(Arc::new(Plan::FpsChange {
                    input: base.clone(),
                    target: *outer,
                    expect_on: input.expects()[0],
                    output_on: plan.output_on(),
                }));
            },
        };
        let condense_adjacent_crops = Rule {
            name: "Condense Adjacent Crops".to_string(),
            apply: |plan| {
                let Plan::Crop {
                    left_x: lx1,
                    left_y: ly1,
                    right_x: rx1,
                    right_y: ry1,
                    ..
                } = plan
                else {
                    return None;
                };
                let mut next = plan.inputs()[0].clone();
                let mut skipped: Vec<Arc<Plan>> = vec![]; // nodes between the two, top first
                loop {
                    match &*next {
                        Plan::Crop {
                            input: base,
                            left_x: lx2,
                            left_y: ly2,
                            right_x: rx2,
                            right_y: ry2,
                            ..
                        } => {
                            let (left_x, left_y) = (*lx1.max(lx2), *ly1.max(ly2));
                            let (right_x, right_y) = (*rx1.min(rx2), *ry1.min(ry2));
                            if left_x >= right_x || left_y >= right_y {
                                return None; // empty, which a Crop can't represent
                            }
                            let mut input = base.clone();
                            for node in skipped.iter().rev() {
                                input = Arc::new(node.with_inputs(vec![input]));
                            }
                            return Some(Arc::new(Plan::Crop {
                                expect_on: input.output_on(),
                                output_on: plan.output_on(),
                                input,
                                left_x,
                                left_y,
                                right_x,
                                right_y,
                            }));
                        }
                        Plan::Trim { .. }
                        | Plan::Split { .. }
                        | Plan::FpsChange { .. }
                        | Plan::ColorChange { .. }
                        | Plan::SaturationChange { .. } => {}
                        _ => return None,
                    }
                    let upstream = next.inputs()[0].clone();
                    skipped.push(next);
                    next = upstream;
                }
            },
        };
        return Optimizer {
            rules: vec![
                push_trim_earlier,
                condense_adjacent_transforms,
                condense_adjacent_sat_changes,
                condense_adjacent_color_changes,
                condense_adjacent_trims,
                condense_adjacent_fps_changes,
                condense_adjacent_crops,
            ],
            buffer: true,
        };
    }

    pub fn run(&mut self, base_plan: Arc<Plan>, ctx: &Arc<CudaContext>, kernels: Kernels) -> Node {
        let temp_megapixels = 1080.0f32 * 1920.0 / 1e6;
        let mut plan = base_plan;
        let mut i = 0;
        //first pass, identity + location optimizations
        loop {
            println!("[LOG] Optimization loop {i}");
            let mut changed = false;
            for rule in &self.rules {
                let (new_plan, optimizations) = rule.execute(&plan, (0.5 * 1e6) as u64);
                let old_time = plan.total_cost(temp_megapixels);
                let new_time = new_plan.total_cost(temp_megapixels);
                println!(
                    "[LOG] {} has executed {} optimizations for an estimated speedup of {:.2} seconds or {:.1}%",
                    rule.name,
                    optimizations,
                    (old_time - new_time) / 1e6,
                    (old_time - new_time) / old_time * 100.0
                );
                if optimizations > 0 {
                    changed = true;
                    plan = new_plan;
                }
            }
            i += 1;
            if !changed {
                break;
            }
        }

        let skip_unnecessary_pcie_jumps = Rule {
            name: "Skip Unnecessary PCIe Jumps".to_owned(),
            apply: |plan| {
                //always jumps to GPU regardless of where it came in
                let on_gpu = |node: &Plan| {
                    matches!(
                        node,
                        Plan::Load { .. }
                            | Plan::ColorChange { .. }
                            | Plan::Transform { .. }
                            | Plan::Crop { .. }
                            | Plan::Pancake { .. }
                            | Plan::Blur { .. }
                            | Plan::SaturationChange { .. }
                    )
                };
                //does not need PCIe transfer regardless of if it came in on GPU or CPU and regardless of if it needs outputting on CPU or GPU
                let transparent = |node: &Plan| {
                    matches!(
                        node,
                        Plan::Trim { .. }
                            | Plan::Split { .. }
                            | Plan::FpsChange { .. }
                            | Plan::Concat { .. }
                    )
                };
                let base = plan;
                if !(transparent(base) || on_gpu(base)) {
                    return None;
                }
                let mut changed = false;
                let mut expects = base.expects();
                let mut new_inputs = vec![];
                for (i, input) in base.inputs().into_iter().enumerate() {
                    let want_gpu =
                        on_gpu(input) || (transparent(input) && base.output_on() == Processor::Gpu);
                    if want_gpu && input.output_on() != Processor::Gpu {
                        new_inputs.push(Arc::new(input.with_output_on(Processor::Gpu)));
                        expects[i] = Processor::Gpu;
                        changed = true;
                    } else {
                        new_inputs.push(input.clone());
                    }
                }
                if !changed {
                    return None;
                }
                return Some(Arc::new(base.with_inputs(new_inputs).with_expects(expects)));
            },
        };
        let old_cost = plan.cost(temp_megapixels);
        let (new_plan, opt_count) = skip_unnecessary_pcie_jumps.execute(&plan, (2.0 * 1e6) as u64);
        let new_cost = new_plan.cost(temp_megapixels);
        println!(
            "[LOG] {} has executed {} optimizations for an estimated speedup of {:.2} seconds or {:.1}%",
            skip_unnecessary_pcie_jumps.name,
            opt_count,
            (old_cost - new_cost) / 1e6,
            (old_cost - new_cost) / old_cost * 100.0
        );
        // Last, so no rule above has to look through a Buffer. Overlaps the work that blocks
        // the reading thread: decoding (after each Load) and the encoder (before the Output).
        if self.buffer {
            let add_buffers = buffer_rule();
            let (buffered, count) = add_buffers.execute(&plan, (2.0 * 1e6) as u64);
            println!("[LOG] {} added {} buffers", add_buffers.name, count);
            plan = buffered;
        }
        return plan.to_graph(&ctx.new_stream().unwrap(), &kernels);
    }
}

/// Puts a Buffer after every Load and between the Output and its input.
fn buffer_rule() -> Rule {
    return Rule {
        name: "Buffer Loads and Output".to_owned(),
        apply: |plan| {
            let buffer = |input: &Arc<Plan>, depth| {
                Arc::new(Plan::Buffer {
                    input: input.clone(),
                    depth,
                })
            };
            let is_load = |p: &Plan| matches!(p, Plan::Load { .. });
            return match plan {
                // what's already buffered stays as it is
                Plan::Buffer { .. } => None,
                Plan::Output { input, .. } => {
                    if matches!(**input, Plan::Buffer { .. }) {
                        return None;
                    }
                    // a bare Load under the Output gets a single buffer
                    let depth = if is_load(input) {
                        LOAD_BUFFER_DEPTH
                    } else {
                        OUTPUT_BUFFER_DEPTH
                    };
                    Some(Arc::new(plan.with_inputs(vec![buffer(input, depth)])))
                }
                _ => {
                    let inputs = plan.inputs();
                    if !inputs.iter().any(|i| is_load(i)) {
                        return None;
                    }
                    let inputs = inputs
                        .into_iter()
                        .map(|i| {
                            if is_load(i) {
                                buffer(i, LOAD_BUFFER_DEPTH)
                            } else {
                                i.clone()
                            }
                        })
                        .collect();
                    Some(Arc::new(plan.with_inputs(inputs)))
                }
            };
        },
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes::Processor::{Cpu, Gpu};
    use crate::project::ProjectConfig;
    use ffmpeg_next::Rational;

    fn load(on: Processor) -> Arc<Plan> {
        return Arc::new(Plan::load("media/vid1.mp4").with_output_on(on));
    }
    fn fps_change(input: Arc<Plan>) -> Arc<Plan> {
        let on = input.output_on();
        return Arc::new(Plan::FpsChange {
            input,
            target: Rational::new(30, 1),
            expect_on: on,
            output_on: on,
        });
    }
    fn output(input: Arc<Plan>) -> Arc<Plan> {
        return Arc::new(Plan::Output {
            file: "out.mp4".to_string(),
            expect_on: input.output_on(),
            input,
            config: ProjectConfig {
                width: 1920,
                height: 1080,
                fps: Rational::new(30, 1),
            },
        });
    }
    /// The plan's shape, e.g. `output_cpu(buffer3(load))`.
    fn shape(p: &Plan) -> String {
        let name = match p {
            Plan::Buffer { depth, .. } => format!("buffer{depth}"),
            _ => p.cost_key().to_string(),
        };
        let inputs: Vec<String> = p.inputs().iter().map(|i| shape(i)).collect();
        return if inputs.is_empty() {
            name
        } else {
            format!("{name}({})", inputs.join(","))
        };
    }
    /// The check `to_graph` makes before building: each input is where its reader expects it.
    fn devices_agree(p: &Plan) -> bool {
        return p
            .inputs()
            .iter()
            .zip(p.expects())
            .all(|(i, e)| i.output_on() == e && devices_agree(i));
    }
    fn buffered(p: &Arc<Plan>) -> (Arc<Plan>, u64) {
        return buffer_rule().execute(p, 10_000_000);
    }

    #[test]
    fn buffers_every_load_and_the_output() {
        let concat = Arc::new(Plan::Concat {
            inputs: vec![load(Cpu), fps_change(load(Cpu))],
            expect_on: Cpu,
            output_on: Cpu,
        });
        let (p, count) = buffered(&output(concat));
        assert_eq!(
            shape(&p),
            "output_cpu(buffer3(concat(buffer3(load),fps_change(buffer3(load)))))"
        );
        assert_eq!(count, 3);
        assert!(devices_agree(&p));
    }

    #[test]
    fn a_load_straight_into_the_output_gets_one_buffer() {
        let (p, _) = buffered(&output(load(Gpu)));
        assert_eq!(shape(&p), "output(buffer3(load_gpu))");
    }

    #[test]
    fn running_it_twice_adds_nothing() {
        let (once, _) = buffered(&output(fps_change(load(Cpu))));
        let (twice, count) = buffered(&once);
        assert_eq!(count, 0);
        assert_eq!(shape(&once), shape(&twice));
    }

    #[test]
    fn a_buffer_outputs_where_its_input_does() {
        for on in [Cpu, Gpu] {
            let (p, _) = buffered(&output(fps_change(load(on))));
            assert!(devices_agree(&p), "{on:?}");
            let Plan::Output { input, .. } = &*p else {
                unreachable!()
            };
            assert_eq!(input.output_on(), on);
        }
        // moving a buffer's output moves its input's
        let b = Plan::Buffer {
            input: load(Cpu),
            depth: 3,
        };
        let moved = b.with_output_on(Gpu);
        assert_eq!(moved.output_on(), Gpu);
        assert_eq!(moved.inputs()[0].output_on(), Gpu);
    }
}

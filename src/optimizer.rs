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
pub struct Optimizer {
    rules: Vec<Rule>,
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
                            | Plan::Transition { .. }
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
                let is_output = matches!(base, Plan::Output { .. });
                if !(transparent(base) || on_gpu(base) || is_output) {
                    return None;
                }
                let mut changed = false;
                let mut expects = base.expects();
                let mut new_inputs = vec![];
                for (i, input) in base.inputs().into_iter().enumerate() {
                    let want_gpu = is_output
                        || on_gpu(input)
                        || (transparent(input) && base.output_on() == Processor::Gpu);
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
        return new_plan.to_graph(&ctx.new_stream().unwrap(), &kernels);
    }
}

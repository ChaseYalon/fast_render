use std::sync::Arc;
use std::time::{Duration, Instant};

use cudarc::driver::CudaContext;

use crate::Kernels;
use crate::nodes::{Node, Processor};
use crate::plan::{DevicePreference, NodeTraits, Op, Plan};
///if A(B(x)) = B(A(X))
fn are_swappable(a: &NodeTraits, b: &NodeTraits) -> bool {
    return a.swaps_with.contains(&b.effect) && b.swaps_with.contains(&a.effect);
}

pub struct Rule {
    name: String,
    apply: fn(&Plan) -> Option<Arc<Plan>>,
}
impl Rule {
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
        let old = &plan.inputs;
        let new: Vec<Arc<Plan>> = old.iter().map(|i| self.walk(i, deadline, count)).collect();
        if new.iter().zip(old).all(|(n, o)| Arc::ptr_eq(n, o)) {
            return plan.clone();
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
                let Op::Trim { .. } = plan.op else {
                    return None;
                };
                let x = &plan.inputs[0];
                let t = x.traits();
                if !(t.frame_independent && !t.alters_frame_count && x.inputs.len() == 1) {
                    return None;
                }
                let trim = Plan {
                    op: plan.op.clone(),
                    inputs: x.inputs.clone(),
                    output_on: x.inputs[0].output_on,
                };
                return Some(Arc::new(x.with_inputs(vec![Arc::new(trim)])));
            },
        };
        // X(...(Y(input))) -> XY(...(input)) when X's fuse can merge it with Y, stepping over
        // nodes in between only if they can swap order with Y
        let fuse_nodes = Rule {
            name: "Fuse Nodes".to_string(),
            apply: |plan| {
                let fuse = plan.traits().fuse?;
                if plan.inputs.len() != 1 {
                    return None;
                }
                let mut next = plan.inputs[0].clone();
                let mut skipped: Vec<Arc<Plan>> = vec![]; // nodes between the two, top first
                loop {
                    if let Some(merged) = fuse(plan, &next) {
                        let partner = next.traits();
                        if !skipped.iter().all(|s| are_swappable(&partner, &s.traits())) {
                            return None;
                        }
                        // drop the upstream node: re-stack the skipped nodes on its input
                        let mut input = next.inputs[0].clone();
                        for node in skipped.iter().rev() {
                            input = Arc::new(node.with_inputs(vec![input]));
                        }
                        return Some(Arc::new(Plan {
                            op: merged,
                            inputs: vec![input],
                            output_on: plan.output_on,
                        }));
                    }
                    if next.inputs.len() != 1 {
                        return None;
                    }
                    let upstream = next.inputs[0].clone();
                    skipped.push(next);
                    next = upstream;
                }
            },
        };
        let remove_no_ops = Rule {
            name: "Remove No-ops".to_string(),
            apply: |plan| {
                let does_nothing = plan.traits().does_nothing?;
                if !does_nothing(&plan.op) || plan.inputs.len() != 1 {
                    return None;
                }
                let input = plan.inputs[0].clone();
                // whoever read this node expects frames on its output device
                if input.output_on == plan.output_on {
                    return Some(input);
                }
                return Some(Arc::new(input.with_output_on(plan.output_on)));
            },
        };
        return Optimizer {
            rules: vec![push_trim_earlier, fuse_nodes, remove_no_ops],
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
                        node.traits().device_preference,
                        DevicePreference::GpuOnly | DevicePreference::PrefersGpu
                    )
                };
                //does not need PCIe transfer regardless of if it came in on GPU or CPU and regardless of if it needs outputting on CPU or GPU
                let transparent =
                    |node: &Plan| node.traits().device_preference == DevicePreference::Agnostic;
                let base = plan;
                let is_output = matches!(base.op, Op::Output { .. });
                if !(transparent(base) || on_gpu(base) || is_output) {
                    return None;
                }
                let mut changed = false;
                let mut new_inputs = vec![];
                for input in &base.inputs {
                    let want_gpu = is_output
                        || on_gpu(input)
                        || (transparent(input) && base.output_on == Processor::Gpu);
                    if want_gpu && input.output_on != Processor::Gpu {
                        new_inputs.push(Arc::new(input.with_output_on(Processor::Gpu)));
                        changed = true;
                    } else {
                        new_inputs.push(input.clone());
                    }
                }
                if !changed {
                    return None;
                }
                return Some(Arc::new(base.with_inputs(new_inputs)));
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

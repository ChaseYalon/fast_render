use std::sync::Arc;
use std::time::{Duration, Instant};

use cudarc::driver::CudaContext;

use crate::Kernels;
use crate::nodes::Node;
use crate::plan::Plan;

pub struct Rule {
    name: String,
    identifier: fn(&Plan) -> bool,
    /// Gets the matched plan and returns the whole new section to plug in where it was:
    /// the replacement node and everything upstream of it.
    rewriter: fn(&Plan) -> Arc<Plan>,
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
        let plan = if (self.identifier)(plan) {
            *count += 1;
            (self.rewriter)(plan)
        } else {
            plan.clone()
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
            identifier: |plan| {
                let Plan::Trim { input, .. } = plan else {
                    return false;
                };
                return matches!(
                    **input,
                    Plan::ColorChange { .. }
                        | Plan::Transform { .. }
                        | Plan::Crop { .. }
                        | Plan::Blur { .. }
                        | Plan::SaturationChange { .. }
                );
            },
            rewriter: |plan| {
                let Plan::Trim {
                    input: x,
                    start,
                    end,
                } = plan
                else {
                    unreachable!()
                };
                let trim = Arc::new(Plan::Trim {
                    input: x.inputs()[0].clone(),
                    start: *start,
                    end: *end,
                });
                return Arc::new(x.with_inputs(vec![trim]));
            },
        };
        return Optimizer {
            rules: vec![push_trim_earlier],
        };
    }

    pub fn run(&mut self, base_plan: Arc<Plan>, ctx: &Arc<CudaContext>, kernels: Kernels) -> Node {
        let temp_megapixels = 1080.0f32 * 1920.0 / 1e6;
        let mut plan = base_plan;
        let mut i = 0;
        loop {
            println!("[LOG] Optimization loop {i}");
            let mut changed = false;
            for rule in &self.rules {
                let (new_plan, optimizations) = rule.execute(&plan, (2.0 * 1e6) as u64);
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
                    plan = new_plan; // the next rule and the next pass build on this
                }
            }
            i += 1;
            if !changed {
                break; // fixed point: a full pass changed nothing
            }
        }

        return plan.to_graph(ctx, &kernels);
    }
}

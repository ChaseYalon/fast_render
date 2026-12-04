mod cost_weights;
mod fuzzer;
mod interpreter;
mod nodes;
mod optimizer;
mod plan;
mod project;
mod tuner;
use crate::fuzzer::Fuzzer;
use crate::interpreter::GraphBuilder;
use crate::nodes::{BlankNode, Node};
use crate::optimizer::Optimizer;
use cudarc::driver::{CudaContext, CudaFunction};
use cudarc::nvrtc;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs};

#[derive(Clone)]
pub struct Kernels {
    pub color_change: CudaFunction,
    pub transform: CudaFunction,
    pub pancake: CudaFunction,
    pub blur: CudaFunction,
    pub saturation: CudaFunction,
    pub transition: CudaFunction,
    pub nv12_to_422: CudaFunction,
    pub to_nv12: CudaFunction,
    pub crop: CudaFunction,
}

impl Kernels {
    /// Compiles the CUDA source `src` and loads its function `name` onto `ctx`.
    fn load(ctx: &Arc<CudaContext>, src: &str, name: &str) -> CudaFunction {
        ctx.load_module(nvrtc::compile_ptx(src).unwrap())
            .unwrap()
            .load_function(name)
            .unwrap()
    }

    pub fn new(ctx: &Arc<CudaContext>) -> Kernels {
        let kernels = Kernels {
            color_change: Self::load(ctx, include_str!("kernels/color_change.cu"), "color_change"),
            transform: Self::load(
                ctx,
                include_str!("kernels/transform.cu"),
                "transform_macropixel",
            ),
            pancake: Self::load(ctx, include_str!("kernels/pancake.cu"), "pancake"),
            blur: Self::load(ctx, include_str!("kernels/blur.cu"), "blur"),
            saturation: Self::load(
                ctx,
                include_str!("kernels/saturation_change.cu"),
                "saturation_change",
            ),
            transition: Self::load(ctx, include_str!("kernels/transition.cu"), "transition"),
            nv12_to_422: Self::load(ctx, include_str!("kernels/nv12_to_422.cu"), "nv12_to_422"),
            to_nv12: Self::load(ctx, include_str!("kernels/to_nv12.cu"), "to_nv12"),
            crop: Self::load(ctx, include_str!("kernels/crop.cu"), "crop"),
        };
        println!("[Log] All Cuda modules compiled");
        kernels
    }
}

fn print_stats(label: &str, times_ns: &[u128]) {
    let count = times_ns.len();
    if count == 0 {
        println!("{label}: no runs");
        return;
    }

    let mut sorted = times_ns.to_vec();
    sorted.sort_unstable();

    let sum: u128 = sorted.iter().sum();
    let mean_ns = sum as f64 / count as f64;
    let median_ns = if count % 2 == 1 {
        sorted[count / 2] as f64
    } else {
        (sorted[count / 2 - 1] + sorted[count / 2]) as f64 / 2.0
    };

    let to_secs = |ns: f64| ns / 1_000_000_000.0;
    println!("{label}");
    println!("  count  : {count}");
    println!("  mean   : {:.4} s", to_secs(mean_ns));
    println!("  median : {:.4} s", to_secs(median_ns));
}

#[cfg(feature = "instrument")]
fn print_times(label: &str, o: &mut crate::nodes::output::Output, total_ns: u128) {
    let (pull, convert, encode) = std::mem::take(&mut o.times);
    // encoder/muxer setup and anything else run does outside the three timed stages
    let other = total_ns.saturating_sub(pull + convert + encode);
    println!("[Instrument] {label}");
    for (name, ns) in [
        ("pull (decode + nodes)", pull),
        ("convert (to 4:2:0)", convert),
        ("encode + mux", encode),
        ("other", other),
    ] {
        println!(
            "  {:<22} {:>9.3} s  {:>5.1} %",
            name,
            ns as f64 / 1e9,
            100.0 * ns as f64 / total_ns.max(1) as f64
        );
    }
}
#[cfg(feature = "dhat-heap")]
#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

fn main() {
    #[cfg(feature = "dhat-heap")]
    let _profiler = dhat::Profiler::new_heap();
    #[cfg(feature = "instrument")]
    println!("[LOG] Instrumentation enabled");
    let cuda_ctx = CudaContext::new(0).unwrap();
    // every buffer that crosses streams is ordered by hand (see Output::run), so cudarc's
    // per-use event tracking is pure overhead; it only applies to buffers made after this
    unsafe { cuda_ctx.disable_event_tracking() };
    let kernels = Kernels::new(&cuda_ctx);
    let args: Vec<String> = env::args().collect();

    if args[1] == "--fuzz" {
        let n: usize = args[2].parse().unwrap();
        for _ in 0..n {
            let mut f = Fuzzer::new();
            f.fuzz(true);
        }
        return;
    }
    if args[1] == "--time" {
        let mut cold_times: Vec<u128> = vec![];
        let mut hot_times: Vec<u128> = vec![];
        let path = if args.len() > 2 && args[2] == "--abr" {
            "./vids/abridged/"
        } else {
            "./vids/full/"
        };
        for f in fs::read_dir(path).unwrap() {
            if let Ok(file) = f {
                println!("{:?}", file.path());
                let text = fs::read_to_string(file.path().clone()).unwrap();
                let builder = GraphBuilder::new();
                let (plan, _) = builder.build(text);
                let mut optimizer = Optimizer::new();
                let root = if args.contains(&"--no-op".to_string()) {
                    plan.to_graph(&cuda_ctx.new_stream().unwrap(), &kernels)
                } else {
                    optimizer.run(plan, &cuda_ctx.clone(), kernels.clone())
                };
                if let Node::Output(mut o) = root {
                    let start = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .expect("System time is before the Unix epoch")
                        .as_nanos();
                    o.run();
                    let end = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .expect("System time is before the Unix epoch")
                        .as_nanos();
                    println!("[LOG] Cold Time: {}", (end - start) / 1e9 as u128);
                    #[cfg(feature = "instrument")]
                    print_times("cold run", &mut o, end - start);
                    cold_times.push(end - start);
                    o.reset(); // the first run consumed every frame; rewind the graph

                    let start = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .expect("System time is before the Unix epoch")
                        .as_nanos();
                    o.run();
                    let end = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .expect("System time is before the Unix epoch")
                        .as_nanos();
                    println!("[LOG] Hot Time: {}", (end - start) / 1e9 as u128);
                    #[cfg(feature = "instrument")]
                    print_times("hot run", &mut o, end - start);
                    hot_times.push(end - start)
                } else {
                    unreachable!()
                }
            } else {
                panic!();
            }
        }
        print_stats("Cold runs", &cold_times);
        print_stats("Hot runs", &hot_times);
        return;
    }
    if args[1] == "--tune" {
        let train = args.get(2).map_or(15, |a| a.parse().unwrap());
        let eval = args.get(3).map_or(0, |a| a.parse().unwrap());
        tuner::run(&cuda_ctx, &kernels, train, eval);
        return;
    }

    let text = fs::read_to_string(args[1].clone()).unwrap();
    let builder = GraphBuilder::new();
    let (plan, _) = builder.build(text);
    let mut optimizer = Optimizer::new();
    let root = if args.contains(&"--no-op".to_string()) {
        plan.to_graph(&cuda_ctx.new_stream().unwrap(), &kernels)
    } else {
        optimizer.run(plan, &cuda_ctx, kernels)
    };
    if let Node::Output(mut o) = root {
        #[cfg(feature = "instrument")]
        let start = std::time::Instant::now();

        o.run();
        #[cfg(feature = "instrument")]
        print_times("run", &mut o, start.elapsed().as_nanos());
    } else {
        unreachable!()
    }
}

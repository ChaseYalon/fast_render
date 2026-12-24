//this is...
use std::{
    fs, panic,
    sync::Arc,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PinnedHostSlice, PushKernelArg,
};

use crate::Kernels;
use crate::cost_weights;
use crate::fuzzer::Fuzzer;
use crate::interpreter::GraphBuilder;
use crate::nodes::{BlankNode, Node};
use crate::plan::Plan;

/// A panic can leave the CUDA context unusable; stop after this many in a row.
const MAX_FAILS: usize = 3;
const PROBE_EVERY_FRAMES: u32 = 30;
const GPU_NODES: [&str; 6] = [
    "blur",
    "color_change",
    "saturation_change",
    "transform",
    "pancake",
    "transition",
];
//this code = poopy
/// Every node of the rendered graph `n`, next to the plan node `p` it was built from. The cost
/// model reads the plan; the measured time comes from the node.
fn all_nodes<'a>(p: &'a Plan, n: &'a Node, out: &mut Vec<(&'a Plan, &'a Node)>) {
    out.push((p, n));
    // a Split that never pulled a frame shows no input, so its subtree is left out, as before
    for (pi, ni) in p.inputs.iter().zip(n.previous_nodes()) {
        all_nodes(pi, ni, out);
    }
}

fn now() -> u64 {
    return SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(f32::total_cmp);
    return v[v.len() / 2];
}

/// One synthetic 1080p plane through the per-frame path every GPU node takes:
/// memcpy into pinned memory, upload, two blur passes, download.
struct Probe {
    ctx: Arc<CudaContext>,
    s: Arc<CudaStream>,
    blur: CudaFunction,
    frame: Vec<u8>,
    pinned: PinnedHostSlice<u8>,
    weights: CudaSlice<f32>,
    tmp: CudaSlice<u8>,
    out: CudaSlice<u8>,
}

impl Probe {
    const W: i32 = 1920;
    const H: i32 = 1080;

    fn new(ctx: &Arc<CudaContext>, kernels: &Kernels) -> Probe {
        let len = (Self::W * Self::H) as usize;
        let s = ctx.new_stream().unwrap();
        return Probe {
            ctx: ctx.clone(),
            blur: kernels.blur.clone(),
            frame: vec![128u8; len],
            pinned: unsafe { ctx.alloc_pinned_with_flags::<u8>(len, 0) }.unwrap(),
            weights: s.clone_htod(&[1.0f32 / 9.0; 9]).unwrap(),
            tmp: s.alloc_zeros::<u8>(len).unwrap(),
            out: s.alloc_zeros::<u8>(len).unwrap(),
            s,
        };
    }

    /// Megabytes in one probe plane.
    const MB: f32 = (Self::W * Self::H) as f32 / 1e6;

    /// (total, upload, download) us.
    fn once(&mut self) -> (f32, f32, f32) {
        let (w, h, radius) = (Self::W, Self::H, 4i32);
        let cfg = LaunchConfig::for_num_elems(self.frame.len() as u32);
        let (horizontal, vertical) = (1i32, 0i32);
        let t = Instant::now();
        self.pinned
            .as_mut_slice()
            .unwrap()
            .copy_from_slice(&self.frame);
        let input = self.s.clone_htod(&self.pinned).unwrap();
        self.s.synchronize().unwrap();
        let up = t.elapsed().as_micros() as f32;
        let mut b = self.s.launch_builder(&self.blur);
        b.arg(&input)
            .arg(&mut self.tmp)
            .arg(&self.weights)
            .arg(&w)
            .arg(&h)
            .arg(&radius)
            .arg(&horizontal);
        unsafe { b.launch(cfg) }.unwrap();
        let mut b = self.s.launch_builder(&self.blur);
        b.arg(&self.tmp)
            .arg(&mut self.out)
            .arg(&self.weights)
            .arg(&w)
            .arg(&h)
            .arg(&radius)
            .arg(&vertical);
        unsafe { b.launch(cfg) }.unwrap();
        self.s.synchronize().unwrap();
        let t_down = Instant::now();
        self.s.memcpy_dtoh(&self.out, &mut self.pinned).unwrap();
        self.s.synchronize().unwrap();
        self.frame.copy_from_slice(self.pinned.as_slice().unwrap());
        let down = t_down.elapsed().as_micros() as f32;
        return (t.elapsed().as_micros() as f32, up, down);
    }

    /// Waits for the render's in-flight GPU work, then the median of 3 runs after 1 warm-up,
    /// as (total us, upload us per MB, download us per MB).
    fn sample(&mut self) -> (f32, f32, f32) {
        self.ctx.synchronize().unwrap();
        self.once();
        let runs = [self.once(), self.once(), self.once()];
        return (
            median(&mut runs.map(|r| r.0)),
            median(&mut runs.map(|r| r.1)) / Self::MB,
            median(&mut runs.map(|r| r.2)) / Self::MB,
        );
    }
}

/// Builds and renders `text` with the probe sampled every PROBE_EVERY_FRAMES frames,
/// deletes the video, returns the plan, the graph built from it, its megapixels and the median
/// probe (total us, upload us per MB, download us per MB). None if the graph panicked.
fn render(
    text: String,
    ctx: &Arc<CudaContext>,
    kernels: &Kernels,
) -> Option<(Arc<Plan>, Node, f32, (f32, f32, f32))> {
    let r = panic::catch_unwind(panic::AssertUnwindSafe(|| render_inner(text, ctx, kernels)));
    if r.is_err() {
        ctx.synchronize().ok();
    }
    return r.ok();
}

fn render_inner(
    text: String,
    ctx: &Arc<CudaContext>,
    kernels: &Kernels,
) -> (Arc<Plan>, Node, f32, (f32, f32, f32)) {
    let (plan, cfg) = GraphBuilder::new().build(text);
    let Node::Output(mut o) = plan.to_graph(&ctx.new_stream().unwrap(), kernels) else {
        unreachable!()
    };
    let mut probe = Probe::new(ctx, kernels);
    o.probe = Some((PROBE_EVERY_FRAMES, Box::new(move || probe.sample())));
    let expected = o.frame_count();
    o.run();
    if expected != o.time().1 as u64 {
        println!(
            "[Tune] frame_count said {expected}, rendered {}",
            o.time().1
        );
    }
    let _ = fs::remove_file(&o.output_file_name);
    let mut samples = std::mem::take(&mut o.probe_samples);
    if samples.is_empty() {
        samples.push(Probe::new(ctx, kernels).sample()); // shorter than PROBE_EVERY_FRAMES
    }
    let probe = (
        median(&mut samples.iter().map(|s| s.0).collect::<Vec<_>>()),
        median(&mut samples.iter().map(|s| s.1).collect::<Vec<_>>()),
        median(&mut samples.iter().map(|s| s.2).collect::<Vec<_>>()),
    );
    return (
        plan,
        Node::Output(o),
        (cfg.width * cfg.height) as f32 / 1e6,
        probe,
    );
}

/// Non-negative least squares: refits without the most negative weight until none are left.
fn fit(xs: &[Vec<f64>], ys: &[f64]) -> Vec<f64> {
    let n = xs[0].len();
    let mut active: Vec<usize> = (0..n).collect();
    loop {
        let sub: Vec<Vec<f64>> = xs
            .iter()
            .map(|x| active.iter().map(|&i| x[i]).collect())
            .collect();
        let w = if active.is_empty() {
            vec![]
        } else {
            least_squares(&sub, ys)
        };
        match (0..w.len())
            .filter(|&k| w[k] < 0.0)
            .min_by(|&a, &b| w[a].total_cmp(&w[b]))
        {
            Some(k) => {
                active.remove(k);
            }
            None => {
                let mut out = vec![0.0; n];
                for (k, &i) in active.iter().enumerate() {
                    out[i] = w[k];
                }
                return out;
            }
        }
    }
}

/// Least squares via the normal equations and gaussian elimination.
fn least_squares(xs: &[Vec<f64>], ys: &[f64]) -> Vec<f64> {
    let n = xs[0].len();
    let mut m = vec![vec![0.0f64; n + 1]; n];
    for (x, &y) in xs.iter().zip(ys) {
        for i in 0..n {
            for j in 0..n {
                m[i][j] += x[i] * x[j];
            }
            m[i][n] += x[i] * y;
        }
    }
    for c in 0..n {
        if m[c][c].abs() < 1e-12 {
            continue;
        }
        for r in 0..n {
            if r != c {
                let k = m[r][c] / m[c][c];
                for j in c..=n {
                    m[r][j] -= k * m[c][j];
                }
            }
        }
    }
    return (0..n)
        .map(|i| {
            if m[i][i].abs() < 1e-12 {
                0.0
            } else {
                m[i][n] / m[i][i]
            }
        })
        .collect();
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
    let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
    return cov / (va * vb).sqrt();
}

struct Row {
    graph: usize,
    name: &'static str,
    x: Vec<f64>,
    y: f64,
}

/// Each node instance is one row: x = features * mp * frames, y = measured us / graph speed,
/// where graph speed = that graph's median probe / the median over all training graphs.
/// `train` fuzz graphs to fit, then evaluates on vids/abridged plus `eval` fresh fuzz graphs.
pub fn run(ctx: &Arc<CudaContext>, kernels: &Kernels, train: usize, eval: usize) {
    let mut rows: Vec<Row> = vec![];
    let mut graph_probe: Vec<f32> = vec![];
    let mut graph_transfer: Vec<(f32, f32)> = vec![];
    let mut fails = 0;
    for i in 0..train {
        let Some((plan, root, mp, (probe_us, up, down))) =
            render(Fuzzer::new().fuzz(false), ctx, kernels)
        else {
            println!("[Tune] {} train {}/{train} panicked, skipped", now(), i + 1);
            fails += 1;
            if fails == MAX_FAILS {
                break;
            }
            continue;
        };
        fails = 0;
        println!(
            "[Tune] {} train {}/{train}, probe {probe_us:.0} us",
            now(),
            i + 1
        );
        let g = graph_probe.len();
        graph_probe.push(probe_us);
        graph_transfer.push((up, down));
        let mut nodes = vec![];
        all_nodes(&plan, &root, &mut nodes);
        for (p, n) in nodes {
            let (name, features) = (p.cost_key(), p.cost_features());
            let t = n.time();
            let scale = mp as f64 * t.1 as f64;
            // per-frame features, then 1 for the one-off cost
            let mut x: Vec<f64> = features.iter().map(|&f| f as f64 * scale).collect();
            x.push(1.0);
            rows.push(Row {
                graph: g,
                name,
                x,
                y: t.0 as f64,
            });
        }
    }

    let probe_ref = median(&mut graph_probe.clone());
    cost_weights::set_probe_ref(probe_ref);
    let speed: Vec<f64> = graph_probe
        .iter()
        .map(|&p| (p / probe_ref) as f64)
        .collect();
    for r in rows.iter_mut() {
        r.y /= speed[r.graph];
    }

    // measured by the probe, scaled to the reference machine like everything else
    let upload = median(
        &mut (0..graph_transfer.len())
            .map(|g| graph_transfer[g].0 / speed[g] as f32)
            .collect::<Vec<_>>(),
    );
    let download = median(
        &mut (0..graph_transfer.len())
            .map(|g| graph_transfer[g].1 / speed[g] as f32)
            .collect::<Vec<_>>(),
    );
    cost_weights::set("upload", &[upload, 0.0]);
    cost_weights::set("download", &[download, 0.0]);

    let mut names: Vec<&str> = rows.iter().map(|r| r.name).collect();
    names.sort();
    names.dedup();
    let mut report = format!(
        "\nprobe ref {probe_ref:.0} us; upload {upload:.0} us/MB, download {download:.0} us/MB; ms below are reference-machine ms\n\
         {:<20} {:>6} {:>12} {:>12} {:>8}  weights\n",
        "node", "count", "measured ms", "fitted ms", "error"
    );
    let mut fitted_row = vec![0.0; rows.len()];
    for name in names {
        let idx: Vec<usize> = (0..rows.len()).filter(|&i| rows[i].name == name).collect();
        let xs: Vec<Vec<f64>> = idx.iter().map(|&i| rows[i].x.clone()).collect();
        let ys: Vec<f64> = idx.iter().map(|&i| rows[i].y).collect();
        let w = fit(&xs, &ys);
        for &i in &idx {
            fitted_row[i] = rows[i].x.iter().zip(&w).map(|(a, b)| a * b).sum();
        }
        let measured: f64 = ys.iter().sum();
        let fitted: f64 = idx.iter().map(|&i| fitted_row[i]).sum();
        let err = if measured > 0.0 {
            format!("{:>7.1}%", (fitted - measured) / measured * 100.0)
        } else {
            "-".into()
        };
        report += &format!(
            "{name:<20} {:>6} {:>12.0} {:>12.0} {err:>8}  {w:.1?}\n",
            idx.len(),
            measured / 1e3,
            fitted / 1e3
        );
        cost_weights::set(name, &w.iter().map(|&v| v as f32).collect::<Vec<_>>());
    }

    // bias check: a probe that measures the graph rather than the machine tracks GPU share
    let gpu_share: Vec<f64> = (0..graph_probe.len())
        .map(|g| {
            let (mut gpu, mut all) = (0.0, 0.0);
            for (i, r) in rows.iter().enumerate().filter(|(_, r)| r.graph == g) {
                all += fitted_row[i];
                if GPU_NODES.contains(&r.name) {
                    gpu += fitted_row[i];
                }
            }
            if all > 0.0 { gpu / all } else { 0.0 }
        })
        .collect();
    report += &format!("\n{:<8} {:>6} {:>10}\n", "graph", "speed", "gpu share");
    for g in 0..graph_probe.len() {
        report += &format!(
            "{:<8} {:>6.2} {:>9.0}%\n",
            g + 1,
            speed[g],
            gpu_share[g] * 100.0
        );
    }
    report += &format!(
        "speed vs gpu share: r = {:.2}\n",
        pearson(&speed, &gpu_share)
    );

    // the weights must be written before evaluate's first cost() call loads them
    report += &evaluate(ctx, kernels, probe_ref, eval);
    print!("{report}");
}

/// Every pair of nodes in a graph, weighted by how far apart their measured times are, so big
/// gaps (big optimizations) count and near-ties don't. `p` is scaled to sum to `m` first, so only
/// relative cost matters. Returns (weight, weight ranked right, |predicted gap - measured gap|).
fn pairs(m: &[f64], p: &[f64]) -> (f64, f64, f64) {
    let scale = m.iter().sum::<f64>() / p.iter().sum::<f64>().max(1e-9);
    let (mut w, mut right, mut gap_err) = (0.0, 0.0, 0.0);
    for i in 0..m.len() {
        for j in i + 1..m.len() {
            let (dm, dp) = (m[i] - m[j], (p[i] - p[j]) * scale);
            w += dm.abs();
            right += if dm * dp > 0.0 { dm.abs() } else { 0.0 };
            gap_err += (dp - dm).abs();
        }
    }
    return (w, right, gap_err);
}

/// Scores how well cost(mp) * frames ranks the nodes inside each graph, and by how much,
/// on vids/abridged and `fuzz` fresh fuzz graphs.
fn evaluate(ctx: &Arc<CudaContext>, kernels: &Kernels, probe_ref: f32, fuzz: usize) -> String {
    let mut total: Vec<(&'static str, f64, f64, u32)> = vec![];
    let mut report = format!(
        "
rank = share of pairwise gaps ordered right, gap error = |predicted - measured gap| / gap,
         both weighted by measured gap, after scaling each graph's prediction to its measured total
         {:<28} {:>6} {:>12} {:>7} {:>10}
",
        "graph", "nodes", "measured ms", "rank", "gap error"
    );
    let mut files: Vec<_> = fs::read_dir("./vids/abridged/")
        .unwrap()
        .flatten()
        .map(|f| f.path())
        .collect();
    files.sort();
    let mut graphs: Vec<(String, String)> = files
        .iter()
        .map(|p| {
            (
                p.file_name().unwrap().to_string_lossy().to_string(),
                fs::read_to_string(p).unwrap(),
            )
        })
        .collect();
    graphs.extend((0..fuzz).map(|i| (format!("fuzz {}", i + 1), Fuzzer::new().fuzz(false))));
    let (mut all, n, mut fails) = ((0.0, 0.0, 0.0), graphs.len(), 0);
    let mut ranks: Vec<f32> = vec![];
    for (k, (file, text)) in graphs.into_iter().enumerate() {
        let Some((plan, root, mp, (probe_us, _, _))) = render(text, ctx, kernels) else {
            println!("[Tune] {} eval {}/{n} panicked, skipped", now(), k + 1);
            fails += 1;
            if fails == MAX_FAILS {
                break;
            }
            continue;
        };
        fails = 0;
        println!(
            "[Tune] {} eval {}/{n}, probe {probe_us:.0} us",
            now(),
            k + 1
        );
        cost_weights::set_speed(probe_us / probe_ref);
        let mut nodes = vec![];
        all_nodes(&plan, &root, &mut nodes);
        let (mut ms, mut ps) = (vec![], vec![]);
        for (p, n) in &nodes {
            let t = n.time();
            ms.push(t.0 as f64);
            ps.push(p.cost(mp) as f64 * t.1 as f64 + p.fixed_cost() as f64);
        }
        let scale = ms.iter().sum::<f64>() / ps.iter().sum::<f64>().max(1e-9);
        for (i, (plan_node, _)) in nodes.iter().enumerate() {
            let (name, m, p) = (plan_node.cost_key(), ms[i], ps[i] * scale);
            match total.iter_mut().find(|e| e.0 == name) {
                Some(e) => {
                    e.1 += m;
                    e.2 += p;
                    e.3 += 1;
                }
                None => total.push((name, m, p, 1)),
            }
        }
        let (w, right, gap_err) = pairs(&ms, &ps);
        all = (all.0 + w, all.1 + right, all.2 + gap_err);
        ranks.push((right / w * 100.0) as f32);
        report += &format!(
            "{file:<28} {:>6} {:>12.0} {:>6.1}% {:>9.1}%
",
            nodes.len(),
            ms.iter().sum::<f64>() / 1e3,
            right / w * 100.0,
            gap_err / w * 100.0
        );
    }

    if !ranks.is_empty() {
        let worst = ranks.iter().cloned().fold(f32::MAX, f32::min);
        report += &format!(
            "{} graphs: rank {:.1}%, gap error {:.1}% (pooled); per-graph rank median {:.1}%, worst {:.1}%
",
            ranks.len(),
            all.1 / all.0 * 100.0,
            all.2 / all.0 * 100.0,
            median(&mut ranks.clone()),
            worst
        );
    }

    total.sort_by(|a, b| b.1.total_cmp(&a.1));
    report += &format!(
        "
relative error: each graph's prediction scaled to its measured total
         {:<20} {:>6} {:>12} {:>12} {:>8}
",
        "node", "count", "measured ms", "predicted ms", "error"
    );
    for (k, m, p, c) in &total {
        let err = if *m > 0.0 {
            format!("{:>7.1}%", (p - m) / m * 100.0)
        } else {
            "-".into()
        };
        report += &format!(
            "{k:<20} {c:>6} {:>12.0} {:>12.0} {err:>8}
",
            m / 1e3,
            p / 1e3
        );
    }
    return report;
}

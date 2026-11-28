use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::Arc,
    time::Instant,
};

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

use crate::cost_weights;
use crate::nodes::{
    BlankNode, Frame, GpuFrame, HashOutput, Node, PinnedPool, Plane, node::Timings,
};

/// Gaussian blur of the whole frame.
pub struct Blur {
    pub(crate) input: Box<Node>,
    cuda_fn: CudaFunction,
    stream: Arc<CudaStream>,
    hash: HashOutput,
    pub(crate) sigma: f32,
    luma_weights: CudaSlice<f32>,
    luma_radius: i32,
    chroma_weights: CudaSlice<f32>,
    chroma_radius: i32,
    ready: Option<Frame>,
    on_gpu: Option<GpuFrame>,
    primed: bool,
    pool: PinnedPool,
    scratch: [Option<(CudaSlice<u8>, CudaSlice<u8>)>; 4],
    time: Timings,
    // time spent pulling input frames during the current next_frame, us
    input_us: u64,
}

fn gaussian(sigma: f32) -> (Vec<f32>, i32) {
    let radius = (3.0 * sigma).ceil() as i32;
    let mut weights: Vec<f32> = (-radius..=radius)
        .map(|i| (-((i * i) as f32) / (2.0 * sigma * sigma)).exp())
        .collect();
    let total: f32 = weights.iter().sum();
    for w in weights.iter_mut() {
        *w /= total;
    }
    return (weights, radius);
}

impl Blur {
    pub fn new(input: Node, sigma: f32, cuda_fn: CudaFunction, stream: Arc<CudaStream>) -> Blur {
        assert!(sigma > 0.0, "sigma must be positive");
        let (luma, luma_radius) = gaussian(sigma);
        // chroma is half as wide, so the horizontal blur uses half the sigma
        let (chroma, chroma_radius) = gaussian(sigma / 2.0);
        let luma_weights = stream.clone_htod(&luma).unwrap();
        let chroma_weights = stream.clone_htod(&chroma).unwrap();
        return Blur {
            input: Box::new(input),
            cuda_fn,
            pool: PinnedPool::new(stream.clone()),
            stream,
            hash: 0,
            sigma,
            luma_weights,
            luma_radius,
            chroma_weights,
            chroma_radius,
            ready: None,
            on_gpu: None,
            primed: false,
            scratch: [None, None, None, None],
            time: Timings(0, 0),
            input_us: 0,
        };
    }

    fn run_plane(&mut self, slot: usize, plane: &[u8], w: i32, h: i32, chroma: bool) -> Plane {
        let s = &self.stream;
        let len = plane.len();
        if self.scratch[slot]
            .as_ref()
            .is_none_or(|(t, _)| t.len() != len)
        {
            // the kernel writes every byte, so the buffers don't need zeroing
            let alloc = || unsafe { s.alloc::<u8>(len) }.unwrap();
            self.scratch[slot] = Some((alloc(), alloc()));
        }
        let (temp, out) = self.scratch[slot].as_mut().unwrap();
        let (h_weights, h_radius) = if chroma {
            (&self.chroma_weights, self.chroma_radius)
        } else {
            (&self.luma_weights, self.luma_radius)
        };
        let (v_weights, v_radius) = (&self.luma_weights, self.luma_radius);
        let input = self.pool.upload(plane);
        let cfg = LaunchConfig::for_num_elems(len as u32);
        let horizontal = 1i32;
        let vertical = 0i32;

        let mut builder = s.launch_builder(&self.cuda_fn);
        builder
            .arg(&input)
            .arg(&mut *temp)
            .arg(h_weights)
            .arg(&w)
            .arg(&h)
            .arg(&h_radius)
            .arg(&horizontal);
        unsafe { builder.launch(cfg) }.unwrap();

        let mut builder = s.launch_builder(&self.cuda_fn);
        builder
            .arg(&*temp)
            .arg(&mut *out)
            .arg(v_weights)
            .arg(&w)
            .arg(&h)
            .arg(&v_radius)
            .arg(&vertical);
        unsafe { builder.launch(cfg) }.unwrap();

        let result = self.pool.download(out);
        self.pool.keep(input);
        return result;
    }

    /// Shape of the cost: kernel_cost = Σ weight_i * feature_i (here a*sigma + b).
    pub fn cost_features(&self) -> Vec<f32> {
        return vec![self.sigma, 1.0];
    }

    fn launch(&mut self) -> Option<GpuFrame> {
        let t1 = Instant::now();
        let f = self.input.next_frame();
        self.input_us += t1.elapsed().as_micros() as u64;
        let f = f?;
        let w = f.width as i32;
        let h = f.height as i32;

        let y = self.run_plane(0, &f.y, w, h, false);
        let u = self.run_plane(1, &f.u, w / 2, h, true);
        let v = self.run_plane(2, &f.v, w / 2, h, true);
        let a = f.a.as_ref().map(|a| self.run_plane(3, a, w, h, false));
        return Some(self.pool.seal(f.width, f.height, y, u, v, a));
    }
}

impl BlankNode for Blur {
    fn reset(&mut self) {
        self.input.reset();
        self.ready = None;
        self.on_gpu = None;
        self.primed = false;
    }
    fn fps(&mut self) -> ffmpeg_next::Rational {
        return self.input.fps();
    }
    fn frame_count(&mut self) -> u64 {
        return self.input.frame_count();
    }
    fn get_hash(&self) -> HashOutput {
        return self.hash;
    }
    fn node_hash(&mut self) {
        self.input.node_hash();
        let mut h = DefaultHasher::new();
        self.input.get_hash().hash(&mut h);
        self.sigma.to_bits().hash(&mut h);
        self.cuda_fn.const_size_bytes().unwrap().hash(&mut h);
        self.hash = h.finish();
    }
    fn next_frame(&mut self) -> Option<Frame> {
        let t0 = Instant::now();
        self.input_us = 0;
        if !self.primed {
            self.ready = self.launch().map(|g| self.pool.finish(g));
            self.on_gpu = self.launch();
            self.primed = true;
        }
        let out = self.ready.take();
        if out.is_some() {
            self.ready = self.on_gpu.take().map(|g| self.pool.finish(g));
            self.on_gpu = self.launch();
            self.time.1 += 1;
        }
        self.time.0 += (t0.elapsed().as_micros() as u64).saturating_sub(self.input_us);
        return out;
    }
    fn time(&self) -> Timings {
        return self.time.clone();
    }
    fn cost(&self, megapixel_count: f32) -> f32 {
        // us per frame per megapixel = weights · features, weights fit by `--tune`
        let kernel_cost = cost_weights::eval("blur", &self.cost_features());
        return megapixel_count * kernel_cost;
    }
    fn fixed_cost(&self) -> f32 {
        return cost_weights::fixed("blur", self.cost_features().len());
    }
}

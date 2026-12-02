use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::Arc,
    time::Instant,
};

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

use crate::nodes::{
    BlankNode, Frame, GpuFrame, HashOutput, Node, PinnedPool, Processor, node::Timings,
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
    pool: PinnedPool,
    output_on: Processor,
    scratch: [Option<CudaSlice<u8>>; 4],
    time: Timings,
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
    pub fn new(
        input: Node,
        sigma: f32,
        cuda_fn: CudaFunction,
        stream: Arc<CudaStream>,
        output_on: Processor,
    ) -> Blur {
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
            output_on,
            scratch: [None, None, None, None],
            time: Timings(0, 0),
        };
    }

    fn run_plane(
        &mut self,
        slot: usize,
        plane: &CudaSlice<u8>,
        w: i32,
        h: i32,
        chroma: bool,
    ) -> Arc<CudaSlice<u8>> {
        let s = &self.stream;
        let len = plane.len();
        if self.scratch[slot].as_ref().is_none_or(|t| t.len() != len) {
            self.scratch[slot] = Some(unsafe { s.alloc::<u8>(len) }.unwrap());
        }
        let temp = self.scratch[slot].as_mut().unwrap();
        let mut out = unsafe { s.alloc::<u8>(len) }.unwrap();
        let (h_weights, h_radius) = if chroma {
            (&self.chroma_weights, self.chroma_radius)
        } else {
            (&self.luma_weights, self.luma_radius)
        };
        let (v_weights, v_radius) = (&self.luma_weights, self.luma_radius);
        let cfg = LaunchConfig::for_num_elems(len as u32);
        let horizontal = 1i32;
        let vertical = 0i32;

        let mut builder = s.launch_builder(&self.cuda_fn);
        builder
            .arg(plane)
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
            .arg(&mut out)
            .arg(v_weights)
            .arg(&w)
            .arg(&h)
            .arg(&v_radius)
            .arg(&vertical);
        unsafe { builder.launch(cfg) }.unwrap();

        return Arc::new(out);
    }
}

impl BlankNode for Blur {
    fn reset(&mut self) {
        self.input.reset();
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
        let f = self.input.next_frame()?;
        let t0 = Instant::now();
        let f = self.pool.to_gpu(f);
        let w = f.width as i32;
        let h = f.height as i32;
        let out = GpuFrame {
            width: f.width,
            height: f.height,
            y: self.run_plane(0, &f.y, w, h, false),
            u: self.run_plane(1, &f.u, w / 2, h, true),
            v: self.run_plane(2, &f.v, w / 2, h, true),
            a: f.a.as_ref().map(|a| self.run_plane(3, a, w, h, false)),
        };
        self.time.0 += t0.elapsed().as_micros() as u64;
        self.time.1 += 1;
        return Some(self.pool.to(Frame::Gpu(out), self.output_on));
    }
    fn time(&self) -> Timings {
        return self.time.clone();
    }
    fn previous_nodes(&self) -> Vec<&Node> {
        return vec![&*self.input];
    }
}

use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};

use crate::nodes::{
    BlankNode, Frame, GpuFrame, HashOutput, Node, PinnedPool, Processor, node::Timings,
};

/// Makes everything outside a window transparent. The frame keeps its size.
pub struct Crop {
    pub(crate) left_x: usize,
    pub(crate) left_y: usize,
    pub(crate) right_x: usize,
    pub(crate) right_y: usize,
    pub(crate) input: Box<Node>,
    cuda_fn: CudaFunction,
    cuda_stream: Arc<CudaStream>,
    hash: HashOutput,
    pool: PinnedPool,
    output_on: Processor,
    time: Timings,
}

impl Crop {
    pub fn new(
        input: Node,
        left_x: usize,
        left_y: usize,
        right_x: usize,
        right_y: usize,
        cuda_fn: CudaFunction,
        cuda_stream: Arc<CudaStream>,
        output_on: Processor,
    ) -> Crop {
        assert!(
            left_x < right_x && left_y < right_y,
            "crop corners are backwards"
        );
        return Crop {
            left_x,
            left_y,
            right_x,
            right_y,
            input: Box::new(input),
            cuda_fn,
            pool: PinnedPool::new(cuda_stream.clone()),
            cuda_stream,
            hash: 0,
            output_on,
            time: Timings(0, 0),
        };
    }
}

/// `window` is (left_x, left_y, right_x, right_y).
pub(crate) fn crop(
    stream: &Arc<CudaStream>,
    cuda_fn: &CudaFunction,
    window: (usize, usize, usize, usize),
    f: &GpuFrame,
) -> GpuFrame {
    let n = (f.width * f.height) as usize;
    // the kernel only reads in_a when has_alpha is set, so luma stands in when there's none
    let in_a = f.a.as_deref().unwrap_or(&f.y);
    let has_alpha = f.a.is_some() as i32;
    let mut out_a = unsafe { stream.alloc::<u8>(n) }.unwrap();

    let width = f.width as i32;
    let height = f.height as i32;
    let clamp = |v: usize| v.min(i32::MAX as usize) as i32;
    let (left_x, left_y) = (clamp(window.0), clamp(window.1));
    let (right_x, right_y) = (clamp(window.2), clamp(window.3));

    let mut builder = stream.launch_builder(cuda_fn);
    builder
        .arg(in_a)
        .arg(&has_alpha)
        .arg(&mut out_a)
        .arg(&width)
        .arg(&height)
        .arg(&left_x)
        .arg(&left_y)
        .arg(&right_x)
        .arg(&right_y);
    unsafe { builder.launch(LaunchConfig::for_num_elems(n as u32)) }.unwrap();

    return GpuFrame {
        a: Some(Arc::new(out_a)),
        ..f.clone()
    };
}

impl BlankNode for Crop {
    fn reset(&mut self) {
        self.input.reset();
    }
    fn fps(&mut self) -> ffmpeg_next::Rational {
        return self.input.fps();
    }
    fn frame_count(&mut self) -> u64 {
        return self.input.frame_count();
    }
    fn node_hash(&mut self) {
        self.input.node_hash();
        let mut h = DefaultHasher::new();
        self.left_x.hash(&mut h);
        self.left_y.hash(&mut h);
        self.right_x.hash(&mut h);
        self.right_y.hash(&mut h);
        self.input.get_hash().hash(&mut h);
        self.hash = h.finish();
    }
    fn get_hash(&self) -> HashOutput {
        return self.hash;
    }
    fn next_frame(&mut self) -> Option<Frame> {
        let f = self.input.next_frame()?;
        let t0 = Instant::now();
        let f = self.pool.to_gpu(f);
        let window = (self.left_x, self.left_y, self.right_x, self.right_y);
        let out = crop(&self.cuda_stream, &self.cuda_fn, window, &f);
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

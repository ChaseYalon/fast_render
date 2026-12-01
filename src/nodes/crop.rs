use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

use crate::nodes::{BlankNode, Frame, GpuFrame, HashOutput, Node, PinnedPool, Plane, node::Timings};

/// Makes everything outside a window transparent. The frame keeps its size.
pub struct Crop {
    pub(crate) left_x: usize,
    pub(crate) left_y: usize,
    pub(crate) right_x: usize,
    pub(crate) right_y: usize,
    pub(crate) input: Box<Node>,
    cuda_fn: CudaFunction,
    cuda_stream: Arc<CudaStream>,
    // stands in for the alpha plane when the input has none (the kernel never reads it then)
    no_alpha: CudaSlice<u8>,
    hash: HashOutput,
    // the pipeline: `ready` is handed out next, `on_gpu` is the frame after it
    ready: Option<Frame>,
    on_gpu: Option<GpuFrame>,
    primed: bool,
    pool: PinnedPool,
    time: Timings,
    input_us: u64,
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
            no_alpha: cuda_stream.alloc_zeros::<u8>(1).unwrap(),
            pool: PinnedPool::new(cuda_stream.clone()),
            cuda_stream,
            hash: 0,
            ready: None,
            on_gpu: None,
            primed: false,
            time: Timings(0, 0),
            input_us: 0,
        };
    }

    /// Pulls the next input frame and queues the alpha upload (if any), the kernel and the
    /// download. `None` when the input has ended.
    fn launch(&mut self) -> Option<GpuFrame> {
        let t1 = Instant::now();
        let f = self.input.next_frame();
        self.input_us += t1.elapsed().as_micros() as u64;
        let f = f?;

        let n = (f.width * f.height) as usize;
        let in_a_buf = f.a.as_ref().map(|a| self.pool.upload(a));
        let in_a = in_a_buf.as_ref().unwrap_or(&self.no_alpha);
        let has_alpha = f.a.is_some() as i32;
        let mut out_a = self.cuda_stream.alloc_zeros::<u8>(n).unwrap();

        let width = f.width as i32;
        let height = f.height as i32;
        // a window that sticks out past the frame is clamped to it
        let clamp = |v: usize| v.min(i32::MAX as usize) as i32;
        let (left_x, left_y) = (clamp(self.left_x), clamp(self.left_y));
        let (right_x, right_y) = (clamp(self.right_x), clamp(self.right_y));

        let mut builder = self.cuda_stream.launch_builder(&self.cuda_fn);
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

        let a = self.pool.download(&out_a);
        self.pool.keep(out_a);
        if let Some(buf) = in_a_buf {
            self.pool.keep(buf);
        }
        // crop only touches alpha, so y, u and v never leave the CPU
        return Some(self.pool.seal(
            f.width,
            f.height,
            Plane::Host(f.y),
            Plane::Host(f.u),
            Plane::Host(f.v),
            Some(a),
        ));
    }
}

impl BlankNode for Crop {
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
        let t0 = Instant::now();
        self.input_us = 0;
        if !self.primed {
            // the first call has nothing waiting, so it pays for a full frame
            self.ready = self.launch().map(|g| self.pool.finish(g));
            self.on_gpu = self.launch();
            self.primed = true;
        }
        let out = self.ready.take(); // 1. hand out the frame that is already here
        if out.is_some() {
            self.ready = self.on_gpu.take().map(|g| self.pool.finish(g)); // 2. collect the next one
            self.on_gpu = self.launch(); // 3. send the one after that to the GPU
            self.time.1 += 1;
        }
        self.time.0 += (t0.elapsed().as_micros() as u64).saturating_sub(self.input_us);
        return out;
    }
    fn time(&self) -> Timings {
        return self.time.clone();
    }
    fn previous_nodes(&self) -> Vec<&Node> {
        return vec![&*self.input];
    }
}

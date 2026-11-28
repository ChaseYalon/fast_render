use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::Arc,
    time::Instant,
};

use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use ffmpeg_next::Rational;

use crate::cost_weights;
use crate::nodes::{BlankNode, Frame, GpuFrame, HashOutput, Node, PinnedPool, node::Timings};

#[derive(Clone, Copy, Hash)]
pub enum WipeDirection {
    LeftToRight,
    RightToLeft,
}

#[derive(Clone, Copy, Hash)]
pub enum TransitionKind {
    Crossfade,
    Wipe(WipeDirection),
    DipToBlack,
}

pub struct Transition {
    pub(crate) a: Box<Node>,
    pub(crate) b: Box<Node>,
    pub(crate) kind: TransitionKind,
    pub(crate) seconds: usize,
    cuda_fn: CudaFunction,
    stream: Arc<CudaStream>,
    hash: HashOutput,
    // (frames of `a` before the blend starts, frames blended), from the inputs' frame counts
    window: Option<(u64, u64)>,
    a_index: u64,
    a_done: bool,
    ready: Option<Frame>,
    on_gpu: Option<GpuFrame>,
    pipeline_primed: bool,
    pool: PinnedPool,
    time: Timings,
    input_us: u64,
}

impl Transition {
    pub fn new(
        a: Node,
        b: Node,
        kind: TransitionKind,
        seconds: usize,
        cuda_fn: CudaFunction,
        stream: Arc<CudaStream>,
    ) -> Transition {
        return Transition {
            a: Box::new(a),
            b: Box::new(b),
            kind,
            seconds,
            cuda_fn,
            pool: PinnedPool::new(stream.clone()),
            stream,
            ready: None,
            on_gpu: None,
            pipeline_primed: false,
            hash: 0,
            window: None,
            a_index: 0,
            a_done: false,
            time: Timings(0, 0),
            input_us: 0,
        };
    }

    fn pull(&mut self, from_b: bool) -> Option<Frame> {
        let t1 = Instant::now();
        let f = if from_b {
            self.b.next_frame()
        } else {
            self.a.next_frame()
        };
        self.input_us += t1.elapsed().as_micros() as u64;
        return f;
    }

    /// Queues the upload of both frames, the blend kernel and the download of the result.
    fn blend(&mut self, a: Frame, b: Frame, progress: f32) -> GpuFrame {
        assert!(
            a.width == b.width && a.height == b.height,
            "transition inputs must be the same size"
        );
        let len = a.y.len();
        let s = &self.stream;
        // repeat_n has an exact length, so collecting into an Arc allocates once
        let a_alpha =
            a.a.unwrap_or_else(|| std::iter::repeat_n(255, len).collect());
        let b_alpha =
            b.a.unwrap_or_else(|| std::iter::repeat_n(255, len).collect());

        let y_a = self.pool.upload(&a.y);
        let u_a = self.pool.upload(&a.u);
        let v_a = self.pool.upload(&a.v);
        let a_a = self.pool.upload(&a_alpha);
        let y_b = self.pool.upload(&b.y);
        let u_b = self.pool.upload(&b.u);
        let v_b = self.pool.upload(&b.v);
        let a_b = self.pool.upload(&b_alpha);

        let mut out_y = s.alloc_zeros::<u8>(len).unwrap();
        let mut out_u = s.alloc_zeros::<u8>(a.u.len()).unwrap();
        let mut out_v = s.alloc_zeros::<u8>(a.v.len()).unwrap();
        let mut out_a = s.alloc_zeros::<u8>(len).unwrap();

        let num_pairs = (len / 2) as i32;
        let width = a.width as i32;
        let (kind, reverse) = match self.kind {
            TransitionKind::Crossfade => (0i32, 0i32),
            TransitionKind::Wipe(WipeDirection::LeftToRight) => (1, 0),
            TransitionKind::Wipe(WipeDirection::RightToLeft) => (1, 1),
            TransitionKind::DipToBlack => (2, 0),
        };

        let mut builder = s.launch_builder(&self.cuda_fn);
        builder
            .arg(&y_a)
            .arg(&u_a)
            .arg(&v_a)
            .arg(&a_a)
            .arg(&y_b)
            .arg(&u_b)
            .arg(&v_b)
            .arg(&a_b)
            .arg(&mut out_y)
            .arg(&mut out_u)
            .arg(&mut out_v)
            .arg(&mut out_a)
            .arg(&num_pairs)
            .arg(&width)
            .arg(&kind)
            .arg(&reverse)
            .arg(&progress);
        unsafe { builder.launch(LaunchConfig::for_num_elems(num_pairs as u32)) }.unwrap();

        let y = self.pool.download(&out_y);
        let u = self.pool.download(&out_u);
        let v = self.pool.download(&out_v);
        let alpha = self.pool.download(&out_a);
        for buf in [
            y_a, u_a, v_a, a_a, y_b, u_b, v_b, a_b, out_y, out_u, out_v, out_a,
        ] {
            self.pool.keep(buf);
        }
        return self.pool.seal(a.width, a.height, y, u, v, Some(alpha));
    }

    /// Plays `a` until the overlap, then blends `a` with `b` frame by frame, then plays the rest of `b`.
    fn launch(&mut self) -> Option<GpuFrame> {
        if self.window.is_none() {
            let fps = self.fps();
            let overlap = self.seconds as u64 * fps.numerator() as u64 / fps.denominator() as u64;
            let a_len = self.a.frame_count();
            let blended = overlap.min(a_len);
            self.window = Some((a_len - blended, blended));
        }
        let (start, blended) = self.window.unwrap();
        if !self.a_done {
            if let Some(a_frame) = self.pull(false) {
                self.a_index += 1;
                if self.a_index <= start {
                    return Some(GpuFrame::from_host(a_frame));
                }
                return Some(match self.pull(true) {
                    Some(b_frame) => {
                        // only blended frames cost anything, so they're the frames time() counts
                        self.time.1 += 1;
                        // min: `a` can run a frame past its estimated length
                        let progress =
                            ((self.a_index - start) as f32 / (blended + 1) as f32).min(1.0);
                        self.blend(a_frame, b_frame, progress)
                    }
                    // `b` ended inside the overlap, so the rest of `a` plays unblended
                    None => GpuFrame::from_host(a_frame),
                });
            }
            self.a_done = true;
        }
        return self.pull(true).map(GpuFrame::from_host);
    }
}

impl Transition {
    /// Shape of the cost: kernel_cost = Σ weight_i * feature_i (here a constant).
    /// Note: for Transition, cost and time() are per *blended* frame (seconds * fps of them);
    /// the frames outside the overlap pass straight through and cost ~0.
    pub fn cost_features(&self) -> Vec<f32> {
        return vec![1.0];
    }
}

impl BlankNode for Transition {
    fn fps(&mut self) -> Rational {
        let fps = self.a.fps();
        assert_eq!(
            fps,
            self.b.fps(),
            "transition inputs must have the same fps"
        );
        return fps;
    }
    fn frame_count(&mut self) -> u64 {
        let fps = self.fps();
        let overlap = self.seconds as u64 * fps.numerator() as u64 / fps.denominator() as u64;
        let (a, b) = (self.a.frame_count(), self.b.frame_count());
        return a + b - overlap.min(a).min(b);
    }
    fn get_hash(&self) -> HashOutput {
        return self.hash;
    }
    fn node_hash(&mut self) {
        self.a.node_hash();
        self.b.node_hash();
        let mut h = DefaultHasher::new();
        self.a.get_hash().hash(&mut h);
        self.b.get_hash().hash(&mut h);
        self.kind.hash(&mut h);
        self.seconds.hash(&mut h);
        self.cuda_fn.const_size_bytes().unwrap().hash(&mut h);
        self.hash = h.finish();
    }
    fn reset(&mut self) {
        self.a.reset();
        self.b.reset();
        self.window = None;
        self.a_index = 0;
        self.a_done = false;
        self.ready = None;
        self.on_gpu = None;
        self.pipeline_primed = false;
    }
    fn next_frame(&mut self) -> Option<Frame> {
        let t0 = Instant::now();
        self.input_us = 0;
        if !self.pipeline_primed {
            self.ready = self.launch().map(|g| self.pool.finish(g));
            self.on_gpu = self.launch();
            self.pipeline_primed = true;
        }
        let out = self.ready.take(); // 1. hand out the frame that is already here
        if out.is_some() {
            self.ready = self.on_gpu.take().map(|g| self.pool.finish(g)); // 2. collect the next one
            self.on_gpu = self.launch(); // 3. send the one after that to the GPU
        }
        self.time.0 += (t0.elapsed().as_micros() as u64).saturating_sub(self.input_us);
        return out;
    }
    fn time(&self) -> Timings {
        return self.time.clone();
    }
    fn cost(&self, megapixel_count: f32) -> f32 {
        return megapixel_count * cost_weights::eval("transition", &self.cost_features());
    }
    fn fixed_cost(&self) -> f32 {
        return cost_weights::fixed("transition", self.cost_features().len());
    }
}

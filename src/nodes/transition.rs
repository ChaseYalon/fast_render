use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::Arc,
    time::Instant,
};

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use ffmpeg_next::Rational;

use crate::nodes::{
    BlankNode, Frame, GpuFrame, HashOutput, Node, PinnedPool, Processor, node::Timings,
};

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
    opaque: Option<CudaSlice<u8>>,
    pool: PinnedPool,
    output_on: Processor,
    time: Timings,
}

impl Transition {
    pub fn new(
        a: Node,
        b: Node,
        kind: TransitionKind,
        seconds: usize,
        cuda_fn: CudaFunction,
        stream: Arc<CudaStream>,
        output_on: Processor,
    ) -> Transition {
        return Transition {
            a: Box::new(a),
            b: Box::new(b),
            kind,
            seconds,
            cuda_fn,
            pool: PinnedPool::new(stream.clone()),
            stream,
            opaque: None,
            output_on,
            hash: 0,
            window: None,
            a_index: 0,
            a_done: false,
            time: Timings(0, 0),
        };
    }

    fn blend(&mut self, a: Frame, b: Frame, progress: f32) -> GpuFrame {
        let a = self.pool.to_gpu(a);
        let b = self.pool.to_gpu(b);
        assert!(
            a.width == b.width && a.height == b.height,
            "transition inputs must be the same size"
        );
        let len = a.y.len();
        let s = &self.stream;
        if self.opaque.as_ref().is_none_or(|o| o.len() != len) {
            self.opaque = Some(s.clone_htod(&vec![255u8; len]).unwrap());
        }
        let opaque = self.opaque.as_ref().unwrap();
        let a_alpha = a.a.as_deref().unwrap_or(opaque);
        let b_alpha = b.a.as_deref().unwrap_or(opaque);

        let mut out_y = unsafe { s.alloc::<u8>(len) }.unwrap();
        let mut out_u = unsafe { s.alloc::<u8>(a.u.len()) }.unwrap();
        let mut out_v = unsafe { s.alloc::<u8>(a.v.len()) }.unwrap();
        let mut out_a = unsafe { s.alloc::<u8>(len) }.unwrap();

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
            .arg(&*a.y)
            .arg(&*a.u)
            .arg(&*a.v)
            .arg(a_alpha)
            .arg(&*b.y)
            .arg(&*b.u)
            .arg(&*b.v)
            .arg(b_alpha)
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

        return GpuFrame {
            width: a.width,
            height: a.height,
            y: Arc::new(out_y),
            u: Arc::new(out_u),
            v: Arc::new(out_v),
            a: Some(Arc::new(out_a)),
        };
    }

    fn pick(&mut self) -> Option<Frame> {
        if self.window.is_none() {
            let fps = self.fps();
            let overlap = self.seconds as u64 * fps.numerator() as u64 / fps.denominator() as u64;
            let a_len = self.a.frame_count();
            let blended = overlap.min(a_len);
            self.window = Some((a_len - blended, blended));
        }
        let (start, blended) = self.window.unwrap();
        if !self.a_done {
            if let Some(a_frame) = self.a.next_frame() {
                self.a_index += 1;
                if self.a_index <= start {
                    return Some(a_frame);
                }
                return Some(match self.b.next_frame() {
                    Some(b_frame) => {
                        let t0 = Instant::now();
                        let progress =
                            ((self.a_index - start) as f32 / (blended + 1) as f32).min(1.0);
                        let out = self.blend(a_frame, b_frame, progress);
                        self.time.0 += t0.elapsed().as_micros() as u64;
                        self.time.1 += 1;
                        Frame::Gpu(out)
                    }
                    None => a_frame,
                });
            }
            self.a_done = true;
        }
        return self.b.next_frame();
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
    }
    fn next_frame(&mut self) -> Option<Frame> {
        let f = self.pick()?;
        return Some(self.pool.to(f, self.output_on));
    }
    fn time(&self) -> Timings {
        return self.time.clone();
    }
    fn previous_nodes(&self) -> Vec<&Node> {
        return vec![&*self.a, &*self.b];
    }
}

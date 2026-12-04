use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::Arc,
    time::Instant,
};

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

use crate::nodes::{
    BlankNode, Frame, GpuFrame, HashOutput, Node, PinnedPool, Processor, node::Timings,
};

pub struct Pancake {
    pub(crate) bottom: Box<Node>,
    pub(crate) top: Box<Node>,
    hash: HashOutput,
    cuda_fn: CudaFunction,
    stream: Arc<CudaStream>,
    opaque: Option<CudaSlice<u8>>,
    pool: PinnedPool,
    output_on: Processor,
    time: Timings,
}

impl Pancake {
    pub fn new(
        bottom: Node,
        top: Node,
        cuda_fn: CudaFunction,
        stream: Arc<CudaStream>,
        output_on: Processor,
    ) -> Pancake {
        return Pancake {
            bottom: Box::new(bottom),
            top: Box::new(top),
            hash: 0,
            cuda_fn,
            pool: PinnedPool::new(stream.clone()),
            stream,
            opaque: None,
            output_on,
            time: Timings(0, 0),
        };
    }
}
/// An all-255 alpha plane of `len` bytes, standing in for inputs without alpha; `cache` keeps it.
pub(crate) fn opaque_plane<'a>(
    s: &Arc<CudaStream>,
    cache: &'a mut Option<CudaSlice<u8>>,
    len: usize,
) -> &'a CudaSlice<u8> {
    if cache.as_ref().is_none_or(|o| o.len() != len) {
        *cache = Some(s.clone_htod(&vec![255u8; len]).unwrap());
    }
    return cache.as_ref().unwrap();
}

pub(crate) fn pancake(
    s: &Arc<CudaStream>,
    cuda_fn: &CudaFunction,
    opaque: &CudaSlice<u8>,
    bot: &GpuFrame,
    top: &GpuFrame,
) -> GpuFrame {
    assert!(
        bot.width == top.width && bot.height == top.height,
        "pancake inputs must be the same size"
    );
    let len = bot.y.len();
    let a_bot = bot.a.as_deref().unwrap_or(opaque);
    let a_top = top.a.as_deref().unwrap_or(opaque);

    let mut out_y = unsafe { s.alloc::<u8>(len) }.unwrap();
    let mut out_u = unsafe { s.alloc::<u8>(bot.u.len()) }.unwrap();
    let mut out_v = unsafe { s.alloc::<u8>(bot.v.len()) }.unwrap();
    let mut out_a = unsafe { s.alloc::<u8>(len) }.unwrap();

    let num_pairs = (len / 2) as i32;

    let mut builder = s.launch_builder(cuda_fn);
    builder
        .arg(&*bot.y)
        .arg(&*bot.u)
        .arg(&*bot.v)
        .arg(a_bot)
        .arg(&*top.y)
        .arg(&*top.u)
        .arg(&*top.v)
        .arg(a_top)
        .arg(&mut out_y)
        .arg(&mut out_u)
        .arg(&mut out_v)
        .arg(&mut out_a)
        .arg(&num_pairs);
    unsafe { builder.launch(LaunchConfig::for_num_elems(num_pairs as u32)) }.unwrap();

    return GpuFrame {
        width: bot.width,
        height: bot.height,
        y: Arc::new(out_y),
        u: Arc::new(out_u),
        v: Arc::new(out_v),
        a: Some(Arc::new(out_a)),
    };
}

impl BlankNode for Pancake {
    fn reset(&mut self) {
        self.top.reset();
        self.bottom.reset();
    }
    fn fps(&mut self) -> ffmpeg_next::Rational {
        let fps = self.bottom.fps();
        assert_eq!(fps, self.top.fps(), "pancake inputs must have the same fps");
        return fps;
    }
    fn frame_count(&mut self) -> u64 {
        return self.bottom.frame_count().max(self.top.frame_count());
    }
    fn get_hash(&self) -> HashOutput {
        return self.hash;
    }
    fn node_hash(&mut self) {
        self.bottom.node_hash();
        self.top.node_hash();
        let mut h = DefaultHasher::new();
        self.bottom.get_hash().hash(&mut h);
        self.top.get_hash().hash(&mut h);
        self.cuda_fn.const_size_bytes().unwrap().hash(&mut h);
        self.hash = h.finish();
    }
    fn next_frame(&mut self) -> Option<Frame> {
        let (bot, top) = match (self.bottom.next_frame(), self.top.next_frame()) {
            (Some(b), Some(t)) => (b, t),
            (Some(only), None) | (None, Some(only)) => {
                return Some(self.pool.to(only, self.output_on));
            }
            (None, None) => return None,
        };
        let t0 = Instant::now();
        let bot = self.pool.to_gpu(bot);
        let top = self.pool.to_gpu(top);
        let opaque = opaque_plane(&self.stream, &mut self.opaque, bot.y.len());
        let out = pancake(&self.stream, &self.cuda_fn, opaque, &bot, &top);
        self.time.0 += t0.elapsed().as_micros() as u64;
        self.time.1 += 1;
        return Some(self.pool.to(Frame::Gpu(out), self.output_on));
    }
    fn time(&self) -> Timings {
        return self.time.clone();
    }
    fn previous_nodes(&self) -> Vec<&Node> {
        return vec![&*self.bottom, &*self.top];
    }
}

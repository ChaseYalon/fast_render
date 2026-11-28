use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::Arc,
    time::Instant,
};

use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};

use crate::cost_weights;
use crate::nodes::{BlankNode, Frame, GpuFrame, HashOutput, Node, PinnedPool, node::Timings};

pub struct Pancake {
    pub(crate) bottom: Box<Node>,
    pub(crate) top: Box<Node>,
    hash: HashOutput,
    cuda_fn: CudaFunction,
    stream: Arc<CudaStream>,
    ready: Option<Frame>,
    on_gpu: Option<GpuFrame>,
    primed: bool,
    pool: PinnedPool,
    time: Timings,
    input_us: u64,
}

impl Pancake {
    pub fn new(bottom: Node, top: Node, cuda_fn: CudaFunction, stream: Arc<CudaStream>) -> Pancake {
        return Pancake {
            bottom: Box::new(bottom),
            top: Box::new(top),
            hash: 0,
            cuda_fn,
            pool: PinnedPool::new(stream.clone()),
            stream,
            ready: None,
            on_gpu: None,
            primed: false,
            time: Timings(0, 0),
            input_us: 0,
        };
    }
}
impl Pancake {
    /// Shape of the cost: kernel_cost = Σ weight_i * feature_i (here a constant).
    /// Cost is per composited frame (min of the inputs' frame counts); pass-through frames cost ~0.
    pub fn cost_features(&self) -> Vec<f32> {
        return vec![1.0];
    }
}

impl BlankNode for Pancake {
    fn reset(&mut self) {
        self.top.reset();
        self.bottom.reset();
        self.ready = None;
        self.on_gpu = None;
        self.primed = false;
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
        let t0 = Instant::now();
        self.input_us = 0;
        if !self.primed {
            self.ready = self.launch().map(|g| self.pool.finish(g));
            self.on_gpu = self.launch();
            self.primed = true;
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
        return megapixel_count * cost_weights::eval("pancake", &self.cost_features());
    }
    fn fixed_cost(&self) -> f32 {
        return cost_weights::fixed("pancake", self.cost_features().len());
    }
}

impl Pancake {
    fn launch(&mut self) -> Option<GpuFrame> {
        // when one input runs out, the other plays on by itself
        let t1 = Instant::now();
        let inputs = (self.bottom.next_frame(), self.top.next_frame());
        self.input_us += t1.elapsed().as_micros() as u64;
        let (bot, top) = match inputs {
            (Some(b), Some(t)) => (b, t),
            (Some(only), None) | (None, Some(only)) => return Some(GpuFrame::from_host(only)),
            (None, None) => return None,
        };
        // only composited frames cost anything, so they're the frames time() counts
        self.time.1 += 1;
        assert!(
            bot.width == top.width && bot.height == top.height,
            "pancake inputs must be the same size"
        );
        let len = bot.y.len();
        let s = &self.stream;

        let bot_a = bot
            .a
            .unwrap_or_else(|| std::iter::repeat_n(255, len).collect());
        let top_a = top
            .a
            .unwrap_or_else(|| std::iter::repeat_n(255, len).collect());

        let y_bot = self.pool.upload(&bot.y);
        let u_bot = self.pool.upload(&bot.u);
        let v_bot = self.pool.upload(&bot.v);
        let a_bot = self.pool.upload(&bot_a);
        let y_top = self.pool.upload(&top.y);
        let u_top = self.pool.upload(&top.u);
        let v_top = self.pool.upload(&top.v);
        let a_top = self.pool.upload(&top_a);

        let mut out_y = s.alloc_zeros::<u8>(len).unwrap();
        let mut out_u = s.alloc_zeros::<u8>(bot.u.len()).unwrap();
        let mut out_v = s.alloc_zeros::<u8>(bot.v.len()).unwrap();
        let mut out_a = s.alloc_zeros::<u8>(len).unwrap();

        let num_pairs = (len / 2) as i32;

        let mut builder = s.launch_builder(&self.cuda_fn);
        builder
            .arg(&y_bot)
            .arg(&u_bot)
            .arg(&v_bot)
            .arg(&a_bot)
            .arg(&y_top)
            .arg(&u_top)
            .arg(&v_top)
            .arg(&a_top)
            .arg(&mut out_y)
            .arg(&mut out_u)
            .arg(&mut out_v)
            .arg(&mut out_a)
            .arg(&num_pairs);
        unsafe { builder.launch(LaunchConfig::for_num_elems(num_pairs as u32)) }.unwrap();

        let y = self.pool.download(&out_y);
        let u = self.pool.download(&out_u);
        let v = self.pool.download(&out_v);
        let a = self.pool.download(&out_a);
        for buf in [
            y_bot, u_bot, v_bot, a_bot, y_top, u_top, v_top, a_top, out_y, out_u, out_v, out_a,
        ] {
            self.pool.keep(buf);
        }
        return Some(self.pool.seal(bot.width, bot.height, y, u, v, Some(a)));
    }
}

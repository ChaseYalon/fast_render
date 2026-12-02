use std::{hash::DefaultHasher, sync::Arc, time::Instant};

use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};

use crate::nodes::{
    BlankNode, Frame, GpuFrame, HashOutput, Node, PinnedPool, Processor, node::Timings,
};
use std::hash::{Hash, Hasher};
#[derive(Clone, Copy)]
pub struct TransformConfig {
    pub trans_x: f32,
    pub trans_y: f32,
    pub rot_x: f32,
    pub rot_y: f32,
    pub deg_of_rot: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub scale_factor: f32,
}
impl Hash for TransformConfig {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.trans_x.to_bits().hash(state);
        self.trans_y.to_bits().hash(state);
        self.rot_x.to_bits().hash(state);
        self.rot_y.to_bits().hash(state);
        self.deg_of_rot.to_bits().hash(state);
        self.scale_x.to_bits().hash(state);
        self.scale_y.to_bits().hash(state);
        self.scale_factor.to_bits().hash(state);
    }
}
impl TransformConfig {
    /// Where output pixel (x, y) comes from in the source (same math as inverse_map in the kernel).
    pub fn inverse_map(&self, x: f32, y: f32) -> (f32, f32) {
        let (sin_t, cos_t) = self.deg_of_rot.to_radians().sin_cos();
        let x = self.scale_x + (x - self.scale_x) / self.scale_factor;
        let y = self.scale_y + (y - self.scale_y) / self.scale_factor;
        let (dx, dy) = (x - self.rot_x, y - self.rot_y);
        return (
            self.rot_x + cos_t * dx + sin_t * dy - self.trans_x,
            self.rot_y - sin_t * dx + cos_t * dy - self.trans_y,
        );
    }

    /// Fraction of a w x h output that maps inside the source (same math as the kernel),
    /// sampled on a 64x36 grid.
    pub fn coverage(&self, w: f32, h: f32) -> f32 {
        let (gx, gy) = (64, 36);
        let mut inside = 0;
        for i in 0..gx {
            for j in 0..gy {
                let x = (i as f32 + 0.5) * w / gx as f32;
                let y = (j as f32 + 0.5) * h / gy as f32;
                let (sx, sy) = self.inverse_map(x, y);
                if sx >= 0.0 && sy >= 0.0 && sx <= w - 1.0 && sy <= h - 1.0 {
                    inside += 1;
                }
            }
        }
        return inside as f32 / (gx * gy) as f32;
    }
}
pub struct Transform {
    pub(crate) input: Box<Node>,
    cuda_fn: CudaFunction,
    cuda_stream: Arc<CudaStream>,
    hash: HashOutput,
    pub(crate) config: TransformConfig,
    pool: PinnedPool,
    output_on: Processor,
    time: Timings,
}

impl Transform {
    pub fn new(
        input: Node,
        config: TransformConfig,
        cuda_fn: CudaFunction,
        cuda_stream: Arc<CudaStream>,
        output_on: Processor,
    ) -> Transform {
        assert!(config.scale_factor != 0.0, "scale_factor can't be 0");
        return Transform {
            input: Box::new(input),
            cuda_fn,
            pool: PinnedPool::new(cuda_stream.clone()),
            cuda_stream,
            hash: 0,
            config,
            output_on,
            time: Timings(0, 0),
        };
    }
}

impl BlankNode for Transform {
    fn reset(&mut self) {
        self.input.reset();
    }
    fn get_hash(&self) -> HashOutput {
        return self.hash;
    }
    fn node_hash(&mut self) {
        self.input.node_hash();
        let mut h = DefaultHasher::new();
        self.config.hash(&mut h);
        self.input.get_hash().hash(&mut h);
        self.cuda_fn.const_size_bytes().unwrap().hash(&mut h);
        self.hash = h.finish();
    }
    fn fps(&mut self) -> ffmpeg_next::Rational {
        return self.input.fps();
    }
    fn frame_count(&mut self) -> u64 {
        return self.input.frame_count();
    }
    fn next_frame(&mut self) -> Option<Frame> {
        let f = self.input.next_frame()?;
        let t0 = Instant::now();
        let f = self.pool.to_gpu(f);
        let s = &self.cuda_stream;

        let in_a = f.a.as_deref().unwrap_or(&f.y);
        let has_alpha = f.a.is_some() as i32;

        let mut out_y = s.alloc_zeros::<u8>(f.y.len()).unwrap();
        let mut out_u = s.alloc_zeros::<u8>(f.u.len()).unwrap();
        let mut out_v = s.alloc_zeros::<u8>(f.v.len()).unwrap();
        let mut out_a = s.alloc_zeros::<u8>(f.y.len()).unwrap();

        let width = f.width as i32;
        let height = f.height as i32;
        let c = &self.config;

        let mut builder = s.launch_builder(&self.cuda_fn);
        builder
            .arg(&*f.y)
            .arg(&*f.u)
            .arg(&*f.v)
            .arg(in_a)
            .arg(&mut out_y)
            .arg(&mut out_u)
            .arg(&mut out_v)
            .arg(&mut out_a)
            .arg(&width)
            .arg(&height)
            .arg(&has_alpha)
            .arg(&c.trans_x)
            .arg(&c.trans_y)
            .arg(&c.rot_x)
            .arg(&c.rot_y)
            .arg(&c.deg_of_rot)
            .arg(&c.scale_x)
            .arg(&c.scale_y)
            .arg(&c.scale_factor);

        let cfg = LaunchConfig {
            grid_dim: ((f.width / 2 + 15) / 16, (f.height + 15) / 16, 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        unsafe { builder.launch(cfg) }.unwrap();

        let out = GpuFrame {
            width: f.width,
            height: f.height,
            y: Arc::new(out_y),
            u: Arc::new(out_u),
            v: Arc::new(out_v),
            a: Some(Arc::new(out_a)),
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

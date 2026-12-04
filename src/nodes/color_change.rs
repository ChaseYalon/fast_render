use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::Arc,
    time::Instant,
};

use crate::nodes::{
    BlankNode, Frame, GpuFrame, HashOutput, Node, PinnedPool, Processor, node::Timings,
};
use cudarc::driver::PushKernelArg;
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig};
use ffmpeg_next::Rational;
pub struct ColorChange {
    pub(crate) input: Box<Node>,
    cuda_fn: CudaFunction,
    cuda_stream: Arc<CudaStream>,
    hash: HashOutput,
    frame_number: usize,
    pub(crate) strength: f32,
    pool: PinnedPool,
    output_on: Processor,
    time: Timings,
}

impl ColorChange {
    pub fn new(
        input: Node,
        strength: f32,
        cuda_fn: CudaFunction,
        cuda_stream: Arc<CudaStream>,
        output_on: Processor,
    ) -> ColorChange {
        return ColorChange {
            input: Box::new(input),
            cuda_fn,
            hash: 0,
            frame_number: 0,
            pool: PinnedPool::new(cuda_stream.clone()),
            cuda_stream,
            strength,
            output_on,
            time: Timings(0, 0),
        };
    }

}

pub(crate) fn color_change(
    stream: &Arc<CudaStream>,
    cuda_fn: &CudaFunction,
    strength: f32,
    f: &GpuFrame,
) -> GpuFrame {
    let run_plane = |plane: &CudaSlice<u8>, is_chroma: bool| {
        let n = plane.len();
        let mut out = unsafe { stream.alloc::<u8>(n) }.unwrap();
        let n_i = n as i32;
        let chroma_flag = is_chroma as i32;
        let mut builder = stream.launch_builder(cuda_fn);
        builder
            .arg(plane)
            .arg(&strength)
            .arg(&n_i)
            .arg(&mut out)
            .arg(&chroma_flag);
        unsafe { builder.launch(LaunchConfig::for_num_elems(n as u32)) }.unwrap();
        Arc::new(out)
    };
    return GpuFrame {
        width: f.width,
        height: f.height,
        y: run_plane(&f.y, false),
        u: run_plane(&f.u, true),
        v: run_plane(&f.v, true),
        a: f.a.clone(),
    };
}
impl BlankNode for ColorChange {
    fn fps(&mut self) -> Rational {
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
        self.cuda_fn.const_size_bytes().unwrap().hash(&mut h);
        self.strength.to_bits().hash(&mut h);
        self.hash = h.finish();
    }
    fn reset(&mut self) {
        self.input.reset();
        self.frame_number = 0;
    }
    fn next_frame(&mut self) -> Option<Frame> {
        let f = self.input.next_frame()?;
        let t0 = Instant::now();
        let f = self.pool.to_gpu(f);
        let out = color_change(&self.cuda_stream, &self.cuda_fn, self.strength, &f);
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

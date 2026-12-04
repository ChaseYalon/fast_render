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

/// Scales the color of a clip: 0.0 is grayscale, 1.0 is unchanged, 2.0 doubles the color.
pub struct SaturationChange {
    pub(crate) input: Box<Node>,
    cuda_fn: CudaFunction,
    cuda_stream: Arc<CudaStream>,
    hash: HashOutput,
    pub(crate) factor: f32,
    pool: PinnedPool,
    output_on: Processor,
    time: Timings,
}

impl SaturationChange {
    pub fn new(
        input: Node,
        factor: f32,
        cuda_fn: CudaFunction,
        cuda_stream: Arc<CudaStream>,
        output_on: Processor,
    ) -> SaturationChange {
        assert!(factor >= 0.0, "saturation factor can't be negative");
        return SaturationChange {
            input: Box::new(input),
            cuda_fn,
            pool: PinnedPool::new(cuda_stream.clone()),
            cuda_stream,
            hash: 0,
            factor,
            output_on,
            time: Timings(0, 0),
        };
    }

}

pub(crate) fn saturation_change(
    stream: &Arc<CudaStream>,
    cuda_fn: &CudaFunction,
    factor: f32,
    f: &GpuFrame,
) -> GpuFrame {
    let run_plane = |plane: &CudaSlice<u8>| {
        let n = plane.len();
        let mut out = unsafe { stream.alloc::<u8>(n) }.unwrap();
        let n_i = n as i32;
        let mut builder = stream.launch_builder(cuda_fn);
        builder.arg(plane).arg(&factor).arg(&n_i).arg(&mut out);
        unsafe { builder.launch(LaunchConfig::for_num_elems(n as u32)) }.unwrap();
        Arc::new(out)
    };
    return GpuFrame {
        u: run_plane(&f.u),
        v: run_plane(&f.v),
        ..f.clone()
    };
}

impl BlankNode for SaturationChange {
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
        self.factor.to_bits().hash(&mut h);
        self.hash = h.finish();
    }
    fn reset(&mut self) {
        self.input.reset();
    }
    fn next_frame(&mut self) -> Option<Frame> {
        let f = self.input.next_frame()?;
        let t0 = Instant::now();
        let f = self.pool.to_gpu(f);
        let out = saturation_change(&self.cuda_stream, &self.cuda_fn, self.factor, &f);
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

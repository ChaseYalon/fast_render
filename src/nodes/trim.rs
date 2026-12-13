use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::CudaStream;

use crate::nodes::{BlankNode, Frame, HashOutput, Node, PinnedPool, Processor, node::Timings};

pub struct Trim {
    pub(crate) input: Box<Node>,
    pub(crate) start_time: usize, //seconds
    pub(crate) end_time: usize,   //seconds
    hash: HashOutput,
    pool: PinnedPool,
    output_on: Processor,
    time: Timings,
}

impl Trim {
    /// Keeps the frames from `start_time` (inclusive) to `end_time` (exclusive), in seconds.
    pub fn new(
        input: Node,
        start_time: usize,
        end_time: usize,
        stream: Arc<CudaStream>,
        output_on: Processor,
    ) -> Trim {
        assert!(start_time < end_time, "trim start must be before end");
        return Trim {
            input: Box::new(input),
            start_time,
            end_time,
            hash: 0,
            pool: PinnedPool::new(stream),
            output_on,
            time: Timings(0, 0),
        };
    }
}

impl BlankNode for Trim {
    fn node_hash(&mut self) {
        self.input.node_hash();
        let mut h = DefaultHasher::new();
        self.start_time.hash(&mut h);
        self.end_time.hash(&mut h);
        self.input.get_hash().hash(&mut h);
        self.hash = h.finish();
    }
    fn get_hash(&self) -> HashOutput {
        return self.hash;
    }
    fn fps(&mut self) -> ffmpeg_next::Rational {
        return self.input.fps();
    }
    fn frame_count(&mut self) -> u64 {
        let fps = self.fps();
        let at = |s: usize| (s as u64 * fps.numerator() as u64 / fps.denominator() as u64);
        return self
            .input
            .frame_count()
            .min(at(self.end_time))
            .saturating_sub(at(self.start_time));
    }
    fn frame(&mut self, k: u64) -> Frame {
        let fps = self.fps();
        let start = self.start_time as u64 * fps.numerator() as u64 / fps.denominator() as u64;
        let f = self.input.frame(k + start);
        let t0 = Instant::now();
        let out = self.pool.to(f, self.output_on);
        self.time.0 += t0.elapsed().as_micros() as u64;
        self.time.1 += 1;
        return out;
    }
    fn time(&self) -> Timings {
        return self.time.clone();
    }
    fn previous_nodes(&self) -> Vec<&Node> {
        return vec![&*self.input];
    }
}

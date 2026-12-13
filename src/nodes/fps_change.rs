use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::CudaStream;

use crate::nodes::{BlankNode, Frame, HashOutput, Node, PinnedPool, Processor, node::Timings};
use ffmpeg_next::Rational;

/// Changes the frame rate by repeating or dropping frames. The clip keeps its duration.
pub struct FpsChange {
    pub(crate) input: Box<Node>,
    pub(crate) target: Rational,
    hash: HashOutput,
    pool: PinnedPool,
    output_on: Processor,
    time: Timings,
}

impl FpsChange {
    pub fn new(
        input: Node,
        target: Rational,
        stream: Arc<CudaStream>,
        output_on: Processor,
    ) -> FpsChange {
        assert!(
            target.numerator() > 0 && target.denominator() > 0,
            "target fps must be positive"
        );
        return FpsChange {
            input: Box::new(input),
            target,
            hash: 0,
            pool: PinnedPool::new(stream),
            output_on,
            time: Timings(0, 0),
        };
    }
}

impl BlankNode for FpsChange {
    fn fps(&mut self) -> Rational {
        return self.target;
    }
    fn frame_count(&mut self) -> u64 {
        let src = self.input.fps();
        // output frame n exists while input frame floor(n * src / target) does
        let num = self.input.frame_count() as u128
            * self.target.numerator() as u128
            * src.denominator() as u128;
        let den = self.target.denominator() as u128 * src.numerator() as u128;
        return num.div_ceil(den) as u64;
    }
    fn get_hash(&self) -> HashOutput {
        return self.hash;
    }
    fn node_hash(&mut self) {
        self.input.node_hash();
        let mut h = DefaultHasher::new();
        self.input.get_hash().hash(&mut h);
        self.target.numerator().hash(&mut h);
        self.target.denominator().hash(&mut h);
        self.hash = h.finish();
    }
    fn frame(&mut self, k: u64) -> Frame {
        let src = self.input.fps();
        // output frame k happens at k / target seconds, which is input frame floor(k * src / target)
        let wanted = k as u128 * src.numerator() as u128 * self.target.denominator() as u128
            / (src.denominator() as u128 * self.target.numerator() as u128);
        let f = self.input.frame(wanted as u64);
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

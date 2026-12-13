use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::CudaStream;

use crate::nodes::{BlankNode, Frame, HashOutput, Node, PinnedPool, Processor, node::Timings};
use ffmpeg_next::Rational;

pub struct Concat {
    pub(crate) input_nodes: Vec<Node>,
    hash: HashOutput,
    pool: PinnedPool,
    output_on: Processor,
    time: Timings,
}
impl Concat {
    pub fn new(inputs: Vec<Node>, stream: Arc<CudaStream>, output_on: Processor) -> Concat {
        return Concat {
            input_nodes: inputs,
            hash: 0,
            pool: PinnedPool::new(stream),
            output_on,
            time: Timings(0, 0),
        };
    }
}
impl BlankNode for Concat {
    fn fps(&mut self) -> Rational {
        let first = self
            .input_nodes
            .first_mut()
            .expect("concat has no inputs")
            .fps();
        for n in self.input_nodes.iter_mut() {
            let other = n.fps();
            assert_eq!(first, other, "concat inputs must have the same fps");
        }
        return first;
    }
    fn frame_count(&mut self) -> u64 {
        return self.input_nodes.iter_mut().map(|n| n.frame_count()).sum();
    }
    fn frame(&mut self, k: u64) -> Frame {
        let mut k = k;
        let mut i = 0;
        loop {
            let len = self.input_nodes[i].frame_count();
            if k < len {
                break;
            }
            k -= len;
            i += 1;
        }
        let f = self.input_nodes[i].frame(k);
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
        return self.input_nodes.iter().collect();
    }
    fn node_hash(&mut self) {
        let mut h = DefaultHasher::new();
        for n in self.input_nodes.iter_mut() {
            n.node_hash();
            n.get_hash().hash(&mut h);
        }
        self.input_nodes.len().hash(&mut h);
        self.hash = h.finish();
    }
    fn get_hash(&self) -> HashOutput {
        return self.hash;
    }
}

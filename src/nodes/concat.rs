use std::hash::{DefaultHasher, Hash, Hasher};
use std::time::Instant;

use crate::cost_weights;
use crate::nodes::{BlankNode, Frame, HashOutput, Node, node::Timings};
use ffmpeg_next::Rational;

pub struct Concat {
    pub(crate) input_nodes: Vec<Node>,
    hash: HashOutput,
    current: usize,
    time: Timings,
}
impl Concat {
    pub fn new(inputs: Vec<Node>) -> Concat {
        return Concat {
            input_nodes: inputs,
            hash: 0,
            current: 0,
            time: Timings(0, 0),
        };
    }
}
impl Concat {
    /// Shape of the cost: kernel_cost = Σ weight_i * feature_i (here a constant).
    pub fn cost_features(&self) -> Vec<f32> {
        return vec![1.0];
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
    fn next_frame(&mut self) -> Option<Frame> {
        let t0 = Instant::now();
        let mut input_us = 0;
        let mut out = None;
        while self.current < self.input_nodes.len() {
            let t1 = Instant::now();
            let f = self.input_nodes[self.current].next_frame();
            input_us += t1.elapsed().as_micros() as u64;
            if f.is_some() {
                out = f;
                break;
            }
            self.current += 1;
        }
        self.time.0 += (t0.elapsed().as_micros() as u64).saturating_sub(input_us);
        self.time.1 += out.is_some() as u32;
        return out;
    }
    fn time(&self) -> Timings {
        return self.time.clone();
    }
    fn cost(&self, megapixel_count: f32) -> f32 {
        return megapixel_count * cost_weights::eval("concat", &self.cost_features());
    }
    fn fixed_cost(&self) -> f32 {
        return cost_weights::fixed("concat", self.cost_features().len());
    }
    fn reset(&mut self) {
        self.current = 0;
        for n in self.input_nodes.iter_mut() {
            n.reset();
        }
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

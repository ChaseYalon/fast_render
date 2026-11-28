use std::hash::{DefaultHasher, Hash, Hasher};
use std::time::Instant;

use crate::cost_weights;
use crate::nodes::{BlankNode, Frame, HashOutput, Node, node::Timings};

pub struct Trim {
    pub(crate) input: Box<Node>,
    pub(crate) start_time: usize, //seconds
    pub(crate) end_time: usize,   //seconds
    hash: HashOutput,
    frame_at: usize,
    time: Timings,
}

impl Trim {
    /// Keeps the frames from `start_time` (inclusive) to `end_time` (exclusive), in seconds.
    pub fn new(input: Node, start_time: usize, end_time: usize) -> Trim {
        assert!(start_time < end_time, "trim start must be before end");
        return Trim {
            input: Box::new(input),
            start_time,
            end_time,
            hash: 0,
            frame_at: 0,
            time: Timings(0, 0),
        };
    }
}

impl Trim {
    /// Shape of the cost: kernel_cost = Σ weight_i * feature_i (here a constant).
    pub fn cost_features(&self) -> Vec<f32> {
        return vec![1.0];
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
    fn reset(&mut self) {
        self.input.reset();
        self.frame_at = 0;
    }
    fn next_frame(&mut self) -> Option<Frame> {
        let t0 = Instant::now();
        let mut input_us = 0;
        let start_target_frame =
            self.start_time * self.fps().numerator() as usize / self.fps().denominator() as usize;
        let end_target_frame =
            self.end_time * self.fps().numerator() as usize / self.fps().denominator() as usize;
        // end is exclusive: the frame at end_time is not included
        if self.frame_at >= end_target_frame {
            return None;
        }
        let t1 = Instant::now();
        while self.frame_at < start_target_frame {
            self.frame_at += 1;
            self.input.next_frame();
        }
        self.frame_at += 1;
        // if the input ends before end_time, this is None and the trim ends with it
        let f = self.input.next_frame();
        input_us += t1.elapsed().as_micros() as u64;
        self.time.0 += (t0.elapsed().as_micros() as u64).saturating_sub(input_us);
        self.time.1 += f.is_some() as u32;
        return f;
    }
    fn time(&self) -> Timings {
        return self.time.clone();
    }
    fn cost(&self, megapixel_count: f32) -> f32 {
        return megapixel_count * cost_weights::eval("trim", &self.cost_features());
    }
    fn fixed_cost(&self) -> f32 {
        return cost_weights::fixed("trim", self.cost_features().len());
    }
}

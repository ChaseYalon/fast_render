use std::hash::{DefaultHasher, Hash, Hasher};
use std::time::Instant;

use crate::cost_weights;
use crate::nodes::{BlankNode, Frame, HashOutput, Node, node::Timings};
use ffmpeg_next::Rational;

/// Changes the frame rate by repeating or dropping frames. The clip keeps its duration.
pub struct FpsChange {
    pub(crate) input: Box<Node>,
    pub(crate) target: Rational,
    hash: HashOutput,
    // index of the next frame to produce
    out_index: u64,
    // number of input frames read so far
    in_read: u64,
    // the most recently read input frame
    current: Option<Frame>,
    time: Timings,
}

impl FpsChange {
    pub fn new(input: Node, target: Rational) -> FpsChange {
        assert!(
            target.numerator() > 0 && target.denominator() > 0,
            "target fps must be positive"
        );
        return FpsChange {
            input: Box::new(input),
            target,
            hash: 0,
            out_index: 0,
            in_read: 0,
            current: None,
            time: Timings(0, 0),
        };
    }
}

impl FpsChange {
    /// Shape of the cost: kernel_cost = Σ weight_i * feature_i (here a constant).
    pub fn cost_features(&self) -> Vec<f32> {
        return vec![1.0];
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
    fn reset(&mut self) {
        self.input.reset();
        self.out_index = 0;
        self.in_read = 0;
        self.current = None;
    }
    fn next_frame(&mut self) -> Option<Frame> {
        let t0 = Instant::now();
        let mut input_us = 0;
        let src = self.input.fps();
        // output frame n happens at n / target seconds, which is input frame floor(n * src / target)
        let wanted =
            self.out_index as u128 * src.numerator() as u128 * self.target.denominator() as u128
                / (src.denominator() as u128 * self.target.numerator() as u128);
        // reading past frames without keeping them is what drops frames
        while (self.in_read as u128) <= wanted {
            let t1 = Instant::now();
            let f = self.input.next_frame();
            input_us += t1.elapsed().as_micros() as u64;
            self.current = Some(f?);
            self.in_read += 1;
        }
        self.out_index += 1;
        let out = self.current.clone();
        self.time.0 += (t0.elapsed().as_micros() as u64).saturating_sub(input_us);
        self.time.1 += 1;
        return out;
    }
    fn time(&self) -> Timings {
        return self.time.clone();
    }
    fn cost(&self, megapixel_count: f32) -> f32 {
        return megapixel_count * cost_weights::eval("fps_change", &self.cost_features());
    }
    fn fixed_cost(&self) -> f32 {
        return cost_weights::fixed("fps_change", self.cost_features().len());
    }
}

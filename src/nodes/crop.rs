use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;

use crate::cost_weights;
use crate::nodes::{BlankNode, Frame, HashOutput, Node, node::Timings};

/// Makes everything outside a window transparent. The frame keeps its size.
pub struct Crop {
    pub(crate) left_x: usize,
    pub(crate) left_y: usize,
    pub(crate) right_x: usize,
    pub(crate) right_y: usize,
    pub(crate) input: Box<Node>,
    hash: HashOutput,
    time: Timings,
}

impl Crop {
    pub fn new(input: Node, left_x: usize, left_y: usize, right_x: usize, right_y: usize) -> Crop {
        assert!(
            left_x < right_x && left_y < right_y,
            "crop corners are backwards"
        );
        return Crop {
            left_x,
            left_y,
            right_x,
            right_y,
            input: Box::new(input),
            hash: 0,
            time: Timings(0, 0),
        };
    }
}

impl Crop {
    pub fn cost_features(&self) -> Vec<f32> {
        return vec![1.0];
    }
}

impl BlankNode for Crop {
    fn reset(&mut self) {
        self.input.reset();
    }
    fn fps(&mut self) -> ffmpeg_next::Rational {
        return self.input.fps();
    }
    fn frame_count(&mut self) -> u64 {
        return self.input.frame_count();
    }
    fn node_hash(&mut self) {
        self.input.node_hash();
        let mut h = DefaultHasher::new();
        self.left_x.hash(&mut h);
        self.left_y.hash(&mut h);
        self.right_x.hash(&mut h);
        self.right_y.hash(&mut h);
        self.input.get_hash().hash(&mut h);
        self.hash = h.finish();
    }
    fn get_hash(&self) -> HashOutput {
        return self.hash;
    }
    fn next_frame(&mut self) -> Option<Frame> {
        if let Some(mut f) = self.input.next_frame() {
            let t0 = Instant::now();
            let w = f.width as usize;
            let h = f.height as usize;
            // a window that sticks out past the frame is clamped to it
            let left_x = self.left_x.min(w);
            let right_x = self.right_x.min(w);

            let mut alpha =
                f.a.take()
                    .unwrap_or_else(|| std::iter::repeat_n(255, w * h).collect());
            let alpha_mut = Arc::make_mut(&mut alpha);
            for row in 0..h {
                let line = &mut alpha_mut[row * w..(row + 1) * w];
                if row < self.left_y || row >= self.right_y {
                    line.fill(0);
                } else {
                    line[..left_x].fill(0);
                    line[right_x..].fill(0);
                }
            }
            f.a = Some(alpha);
            self.time.0 += t0.elapsed().as_micros() as u64;
            self.time.1 += 1;
            return Some(f);
        } else {
            return None;
        }
    }
    fn time(&self) -> Timings {
        return self.time.clone();
    }
    fn cost(&self, megapixel_count: f32) -> f32 {
        return megapixel_count * cost_weights::eval("crop", &self.cost_features());
    }
    fn fixed_cost(&self) -> f32 {
        return cost_weights::fixed("crop", self.cost_features().len());
    }
}

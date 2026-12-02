use std::sync::Arc;
use std::sync::mpsc::{Receiver, sync_channel};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use ffmpeg_next::Rational;

use crate::nodes::{BlankNode, Frame, HashOutput, Node, node::Timings};

/// Builds a fresh copy of the subtree a buffer runs. It's called on the worker thread, so the
/// nodes themselves never cross threads (they don't need to be `Send`; `Split` isn't). It also
/// makes the CUDA context current there, since the nodes call raw driver functions.
pub type Build = Arc<dyn Fn() -> Node + Send + Sync>;

struct Worker {
    frames: Receiver<Frame>,
    handle: JoinHandle<()>,
}

/// Runs its input on a worker thread that stays up to `depth` frames ahead, so the input's
/// blocking work (waiting on the decoder, or on the GPU before the encoder) overlaps with
/// whatever reads from the buffer. The frames don't change: GPU frames stay on the GPU, and
/// cudarc's per-buffer events make the reader's stream wait for the worker's writes.
pub struct Buffer {
    build: Build,
    depth: usize,
    fps: Rational,
    frames: u64,
    worker: Option<Worker>,
    /// the worker ran out of frames; stays set until reset
    ended: bool,
    hash: HashOutput,
    /// time spent waiting for the worker, i.e. how long the reader stalled on this buffer
    time: Timings,
}

impl Buffer {
    /// `fps` and `frames` come from the plan, so asking for them never has to reach the worker.
    pub fn new(build: Build, depth: usize, fps: Rational, frames: u64) -> Buffer {
        assert!(depth > 0, "a buffer has to hold at least one frame");
        return Buffer {
            build,
            depth,
            fps,
            frames,
            worker: None,
            ended: false,
            hash: 0,
            time: Timings(0, 0),
        };
    }

    fn start(&mut self) -> &mut Worker {
        if self.worker.is_none() {
            let (tx, rx) = sync_channel::<Frame>(self.depth);
            let build = self.build.clone();
            let handle = thread::Builder::new()
                .name("buffer".to_string())
                .spawn(move || {
                    let mut node = build();
                    while let Some(f) = node.next_frame() {
                        if tx.send(f).is_err() {
                            return; // the reader stopped (reset or drop)
                        }
                    }
                    // dropping `tx` here is how the reader learns the input ended
                })
                .expect("could not start a buffer thread");
            self.worker = Some(Worker { frames: rx, handle });
        }
        return self.worker.as_mut().unwrap();
    }

    /// Stops the worker: dropping the receiver makes its next send fail, so it exits.
    fn stop(&mut self) {
        if let Some(Worker { frames, handle }) = self.worker.take() {
            drop(frames);
            if let Err(panic) = handle.join() {
                if !thread::panicking() {
                    std::panic::resume_unwind(panic);
                }
            }
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.stop();
    }
}

impl BlankNode for Buffer {
    fn next_frame(&mut self) -> Option<Frame> {
        if self.ended {
            return None;
        }
        let t0 = Instant::now();
        let f = self.start().frames.recv().ok();
        if f.is_none() {
            // the channel only closes once the worker has returned or panicked. A panic must
            // not look like the end of the clip, or the render would silently come out short.
            let Worker { handle, .. } = self.worker.take().unwrap();
            if let Err(panic) = handle.join() {
                std::panic::resume_unwind(panic);
            }
            self.ended = true;
        }
        self.time.0 += t0.elapsed().as_micros() as u64;
        self.time.1 += f.is_some() as u32;
        return f;
    }
    fn reset(&mut self) {
        // the next frame starts a worker on a freshly built input, from the beginning
        self.stop();
        self.ended = false;
    }
    fn node_hash(&mut self) {
        // a buffer doesn't change its input's frames, so it has its input's hash. The input
        // lives on the worker thread, so hash a throwaway copy (building nodes doesn't decode).
        let mut input = (self.build)();
        input.node_hash();
        self.hash = input.get_hash();
    }
    fn get_hash(&self) -> HashOutput {
        return self.hash;
    }
    fn fps(&mut self) -> Rational {
        return self.fps;
    }
    fn frame_count(&mut self) -> u64 {
        return self.frames;
    }
    fn time(&self) -> Timings {
        return self.time.clone();
    }
    fn previous_nodes(&self) -> Vec<&Node> {
        // the input lives on the worker thread
        return vec![];
    }
}

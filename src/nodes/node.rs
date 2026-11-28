use crate::nodes::{
    blur::Blur, color_change::ColorChange, concat::Concat, crop::Crop, fps_change::FpsChange,
    load::Load, output::Output, pancake::Pancake, saturation_change::SaturationChange,
    split::Split, transform::Transform, transition::Transition, trim::Trim,
};
use cudarc::driver::{CudaEvent, CudaSlice, CudaStream, PinnedHostSlice};
use ffmpeg_next::Rational;
use std::sync::Arc;
pub type HashOutput = u64;
#[derive(Clone)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub y: Arc<[u8]>,
    pub u: Arc<[u8]>,
    pub v: Arc<[u8]>,
    pub a: Option<Arc<[u8]>>,
}
#[derive(Default)]
pub struct Recycler(Vec<Arc<[u8]>>);

impl Recycler {
    pub fn make(&mut self, len: usize, fill: impl FnOnce(&mut [u8])) -> Arc<[u8]> {
        let free = self
            .0
            .iter()
            .position(|p| p.len() == len && Arc::strong_count(p) == 1);
        let i = free.unwrap_or_else(|| {
            self.0
                .push(unsafe { Arc::new_zeroed_slice(len).assume_init() });
            self.0.len() - 1
        });
        fill(Arc::get_mut(&mut self.0[i]).unwrap());
        return self.0[i].clone();
    }
}

pub enum Plane {
    Host(Arc<[u8]>),
    Pinned(PinnedHostSlice<u8>),
}

struct WaitOnDrop(CudaEvent);

impl Drop for WaitOnDrop {
    fn drop(&mut self) {
        let _ = self.0.synchronize();
    }
}

pub struct GpuFrame {
    done: Option<WaitOnDrop>,
    width: u32,
    height: u32,
    y: Plane,
    u: Plane,
    v: Plane,
    a: Option<Plane>,
    keep: Vec<CudaSlice<u8>>,
    uploads: Vec<PinnedHostSlice<u8>>,
}

impl GpuFrame {
    pub fn from_host(f: Frame) -> GpuFrame {
        return GpuFrame {
            done: None,
            width: f.width,
            height: f.height,
            y: Plane::Host(f.y),
            u: Plane::Host(f.u),
            v: Plane::Host(f.v),
            a: f.a.map(Plane::Host),
            keep: vec![],
            uploads: vec![],
        };
    }
}

pub struct PinnedPool {
    stream: Arc<CudaStream>,
    free: Vec<PinnedHostSlice<u8>>,
    keep: Vec<CudaSlice<u8>>,
    uploads: Vec<PinnedHostSlice<u8>>,
    planes: Recycler,
}

impl PinnedPool {
    pub fn new(stream: Arc<CudaStream>) -> PinnedPool {
        return PinnedPool {
            stream,
            free: vec![],
            keep: vec![],
            uploads: vec![],
            planes: Recycler::default(),
        };
    }

    fn take(&mut self, len: usize) -> PinnedHostSlice<u8> {
        if let Some(i) = self.free.iter().position(|b| b.len() == len) {
            return self.free.swap_remove(i);
        }
        return unsafe { self.stream.context().alloc_pinned_with_flags::<u8>(len, 0) }.unwrap();
    }

    pub fn upload(&mut self, plane: &[u8]) -> CudaSlice<u8> {
        let mut buf = self.take(plane.len());
        buf.as_mut_slice().unwrap().copy_from_slice(plane);
        let on_gpu = self.stream.clone_htod(&buf).unwrap();
        self.uploads.push(buf);
        return on_gpu;
    }

    pub fn download(&mut self, src: &CudaSlice<u8>) -> Plane {
        let mut buf = self.take(src.len());
        self.stream.memcpy_dtoh(src, &mut buf).unwrap();
        return Plane::Pinned(buf);
    }

    pub fn keep(&mut self, buf: CudaSlice<u8>) {
        self.keep.push(buf);
    }

    pub fn seal(
        &mut self,
        width: u32,
        height: u32,
        y: Plane,
        u: Plane,
        v: Plane,
        a: Option<Plane>,
    ) -> GpuFrame {
        let done = self.stream.record_event(None).unwrap();
        return GpuFrame {
            done: Some(WaitOnDrop(done)),
            width,
            height,
            y,
            u,
            v,
            a,
            keep: std::mem::take(&mut self.keep),
            uploads: std::mem::take(&mut self.uploads),
        };
    }

    pub fn finish(&mut self, g: GpuFrame) -> Frame {
        let GpuFrame {
            done,
            width,
            height,
            y,
            u,
            v,
            a,
            keep,
            uploads,
        } = g;
        drop(done);
        drop(keep);
        self.free.extend(uploads);
        return Frame {
            width,
            height,
            y: self.collect(y),
            u: self.collect(u),
            v: self.collect(v),
            a: a.map(|a| self.collect(a)),
        };
    }

    fn collect(&mut self, plane: Plane) -> Arc<[u8]> {
        match plane {
            Plane::Host(v) => v,
            Plane::Pinned(buf) => {
                let src = buf.as_slice().unwrap();
                let v = self.planes.make(src.len(), |p| p.copy_from_slice(src));
                self.free.push(buf);
                v
            }
        }
    }
}
#[derive(Clone, Debug)]
///total time (µs), number of frames
pub struct Timings(pub u64, pub u32);
pub trait BlankNode {
    fn next_frame(&mut self) -> Option<Frame>;
    fn reset(&mut self);
    fn node_hash(&mut self);
    fn get_hash(&self) -> HashOutput;
    fn fps(&mut self) -> Rational;
    /// Frames this node will produce, worked out from file durations and fps without decoding.
    fn frame_count(&mut self) -> u64;
    fn time(&self) -> Timings;
    /// The nodes this node reads frames from, in input order.
    fn previous_nodes(&self) -> Vec<&Node>;
}
pub enum Node {
    Load(Load),
    Output(Output),
    Concat(Concat),
    ColorChange(ColorChange),
    Trim(Trim),
    Transform(Transform),
    Crop(Crop),
    Pancake(Pancake),
    Blur(Blur),
    SaturationChange(SaturationChange),
    Split(Split),
    FpsChange(FpsChange),
    Transition(Transition),
}
impl BlankNode for Node {
    fn next_frame(&mut self) -> Option<Frame> {
        return match self {
            Self::Load(l) => l.next_frame(),
            Self::Output(o) => o.next_frame(),
            Self::Concat(c) => c.next_frame(),
            Self::ColorChange(d) => d.next_frame(),
            Self::Trim(t) => t.next_frame(),
            Self::Transform(t) => t.next_frame(),
            Self::Crop(c) => c.next_frame(),
            Self::Pancake(p) => p.next_frame(),
            Self::Blur(b) => b.next_frame(),
            Self::SaturationChange(s) => s.next_frame(),
            Self::Split(s) => s.next_frame(),
            Self::FpsChange(f) => f.next_frame(),
            Self::Transition(t) => t.next_frame(),
        };
    }
    fn reset(&mut self) {
        match self {
            Self::Load(l) => l.reset(),
            Self::Output(o) => o.reset(),
            Self::Concat(c) => c.reset(),
            Self::ColorChange(d) => d.reset(),
            Self::Trim(t) => t.reset(),
            Self::Transform(t) => t.reset(),
            Self::Crop(c) => c.reset(),
            Self::Pancake(p) => p.reset(),
            Self::Blur(b) => b.reset(),
            Self::SaturationChange(s) => s.reset(),
            Self::Split(s) => s.reset(),
            Self::FpsChange(f) => f.reset(),
            Self::Transition(t) => t.reset(),
        };
    }
    fn node_hash(&mut self) {
        match self {
            Self::Load(l) => l.node_hash(),
            Self::Output(o) => o.node_hash(),
            Self::Concat(c) => c.node_hash(),
            Self::ColorChange(d) => d.node_hash(),
            Self::Trim(t) => t.node_hash(),
            Self::Transform(t) => t.node_hash(),
            Self::Crop(c) => c.node_hash(),
            Self::Pancake(p) => p.node_hash(),
            Self::Blur(b) => b.node_hash(),
            Self::SaturationChange(s) => s.node_hash(),
            Self::Split(s) => s.node_hash(),
            Self::FpsChange(f) => f.node_hash(),
            Self::Transition(t) => t.node_hash(),
        };
    }
    fn get_hash(&self) -> HashOutput {
        return match &self {
            &Self::Load(l) => l.get_hash(),
            Self::Output(o) => o.get_hash(),
            Self::Concat(c) => c.get_hash(),
            Self::ColorChange(d) => d.get_hash(),
            Self::Trim(t) => t.get_hash(),
            Self::Transform(t) => t.get_hash(),
            Self::Crop(c) => c.get_hash(),
            Self::Pancake(p) => p.get_hash(),
            Self::Blur(b) => b.get_hash(),
            Self::SaturationChange(s) => s.get_hash(),
            Self::Split(s) => s.get_hash(),
            Self::FpsChange(f) => f.get_hash(),
            Self::Transition(t) => t.get_hash(),
        };
    }
    fn fps(&mut self) -> Rational {
        return match self {
            Self::Load(l) => l.fps(),
            Self::Output(o) => o.fps(),
            Self::Concat(c) => c.fps(),
            Self::ColorChange(d) => d.fps(),
            Self::Trim(t) => t.fps(),
            Self::Transform(t) => t.fps(),
            Self::Crop(c) => c.fps(),
            Self::Pancake(p) => p.fps(),
            Self::Blur(b) => b.fps(),
            Self::SaturationChange(s) => s.fps(),
            Self::Split(s) => s.fps(),
            Self::FpsChange(f) => f.fps(),
            Self::Transition(t) => t.fps(),
        };
    }
    fn frame_count(&mut self) -> u64 {
        return match self {
            Self::Load(l) => l.frame_count(),
            Self::Output(o) => o.frame_count(),
            Self::Concat(c) => c.frame_count(),
            Self::ColorChange(d) => d.frame_count(),
            Self::Trim(t) => t.frame_count(),
            Self::Transform(t) => t.frame_count(),
            Self::Crop(c) => c.frame_count(),
            Self::Pancake(p) => p.frame_count(),
            Self::Blur(b) => b.frame_count(),
            Self::SaturationChange(s) => s.frame_count(),
            Self::Split(s) => s.frame_count(),
            Self::FpsChange(f) => f.frame_count(),
            Self::Transition(t) => t.frame_count(),
        };
    }
    fn time(&self) -> Timings {
        return match self {
            Self::Load(l) => l.time(),
            Self::Output(o) => o.time(),
            Self::Concat(c) => c.time(),
            Self::ColorChange(d) => d.time(),
            Self::Trim(t) => t.time(),
            Self::Transform(t) => t.time(),
            Self::Crop(c) => c.time(),
            Self::Pancake(p) => p.time(),
            Self::Blur(b) => b.time(),
            Self::SaturationChange(s) => s.time(),
            Self::Split(s) => s.time(),
            Self::FpsChange(f) => f.time(),
            Self::Transition(t) => t.time(),
        };
    }
    fn previous_nodes(&self) -> Vec<&Node> {
        return match self {
            Self::Load(l) => l.previous_nodes(),
            Self::Output(o) => o.previous_nodes(),
            Self::Concat(c) => c.previous_nodes(),
            Self::ColorChange(d) => d.previous_nodes(),
            Self::Trim(t) => t.previous_nodes(),
            Self::Transform(t) => t.previous_nodes(),
            Self::Crop(c) => c.previous_nodes(),
            Self::Pancake(p) => p.previous_nodes(),
            Self::Blur(b) => b.previous_nodes(),
            Self::SaturationChange(s) => s.previous_nodes(),
            Self::Split(s) => s.previous_nodes(),
            Self::FpsChange(f) => f.previous_nodes(),
            Self::Transition(t) => t.previous_nodes(),
        };
    }
}

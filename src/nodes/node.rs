use crate::nodes::{
    blur::Blur, buffer::Buffer, color_change::ColorChange, concat::Concat, crop::Crop,
    fps_change::FpsChange, load::Load, output::Output, pancake::Pancake,
    saturation_change::SaturationChange, split::Split, transform::Transform,
    transition::Transition, trim::Trim,
};
use cudarc::driver::{CudaEvent, CudaSlice, CudaStream, PinnedHostSlice};
use ffmpeg_next::Rational;
use std::sync::Arc;
pub type HashOutput = u64;
#[derive(Clone)]
pub struct CpuFrame {
    pub width: u32,
    pub height: u32,
    pub y: Arc<[u8]>,
    pub u: Arc<[u8]>,
    pub v: Arc<[u8]>,
    pub a: Option<Arc<[u8]>>,
}

#[derive(Clone)]
pub struct GpuFrame {
    pub width: u32,
    pub height: u32,
    pub y: Arc<CudaSlice<u8>>,
    pub u: Arc<CudaSlice<u8>>,
    pub v: Arc<CudaSlice<u8>>,
    pub a: Option<Arc<CudaSlice<u8>>>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Processor {
    Cpu,
    Gpu,
}

#[derive(Clone)]
pub enum Frame {
    Cpu(CpuFrame),
    Gpu(GpuFrame),
}

impl Frame {
    pub fn width(&self) -> u32 {
        return match self {
            Frame::Cpu(c) => c.width,
            Frame::Gpu(g) => g.width,
        };
    }
    pub fn height(&self) -> u32 {
        return match self {
            Frame::Cpu(c) => c.height,
            Frame::Gpu(g) => g.height,
        };
    }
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

pub struct PinnedPool {
    stream: Arc<CudaStream>,
    free: Vec<PinnedHostSlice<u8>>,
    uploads: Vec<PinnedHostSlice<u8>>,
    staged: Vec<(CudaEvent, Vec<PinnedHostSlice<u8>>)>,
    planes: Recycler,
}

impl PinnedPool {
    pub fn new(stream: Arc<CudaStream>) -> PinnedPool {
        return PinnedPool {
            stream,
            free: vec![],
            uploads: vec![],
            staged: vec![],
            planes: Recycler::default(),
        };
    }

    pub fn to_gpu(&mut self, f: Frame) -> GpuFrame {
        for (done, bufs) in std::mem::take(&mut self.staged) {
            if done.is_complete() {
                self.free.extend(bufs);
            } else {
                self.staged.push((done, bufs));
            }
        }
        return match f {
            Frame::Gpu(g) => g,
            Frame::Cpu(c) => {
                let g = GpuFrame {
                    width: c.width,
                    height: c.height,
                    y: Arc::new(self.upload(&c.y)),
                    u: Arc::new(self.upload(&c.u)),
                    v: Arc::new(self.upload(&c.v)),
                    a: c.a.map(|a| Arc::new(self.upload(&a))),
                };
                let done = self.stream.record_event(None).unwrap();
                self.staged.push((done, std::mem::take(&mut self.uploads)));
                g
            }
        };
    }

    pub fn to(&mut self, f: Frame, device: Processor) -> Frame {
        return match device {
            Processor::Cpu => Frame::Cpu(self.to_cpu(f)),
            Processor::Gpu => Frame::Gpu(self.to_gpu(f)),
        };
    }

    pub fn to_cpu(&mut self, f: Frame) -> CpuFrame {
        let g = match f {
            Frame::Cpu(c) => return c,
            Frame::Gpu(g) => g,
        };
        let y = self.download(&g.y);
        let u = self.download(&g.u);
        let v = self.download(&g.v);
        let a = g.a.as_ref().map(|a| self.download(a));
        self.stream.synchronize().unwrap();
        return CpuFrame {
            width: g.width,
            height: g.height,
            y: self.collect(y),
            u: self.collect(u),
            v: self.collect(v),
            a: a.map(|a| self.collect(a)),
        };
    }

    fn take(&mut self, len: usize) -> PinnedHostSlice<u8> {
        if let Some(i) = self.free.iter().position(|b| b.len() == len) {
            return self.free.swap_remove(i);
        }
        return unsafe { self.stream.context().alloc_pinned_with_flags::<u8>(len, 0) }.unwrap();
    }

    fn upload(&mut self, plane: &[u8]) -> CudaSlice<u8> {
        let mut buf = self.take(plane.len());
        buf.as_mut_slice().unwrap().copy_from_slice(plane);
        let on_gpu = self.stream.clone_htod(&buf).unwrap();
        self.uploads.push(buf);
        return on_gpu;
    }

    fn download(&mut self, src: &CudaSlice<u8>) -> PinnedHostSlice<u8> {
        let mut buf = self.take(src.len());
        self.stream.memcpy_dtoh(src, &mut buf).unwrap();
        return buf;
    }

    fn collect(&mut self, buf: PinnedHostSlice<u8>) -> Arc<[u8]> {
        let src = buf.as_slice().unwrap();
        let v = self.planes.make(src.len(), |p| p.copy_from_slice(src));
        self.free.push(buf);
        return v;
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
    Buffer(Buffer),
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
            Self::Buffer(b) => b.next_frame(),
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
            Self::Buffer(b) => b.reset(),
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
            Self::Buffer(b) => b.node_hash(),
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
            Self::Buffer(b) => b.get_hash(),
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
            Self::Buffer(b) => b.fps(),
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
            Self::Buffer(b) => b.frame_count(),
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
            Self::Buffer(b) => b.time(),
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
            Self::Buffer(b) => b.previous_nodes(),
        };
    }
}

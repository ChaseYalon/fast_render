use crate::nodes::{
    BlankNode, CpuFrame, Frame, GpuFrame, HashOutput, Node, PinnedPool, Processor, Recycler,
    node::Timings,
};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut,
    LaunchConfig, PushKernelArg, sys,
};
use ffmpeg::codec::Id;
use ffmpeg::{
    Packet, Rational, ffi,
    format::{Pixel, input},
    media::Type,
    software::scaling::{context::Context as Scaler, flag::Flags},
    util::frame::video::Video,
};
use ffmpeg_next as ffmpeg;
use std::collections::VecDeque;
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ptr;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Instant, SystemTime};

/// An ffmpeg CUDA device wrapping our own context, so ffmpeg's frames live in memory our kernels
/// can read. ffmpeg doesn't destroy a context it was handed, so cudarc keeps ownership.
pub(crate) fn cuda_device(ctx: &CudaContext) -> Option<*mut ffi::AVBufferRef> {
    unsafe {
        let mut dev = ffi::av_hwdevice_ctx_alloc(ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_CUDA);
        if dev.is_null() {
            return None;
        }
        let device = (*dev).data as *mut ffi::AVHWDeviceContext;
        let cuda = (*device).hwctx as *mut ffi::AVCUDADeviceContext;
        (*cuda).cuda_ctx = ctx.cu_ctx() as _;
        // ffmpeg's own work (cuvid's copy out, NVENC's reads) goes on the legacy default stream
        (*cuda).stream = ptr::null_mut();
        if ffi::av_hwdevice_ctx_init(dev) < 0 {
            ffi::av_buffer_unref(&mut dev);
            return None;
        }
        return Some(dev);
    }
}

fn check(r: sys::CUresult) {
    assert_eq!(r, sys::CUresult::CUDA_SUCCESS);
}

/// GPU state for turning decoded CUDA frames into host planes.
struct GpuDownload {
    // cuvid copies each decoded frame out on the legacy default stream
    decoder_stream: Arc<CudaStream>,
    decoded: CudaEvent,
    u: CudaSlice<u8>,
    v: CudaSlice<u8>,
    /// decoded frames whose copies may still be running, oldest first
    held: VecDeque<(Arc<CudaEvent>, Video)>,
}

/// Decoded frames held back from the decoder before waiting on the oldest copy.
const MAX_HELD: usize = 16;

struct Decoding {
    ictx: ffmpeg::format::context::Input,
    decoder: ffmpeg::decoder::Video,
    scaler: Option<Scaler>,
    idx: usize,
    w: u32,
    h: u32,
    fps: Rational,
    eof: bool,
    /// frames before this one are decoded but dropped (set by seek)
    skip_until: u64,
}
// the scaler is a raw SwsContext; each Decoding owns its own and only one thread uses it at a time
unsafe impl Send for Decoding {}

/// Everything that decodes a file. It lives on its own thread and fills a `Window`.
struct Decoder {
    file_path: String,
    state: Option<Decoding>,
    planes: Recycler,
    cuda_fn: CudaFunction,
    pool: PinnedPool,
    output_on: Processor,
    stream: Arc<CudaStream>,
    gpu: Option<GpuDownload>,
    // host buffers page-locked with cuMemHostRegister, so downloads into them are real DMA
    registered: Vec<usize>,
    /// GPU buffers decoded frames are written into, the event recorded once each is filled, and the
    /// mark count when each was first seen free
    slots: Vec<(GpuFrame, Arc<CudaEvent>, Option<u64>)>,
}

/// Frames decoded ahead of the reader, shared between `Load` and its decode thread.
struct Window {
    /// index of the first frame in `frames`
    from: u64,
    frames: VecDeque<(Frame, Option<Arc<CudaEvent>>)>,
    seek_to: Option<u64>,
    eof: bool,
    stop: bool,
    /// how many marks the reader has recorded, the event re-recorded for each, and whether the
    /// decoder is waiting on a new one
    marks: u64,
    mark: CudaEvent,
    want_mark: bool,
    decode_us: u64,
}

pub struct Load {
    pub file_path: String,
    pub hash: HashOutput,
    /// fps and frame count, read from the header
    info: Option<(Rational, u64)>,
    /// moves to the decode thread the first time a frame is asked for
    decoder: Option<Decoder>,
    window: Arc<(Mutex<Window>, Condvar)>,
    worker: Option<JoinHandle<()>>,
    stream: Arc<CudaStream>,
    /// the last frame handed out, and its index
    last: Option<(u64, Frame)>,
    time: Timings,
}

/// How far ahead a requested frame must be before seeking beats decoding forward to it.
const SEEK_AFTER: u64 = 60;
/// Frames the decode thread keeps ready ahead of the reader.
const DECODE_AHEAD: usize = 8;
/// Copies `rows` rows of `row_len` bytes from a frame plane, dropping stride padding.
fn copy_plane(
    planes: &mut Recycler,
    f: &Video,
    plane: usize,
    row_len: usize,
    rows: usize,
) -> Arc<[u8]> {
    let (stride, data) = (f.stride(plane), f.data(plane));
    return planes.make(row_len * rows, |out| {
        for (r, row) in out.chunks_exact_mut(row_len).enumerate() {
            row.copy_from_slice(&data[r * stride..r * stride + row_len]);
        }
    });
}

/// Turns a 4:2:0 chroma plane into a 4:2:2 one by repeating each row.
fn upsample_rows(
    planes: &mut Recycler,
    f: &Video,
    plane: usize,
    row_len: usize,
    rows: usize,
) -> Arc<[u8]> {
    let (stride, data) = (f.stride(plane), f.data(plane));
    return planes.make(row_len * rows, |out| {
        for (r, row) in out.chunks_exact_mut(row_len).enumerate() {
            let src = (r / 2) * stride;
            row.copy_from_slice(&data[src..src + row_len]);
        }
    });
}

/// Converts a frame in host memory to 4:2:2 planes on the CPU.
fn cpu_planes(
    planes: &mut Recycler,
    scaler: &mut Option<Scaler>,
    f: &Video,
    w: u32,
    h: u32,
) -> (Arc<[u8]>, Arc<[u8]>, Arc<[u8]>) {
    let cw = (w as usize + 1) / 2;
    let (wu, hu) = (w as usize, h as usize);
    return match f.format() {
        Pixel::NV12 => {
            let y = copy_plane(planes, f, 0, wu, hu);
            let (stride, data) = (f.stride(1), f.data(1));
            let mut split = |pick: usize| {
                planes.make(cw * hu, |out| {
                    for (r, row) in out.chunks_exact_mut(cw).enumerate() {
                        let src = &data[(r / 2) * stride..];
                        for (o, uv) in row.iter_mut().zip(src.chunks_exact(2)) {
                            *o = uv[pick];
                        }
                    }
                })
            };
            let u = split(0);
            let v = split(1);
            (y, u, v)
        }
        Pixel::YUV420P | Pixel::YUVJ420P => (
            copy_plane(planes, f, 0, wu, hu),
            upsample_rows(planes, f, 1, cw, hu),
            upsample_rows(planes, f, 2, cw, hu),
        ),
        Pixel::YUV422P | Pixel::YUVJ422P => (
            copy_plane(planes, f, 0, wu, hu),
            copy_plane(planes, f, 1, cw, hu),
            copy_plane(planes, f, 2, cw, hu),
        ),
        _ => {
            let mut yuv = Video::empty();
            let scaler = scaler.get_or_insert_with(|| {
                Scaler::get(f.format(), w, h, Pixel::YUV422P, w, h, Flags::BILINEAR).unwrap()
            });
            scaler.run(f, &mut yuv).unwrap();
            (
                copy_plane(planes, &yuv, 0, wu, hu),
                copy_plane(planes, &yuv, 1, cw, hu),
                copy_plane(planes, &yuv, 2, cw, hu),
            )
        }
    };
}

/// The pixel format behind a CUDA frame.
fn sw_format(f: &Video) -> ffi::AVPixelFormat {
    unsafe {
        let frames = (*f.as_ptr()).hw_frames_ctx;
        assert!(!frames.is_null(), "a CUDA frame without a frame pool");
        return (*((*frames).data as *const ffi::AVHWFramesContext)).sw_format;
    }
}

/// Page-locks a host buffer the first time we see it, so copies into it are DMA instead of
/// going through the driver's staging buffer.
fn register(registered: &mut Vec<usize>, buf: &mut [u8]) {
    let p = buf.as_mut_ptr() as usize;
    if !registered.contains(&p) {
        check(unsafe { sys::cuMemHostRegister_v2(p as *mut _, buf.len(), 0) });
        registered.push(p);
    }
}

/// Downloads an NV12 frame that cuvid left in GPU memory into 4:2:2 host planes: luma with one
/// pitched copy, chroma split on the GPU first.
fn gpu_planes(
    planes: &mut Recycler,
    cuda_fn: &CudaFunction,
    stream: &Arc<CudaStream>,
    g: &mut GpuDownload,
    registered: &mut Vec<usize>,
    f: &Video,
    w: u32,
    h: u32,
) -> (Arc<[u8]>, Arc<[u8]>, Arc<[u8]>) {
    let (wu, hu) = (w as usize, h as usize);
    let cw = (wu + 1) / 2;
    let raw = unsafe { &*f.as_ptr() };
    let (y_ptr, y_pitch) = (raw.data[0] as sys::CUdeviceptr, raw.linesize[0] as usize);
    let (uv_ptr, uv_pitch) = (raw.data[1] as sys::CUdeviceptr, raw.linesize[1]);

    // start only after cuvid has finished copying the frame out
    g.decoded.record(&g.decoder_stream).unwrap();
    stream.wait(&g.decoded).unwrap();
    let cu_stream = stream.cu_stream();

    if g.u.len() != cw * hu {
        g.u = unsafe { stream.alloc::<u8>(cw * hu) }.unwrap();
        g.v = unsafe { stream.alloc::<u8>(cw * hu) }.unwrap();
    }
    let (cw_i, h_i) = (cw as i32, h as i32);
    let mut b = stream.launch_builder(cuda_fn);
    b.arg(&uv_ptr)
        .arg(&uv_pitch)
        .arg(&cw_i)
        .arg(&h_i)
        .arg(&mut g.u)
        .arg(&mut g.v);
    unsafe { b.launch(LaunchConfig::for_num_elems((cw * hu) as u32)) }.unwrap();

    let y = planes.make(wu * hu, |out| {
        register(registered, out);
        let copy = sys::CUDA_MEMCPY2D {
            srcXInBytes: 0,
            srcY: 0,
            srcMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
            srcHost: ptr::null(),
            srcDevice: y_ptr,
            srcArray: ptr::null_mut(),
            srcPitch: y_pitch,
            dstXInBytes: 0,
            dstY: 0,
            dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_HOST,
            dstHost: out.as_mut_ptr() as *mut _,
            dstDevice: 0,
            dstArray: ptr::null_mut(),
            dstPitch: wu,
            WidthInBytes: wu,
            Height: hu,
        };
        check(unsafe { sys::cuMemcpy2DAsync_v2(&copy, cu_stream) });
    });
    let mut download = |src: &CudaSlice<u8>| {
        planes.make(cw * hu, |out| {
            register(registered, out);
            let (src_ptr, _sync) = src.device_ptr(stream);
            check(unsafe {
                sys::cuMemcpyDtoHAsync_v2(out.as_mut_ptr() as *mut _, src_ptr, out.len(), cu_stream)
            });
        })
    };
    let u = download(&g.u);
    let v = download(&g.v);
    // the planes are handed out next, and cuvid gets its surface back when `f` is dropped
    stream.synchronize().unwrap();
    return (y, u, v);
}

/// Copies a cuvid NV12 frame into `out`'s 4:2:2 planes, which nothing else may be holding.
fn gpu_frame(
    cuda_fn: &CudaFunction,
    stream: &Arc<CudaStream>,
    g: &mut GpuDownload,
    f: &Video,
    out: &mut GpuFrame,
) {
    let (w, h) = (out.width, out.height);
    let (wu, hu) = (w as usize, h as usize);
    let cw = (wu + 1) / 2;
    let raw = unsafe { &*f.as_ptr() };
    let (y_ptr, y_pitch) = (raw.data[0] as sys::CUdeviceptr, raw.linesize[0] as usize);
    let (uv_ptr, uv_pitch) = (raw.data[1] as sys::CUdeviceptr, raw.linesize[1]);

    g.decoded.record(&g.decoder_stream).unwrap();
    stream.wait(&g.decoded).unwrap();

    let y = Arc::get_mut(&mut out.y).expect("slot still in use");
    let u = Arc::get_mut(&mut out.u).expect("slot still in use");
    let v = Arc::get_mut(&mut out.v).expect("slot still in use");
    let (cw_i, h_i) = (cw as i32, h as i32);
    let mut b = stream.launch_builder(cuda_fn);
    b.arg(&uv_ptr)
        .arg(&uv_pitch)
        .arg(&cw_i)
        .arg(&h_i)
        .arg(u)
        .arg(v);
    unsafe { b.launch(LaunchConfig::for_num_elems((cw * hu) as u32)) }.unwrap();

    {
        let (y_dst, _sync) = y.device_ptr_mut(stream);
        let copy = sys::CUDA_MEMCPY2D {
            srcXInBytes: 0,
            srcY: 0,
            srcMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
            srcHost: ptr::null(),
            srcDevice: y_ptr,
            srcArray: ptr::null_mut(),
            srcPitch: y_pitch,
            dstXInBytes: 0,
            dstY: 0,
            dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
            dstHost: ptr::null_mut(),
            dstDevice: y_dst,
            dstArray: ptr::null_mut(),
            dstPitch: wu,
            WidthInBytes: wu,
            Height: hu,
        };
        check(unsafe { sys::cuMemcpy2DAsync_v2(&copy, stream.cu_stream()) });
    }
}

/// Index and frame rate of the best video stream in `ictx`.
fn video_stream(ictx: &ffmpeg::format::context::Input, path: &str) -> (usize, Rational) {
    let stream = ictx.streams().best(Type::Video).expect("no video stream");
    let fps = stream.avg_frame_rate();
    assert!(
        fps.numerator() > 0 && fps.denominator() > 0,
        "could not read the frame rate of {path}"
    );
    return (stream.index(), fps);
}

/// Frames in `ictx` at `fps`, from the container duration.
fn total_frames(ictx: &ffmpeg::format::context::Input, fps: Rational) -> u64 {
    // duration() is in AV_TIME_BASE (us)
    return ictx.duration().max(0) as u64 * fps.numerator() as u64
        / (fps.denominator() as u64 * 1_000_000);
}

/// Frame rate and frame count of `path`, read from its header without opening a decoder.
pub fn probe(path: &str) -> (Rational, u64) {
    ffmpeg::init().unwrap();
    let ictx = input(path).unwrap();
    let (_, fps) = video_stream(&ictx, path);
    return (fps, total_frames(&ictx, fps));
}

impl Decoder {
    fn open(&self) -> Decoding {
        ffmpeg::init().unwrap();

        let ictx = input(&self.file_path).unwrap();
        let (idx, fps) = video_stream(&ictx, &self.file_path);
        let params = ictx.stream(idx).unwrap().parameters();
        let name = match params.id() {
            Id::H264 => Some("h264_cuvid"),
            Id::HEVC => Some("hevc_cuvid"),
            Id::AV1 => Some("av1_cuvid"),
            Id::VP9 => Some("vp9_cuvid"),
            Id::MPEG2VIDEO => Some("mpeg2_cuvid"),
            _ => None,
        };

        let hw = name
            .and_then(ffmpeg::decoder::find_by_name)
            .and_then(|codec| {
                let mut ctx =
                    ffmpeg::codec::context::Context::from_parameters(params.clone()).ok()?;
                // with a device attached, cuvid hands back frames in GPU memory instead of downloading them
                if let Some(dev) = cuda_device(self.stream.context()) {
                    unsafe { (*ctx.as_mut_ptr()).hw_device_ctx = dev };
                }
                ctx.decoder().open_as(codec).ok()?.video().ok()
            });
        let decoder = match hw {
            Some(d) => d,
            None => {
                let mut ctx = ffmpeg::codec::context::Context::from_parameters(params).unwrap();
                ctx.set_threading(ffmpeg::codec::threading::Config::kind(
                    ffmpeg::codec::threading::Type::Frame,
                ));
                ctx.decoder().video().unwrap()
            }
        };
        let (w, h) = (decoder.width(), decoder.height());

        return Decoding {
            ictx,
            decoder,
            scaler: None,
            idx,
            w,
            h,
            fps,
            eof: false,
            skip_until: 0,
        };
    }

    /// Moves to source frame `target`: jumps to the keyframe at or before it, then decodes
    /// forward and drops everything before `target`.
    fn seek(&mut self, target: u64) {
        if self.state.is_none() {
            self.state = Some(self.open());
        }
        let s = self.state.as_mut().unwrap();
        // container seek is in microseconds; `..ts` means the last keyframe at or before ts
        let ts = (target as i128 * 1_000_000 * s.fps.denominator() as i128
            / s.fps.numerator() as i128) as i64;
        s.ictx.seek(ts, ..ts).unwrap();
        s.decoder.flush();
        s.eof = false;
        s.skip_until = target;
    }

    /// Which source frame a decoded frame is, from its timestamp.
    fn index_of(s: &Decoding, f: &Video) -> u64 {
        let stream = s.ictx.stream(s.idx).unwrap();
        let tb = stream.time_base();
        let pts = f.timestamp().unwrap_or(0) - stream.start_time().max(0);
        return (pts.max(0) as i128 * tb.numerator() as i128 * s.fps.numerator() as i128
            / (tb.denominator() as i128 * s.fps.denominator() as i128)) as u64;
    }
    /// A slot to decode the next GPU frame into. A slot is free once nothing else holds it and the
    /// reader has recorded a mark since that was first seen, so the reader's stream is done with it.
    /// Must be called with the window locked, so no mark can land between the check and the stamp.
    fn take_slot(&mut self, w: &mut Window) -> usize {
        for (i, (f, _, seen)) in self.slots.iter_mut().enumerate() {
            let free = Arc::strong_count(&f.y) == 1
                && Arc::strong_count(&f.u) == 1
                && Arc::strong_count(&f.v) == 1;
            if !free {
                *seen = None;
                continue;
            }
            match *seen {
                Some(m) if m < w.marks => {
                    self.stream.wait(&w.mark).unwrap();
                    *seen = None;
                    return i;
                }
                Some(_) => {}
                None => {
                    *seen = Some(w.marks);
                    w.want_mark = true;
                }
            }
        }
        let s = self.state.as_ref().unwrap();
        let (luma, chroma) = (
            s.w as usize * s.h as usize,
            (s.w as usize + 1) / 2 * s.h as usize,
        );
        let slot = GpuFrame {
            width: s.w,
            height: s.h,
            y: Arc::new(unsafe { self.stream.alloc::<u8>(luma) }.unwrap()),
            u: Arc::new(unsafe { self.stream.alloc::<u8>(chroma) }.unwrap()),
            v: Arc::new(unsafe { self.stream.alloc::<u8>(chroma) }.unwrap()),
            a: None,
        };
        let filled = Arc::new(self.stream.context().new_event(None).unwrap());
        self.slots.push((slot, filled, None));
        return self.slots.len() - 1;
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        if self.registered.is_empty() {
            return;
        }
        let _ = self.stream.context().bind_to_thread();
        for &p in &self.registered {
            unsafe { sys::cuMemHostUnregister(p as *mut _) };
        }
    }
}

/// The decode thread: keeps up to DECODE_AHEAD frames ready in the window, seeking when asked.
fn decode_ahead(mut decoder: Decoder, window: Arc<(Mutex<Window>, Condvar)>) {
    decoder.stream.context().bind_to_thread().unwrap();
    decoder.state = Some(decoder.open());
    let (lock, cv) = &*window;
    loop {
        let mut w = lock.lock().unwrap();
        while !w.stop && w.seek_to.is_none() && (w.eof || w.frames.len() >= DECODE_AHEAD) {
            w = cv.wait(w).unwrap();
        }
        if w.stop {
            return;
        }
        let seek = w.seek_to.take();
        let slot = (decoder.output_on == Processor::Gpu).then(|| decoder.take_slot(&mut w));
        drop(w);

        let t0 = Instant::now();
        if let Some(k) = seek {
            decoder.seek(k);
        }
        let decoded = decoder.decode(slot);
        // decode already recorded the slot's event for frames it wrote there; anything else is
        // uploaded from the host here and needs it recorded after the upload
        let uploaded = matches!(decoded, Some(Frame::Cpu(_)));
        let decoded = decoded.map(|f| decoder.pool.to(f, decoder.output_on));
        let ready = slot.map(|i| {
            let filled = &decoder.slots[i].1;
            if uploaded {
                filled.record(&decoder.stream).unwrap();
            }
            return filled.clone();
        });

        let mut w = lock.lock().unwrap();
        w.decode_us += t0.elapsed().as_micros() as u64;
        // a seek came in while decoding, so this frame is from the old position
        if w.seek_to.is_some() {
            continue;
        }
        match decoded {
            Some(f) => w.frames.push_back((f, ready)),
            None => w.eof = true,
        }
        cv.notify_all();
    }
}

impl Load {
    pub fn new(
        path: &str,
        cuda_fn: CudaFunction,
        stream: Arc<CudaStream>,
        output_on: Processor,
    ) -> Load {
        let decode_stream = stream.context().new_stream().unwrap();
        return Load {
            file_path: path.to_string(),
            hash: 0,
            info: None,
            decoder: Some(Decoder {
                file_path: path.to_string(),
                state: None,
                planes: Recycler::default(),
                cuda_fn,
                pool: PinnedPool::new(decode_stream.clone()),
                output_on,
                stream: decode_stream,
                gpu: None,
                registered: vec![],
                slots: vec![],
            }),
            window: Arc::new((
                Mutex::new(Window {
                    from: 0,
                    frames: VecDeque::new(),
                    seek_to: None,
                    eof: false,
                    stop: false,
                    marks: 0,
                    mark: stream.context().new_event(None).unwrap(),
                    want_mark: false,
                    decode_us: 0,
                }),
                Condvar::new(),
            )),
            worker: None,
            stream,
            last: None,
            time: Timings(0, 0),
        };
    }
}

impl Drop for Load {
    fn drop(&mut self) {
        let Some(worker) = self.worker.take() else {
            return;
        };
        let (lock, cv) = &*self.window;
        lock.lock().unwrap().stop = true;
        cv.notify_all();
        worker.join().unwrap();
    }
}

impl Decoder {
    /// The next frame, written into `slot` if it comes out of cuvid in GPU memory.
    fn decode(&mut self, slot: Option<usize>) -> Option<Frame> {
        let s = self.state.as_mut().unwrap();
        let mut decoded = Video::empty();
        let mut packet = Packet::empty();
        loop {
            if s.decoder.receive_frame(&mut decoded).is_ok() {
                if s.skip_until > 0 {
                    if Self::index_of(s, &decoded) < s.skip_until {
                        // dropping it hands the surface straight back to the decoder
                        continue;
                    }
                    s.skip_until = 0;
                }
                let stream = &self.stream;
                let nv12_on_gpu = decoded.format() == Pixel::CUDA
                    && sw_format(&decoded) == ffi::AVPixelFormat::AV_PIX_FMT_NV12;
                if nv12_on_gpu {
                    self.gpu.get_or_insert_with(|| {
                        let ctx = stream.context();
                        GpuDownload {
                            decoder_stream: ctx.default_stream(),
                            decoded: ctx.new_event(None).unwrap(),
                            u: unsafe { stream.alloc::<u8>(0) }.unwrap(),
                            v: unsafe { stream.alloc::<u8>(0) }.unwrap(),
                            held: VecDeque::new(),
                        }
                    });
                }
                if let (true, Some(slot)) = (nv12_on_gpu, slot) {
                    let g = self.gpu.as_mut().unwrap();
                    let (out, filled, _) = &mut self.slots[slot];
                    gpu_frame(&self.cuda_fn, stream, g, &decoded, out);
                    let frame = out.clone();
                    filled.record(stream).unwrap();
                    let done = filled.clone();
                    // the decoder gets a frame back once its copy is done; only wait if too many pile up
                    g.held.push_back((done, decoded));
                    while g.held.front().is_some_and(|(e, _)| e.is_complete()) {
                        g.held.pop_front();
                    }
                    if g.held.len() > MAX_HELD {
                        let (oldest, _frame) = g.held.pop_front().unwrap();
                        oldest.synchronize().unwrap();
                    }
                    return Some(Frame::Gpu(frame));
                }
                let (y, u, v) = if decoded.format() != Pixel::CUDA {
                    cpu_planes(&mut self.planes, &mut s.scaler, &decoded, s.w, s.h)
                } else if nv12_on_gpu {
                    let g = self.gpu.as_mut().unwrap();
                    gpu_planes(
                        &mut self.planes,
                        &self.cuda_fn,
                        stream,
                        g,
                        &mut self.registered,
                        &decoded,
                        s.w,
                        s.h,
                    )
                } else {
                    // e.g. 10-bit video: download as-is and convert on the CPU
                    let mut sw = Video::empty();
                    let ret = unsafe {
                        ffi::av_hwframe_transfer_data(sw.as_mut_ptr(), decoded.as_ptr(), 0)
                    };
                    assert!(ret >= 0, "could not download a decoded frame");
                    cpu_planes(&mut self.planes, &mut s.scaler, &sw, s.w, s.h)
                };
                return Some(Frame::Cpu(CpuFrame {
                    width: s.w,
                    height: s.h,
                    y,
                    u,
                    v,
                    a: None,
                }));
            }
            if s.eof {
                return None;
            }
            match packet.read(&mut s.ictx) {
                Ok(()) => {
                    if packet.stream() == s.idx {
                        s.decoder.send_packet(&packet).unwrap();
                    }
                }
                Err(_) => {
                    s.decoder.send_eof().unwrap();
                    s.eof = true;
                }
            }
        }
    }
}
impl BlankNode for Load {
    fn fps(&mut self) -> Rational {
        if self.info.is_none() {
            let t0 = Instant::now();
            self.info = Some(probe(&self.file_path));
            self.time.0 += t0.elapsed().as_micros() as u64;
        }
        return self.info.unwrap().0;
    }
    fn frame_count(&mut self) -> u64 {
        self.fps();
        return self.info.unwrap().1;
    }
    /// Takes frame `k` from the decode window, waiting for the decode thread if it isn't there yet.
    /// Asks the thread to seek if `k` is behind the window or far ahead of it. Asking for the same
    /// frame again gives it again, and past the end of the file the last frame repeats.
    fn frame(&mut self, k: u64) -> Frame {
        if let Some((i, f)) = &self.last {
            if *i == k {
                return f.clone();
            }
        }
        if let Some(decoder) = self.decoder.take() {
            let window = self.window.clone();
            self.worker = Some(thread::spawn(move || decode_ahead(decoder, window)));
        }
        self.time.1 += 1;
        let window = self.window.clone();
        let (lock, cv) = &*window;
        let mut w = lock.lock().unwrap();
        // everything this stream has read from earlier frames is queued before this point
        if w.want_mark {
            w.mark.record(&self.stream).unwrap();
            w.marks += 1;
            w.want_mark = false;
        }
        if k < w.from || k > w.from + w.frames.len() as u64 + SEEK_AFTER {
            w.frames.clear();
            w.from = k;
            w.seek_to = Some(k);
            w.eof = false;
            cv.notify_all();
        }
        loop {
            while w.from < k && !w.frames.is_empty() {
                let (old, _) = w.frames.pop_front().unwrap();
                self.last = Some((w.from, old));
                w.from += 1;
                cv.notify_all();
            }
            if let Some((f, ready)) = w.frames.front() {
                if let Some(ready) = ready {
                    self.stream.wait(ready).unwrap();
                }
                self.last = Some((k, f.clone()));
                return f.clone();
            }
            if w.eof {
                return self
                    .last
                    .as_ref()
                    .expect("a source with no frames")
                    .1
                    .clone();
            }
            w = cv.wait(w).unwrap();
        }
    }
    fn time(&self) -> Timings {
        let decode_us = self.window.0.lock().unwrap().decode_us;
        return Timings(self.time.0 + decode_us, self.time.1);
    }
    fn previous_nodes(&self) -> Vec<&Node> {
        return vec![];
    }
    fn node_hash(&mut self) {
        let mut h = DefaultHasher::new();
        self.file_path.hash(&mut h);
        let metadata = fs::metadata(self.file_path.clone()).unwrap();

        let time = metadata.modified().unwrap();
        let edited_at = time
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        edited_at.hash(&mut h);
        self.hash = h.finish();
    }
    fn get_hash(&self) -> HashOutput {
        return self.hash;
    }
}

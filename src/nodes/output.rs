use crate::Kernels;
use crate::nodes::load::{Load, cuda_device};
use crate::nodes::{
    BlankNode, CpuFrame, Frame, GpuFrame, HashOutput, Node, PinnedPool, Processor,
    blur::{BlurWeights, blur},
    color_change::color_change,
    crop::crop,
    node::Timings,
    pancake::{opaque_plane, pancake},
    saturation_change::saturation_change,
    split::Side,
    transform::{TransformConfig, transform},
    transition::{self, TransitionKind},
};
use crate::plan::{Plan, frames_at};
use crate::project::ProjectConfig;
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
    sys,
};
use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use ffmpeg::{
    Dictionary, Packet, Rational, codec, encoder, ffi, format, format::Pixel,
    util::frame::video::Video,
};
use ffmpeg_next as ffmpeg;

pub struct Output {
    pub(crate) output_file_name: String,
    pub(crate) input_node: Box<Node>,
    input_plan: Arc<Plan>,
    hash: HashOutput,
    pub(crate) config: ProjectConfig,
    cuda_fn: CudaFunction,
    kernels: Kernels,
    stream: Arc<CudaStream>,
    pool: PinnedPool,
    expect_on: Processor,
    time: Timings,
    /// (every n frames, probe); its time is excluded from Output's own
    pub(crate) probe: Option<(u32, Box<dyn FnMut() -> (f32, f32, f32)>)>,
    pub(crate) probe_samples: Vec<(f32, f32, f32)>,
    #[cfg(feature = "instrument")]
    pub times: (u128, u128, u128),
}

/// Feeds NVENC frames that live in GPU memory: the host planes go up once, and one kernel
/// flattens alpha and converts 4:2:2 to NV12 straight into the encoder's frame.
struct GpuEncode {
    // the encoder's pool of CUDA frames
    frames: *mut ffi::AVBufferRef,
    y: CudaSlice<u8>,
    u: CudaSlice<u8>,
    v: CudaSlice<u8>,
    a: CudaSlice<u8>,
}

impl GpuEncode {
    fn new(stream: &Arc<CudaStream>, w: u32, h: u32) -> Option<GpuEncode> {
        let dev = cuda_device(stream.context())?;
        unsafe {
            let mut dev = dev;
            let mut frames = ffi::av_hwframe_ctx_alloc(dev);
            ffi::av_buffer_unref(&mut dev); // the frame pool holds its own reference
            if frames.is_null() {
                return None;
            }
            let fc = (*frames).data as *mut ffi::AVHWFramesContext;
            (*fc).format = ffi::AVPixelFormat::AV_PIX_FMT_CUDA;
            (*fc).sw_format = ffi::AVPixelFormat::AV_PIX_FMT_NV12;
            (*fc).width = w as i32;
            (*fc).height = h as i32;
            if ffi::av_hwframe_ctx_init(frames) < 0 {
                ffi::av_buffer_unref(&mut frames);
                return None;
            }
            let (luma, chroma) = (w as usize * h as usize, w as usize / 2 * h as usize);
            return Some(GpuEncode {
                frames,
                y: stream.alloc::<u8>(luma).unwrap(),
                u: stream.alloc::<u8>(chroma).unwrap(),
                v: stream.alloc::<u8>(chroma).unwrap(),
                a: stream.alloc::<u8>(luma).unwrap(),
            });
        }
    }

    /// Uploads `f` and writes it into a fresh frame from the encoder's pool.
    fn write(&mut self, cuda_fn: &CudaFunction, stream: &Arc<CudaStream>, f: &Frame) -> Video {
        let mut out = Video::empty();
        let ret = unsafe { ffi::av_hwframe_get_buffer(self.frames, out.as_mut_ptr(), 0) };
        assert!(ret >= 0, "could not get a frame from the encoder's pool");
        let raw = unsafe { &*out.as_ptr() };
        let (out_y, y_pitch) = (raw.data[0] as sys::CUdeviceptr, raw.linesize[0]);
        let (out_uv, uv_pitch) = (raw.data[1] as sys::CUdeviceptr, raw.linesize[1]);

        if let Frame::Cpu(c) = f {
            stream.memcpy_htod(&c.y[..], &mut self.y).unwrap();
            stream.memcpy_htod(&c.u[..], &mut self.u).unwrap();
            stream.memcpy_htod(&c.v[..], &mut self.v).unwrap();
            if let Some(a) = &c.a {
                stream.memcpy_htod(&a[..], &mut self.a).unwrap();
            }
        }
        let (y, u, v, a, has_a) = match f {
            Frame::Cpu(c) => (&self.y, &self.u, &self.v, &self.a, c.a.is_some()),
            Frame::Gpu(g) => (
                &*g.y,
                &*g.u,
                &*g.v,
                g.a.as_deref().unwrap_or(&self.a),
                g.a.is_some(),
            ),
        };
        let has_a = has_a as i32;
        let (w, h) = (f.width() as i32, f.height() as i32);
        let mut b = stream.launch_builder(cuda_fn);
        b.arg(y)
            .arg(u)
            .arg(v)
            .arg(a)
            .arg(&has_a)
            .arg(&w)
            .arg(&h)
            .arg(&out_y)
            .arg(&y_pitch)
            .arg(&out_uv)
            .arg(&uv_pitch);
        unsafe { b.launch(LaunchConfig::for_num_elems((w / 2 * (h / 2)) as u32)) }.unwrap();
        // NVENC reads the frame on its own, so it has to be finished before we hand it over
        stream.synchronize().unwrap();
        return out;
    }
}

impl Drop for GpuEncode {
    fn drop(&mut self) {
        unsafe { ffi::av_buffer_unref(&mut self.frames) };
    }
}

//these two should be GPU kernels
/// Blends `value` over `background` by `alpha` (0 = all background, 255 = all value).
fn blend(value: u8, background: u8, alpha: u8) -> u8 {
    let (v, b, a) = (value as u32, background as u32, alpha as u32);
    return ((b * (255 - a) + v * a + 127) / 255) as u8;
}

/// Composites a frame with alpha onto black, so the encoder gets a fully opaque frame.
fn flatten(mut f: CpuFrame) -> CpuFrame {
    let Some(alpha) = f.a.take() else {
        return f;
    };
    // nothing is transparent, so there's nothing to blend
    if alpha.iter().all(|&a| a == 255) {
        return f;
    }
    // most pixels are fully opaque or fully transparent, so skip the blend math for those
    let apply = |value: &mut u8, background: u8, a: u8| match a {
        255 => {}
        0 => *value = background,
        _ => *value = blend(*value, background, a),
    };
    for (y, &a) in Arc::make_mut(&mut f.y).iter_mut().zip(alpha.iter()) {
        apply(y, 16, a);
    }
    // each U/V sample covers two luma pixels, so use the average of their alphas
    let w = f.width as usize;
    let chroma_w = w / 2;
    for ((alpha_row, u_row), v_row) in alpha
        .chunks_exact(w)
        .zip(Arc::make_mut(&mut f.u).chunks_exact_mut(chroma_w))
        .zip(Arc::make_mut(&mut f.v).chunks_exact_mut(chroma_w))
    {
        for ((pair, u), v) in alpha_row.chunks_exact(2).zip(u_row).zip(v_row) {
            let a = ((pair[0] as u32 + pair[1] as u32 + 1) / 2) as u8;
            apply(u, 128, a);
            apply(v, 128, a);
        }
    }
    return f;
}

/// Writes a 4:2:2 frame into a 4:2:0 ffmpeg frame: luma is copied as-is and each
/// output chroma row is the average of the two 4:2:2 chroma rows it covers.
fn write_420(f: &CpuFrame, dst: &mut Video) {
    let w = f.width as usize;
    let cw = w / 2;

    let stride = dst.stride(0);
    let y_dst = dst.data_mut(0);
    for (src, out) in f.y.chunks_exact(w).zip(y_dst.chunks_mut(stride)) {
        out[..w].copy_from_slice(src);
    }

    for (plane, src) in [(1, &f.u), (2, &f.v)] {
        let stride = dst.stride(plane);
        let out = dst.data_mut(plane);
        for (pair, out_row) in src.chunks_exact(2 * cw).zip(out.chunks_mut(stride)) {
            let (top, bottom) = pair.split_at(cw);
            for ((o, &a), &b) in out_row[..cw].iter_mut().zip(top).zip(bottom) {
                *o = ((a as u16 + b as u16 + 1) >> 1) as u8;
            }
        }
    }
}

fn open_encoder(
    codec: ffmpeg::Codec,
    w: u32,
    h: u32,
    fps: Rational,
    global_header: bool,
    // a pool of CUDA frames to encode from; without one the encoder takes YUV420P from host memory
    hw_frames: Option<*mut ffi::AVBufferRef>,
) -> Result<encoder::video::Encoder, ffmpeg::Error> {
    let mut enc = codec::context::Context::new_with_codec(codec)
        .encoder()
        .video()?;
    enc.set_width(w);
    enc.set_height(h);
    match hw_frames {
        Some(frames) => {
            enc.set_format(Pixel::CUDA);
            unsafe { (*enc.as_mut_ptr()).hw_frames_ctx = ffi::av_buffer_ref(frames) };
        }
        None => enc.set_format(Pixel::YUV420P),
    }
    enc.set_time_base(fps.invert());
    enc.set_frame_rate(Some(fps));
    if global_header {
        enc.set_flags(codec::Flags::GLOBAL_HEADER);
    }

    let mut opts = Dictionary::new();
    if codec.name().ends_with("_nvenc") {
        opts.set("preset", "p5"); // p1 (fastest) .. p7 (best quality)
        opts.set("tune", "hq");
        opts.set("rc", "vbr");
        opts.set("cq", "19"); // NVENC's stand-in for crf
        opts.set("b", "0"); // without this, cq is capped by a default bitrate
        opts.set("bf", "2");
        opts.set("spatial-aq", "1");
    } else {
        opts.set("preset", "medium");
        opts.set("crf", "18");
    }
    return enc.open_as_with(codec, opts);
}

impl Output {
    pub fn run(&mut self) {
        let t0 = Instant::now();
        let mut input_us = 0;
        ffmpeg::init().unwrap();
        let fps = self.config.fps;
        assert_eq!(
            self.input_plan.fps(),
            fps,
            "the input's fps doesn't match the project's fps"
        );

        let (w, h) = (self.config.width, self.config.height);
        assert!(w % 2 == 0 && h % 2 == 0, "the project size must be even");

        // this thread encodes; of the rest, a sixth decode whichever sources need frames and the
        // others each take the next output frame and render it on their own stream
        let ctx = self.stream.context().clone();
        let mut files = vec![];
        let build_stream = ctx.new_stream().unwrap();
        let exec = Exec::build(&self.input_plan, &mut files, &build_stream);
        // the blur weights are read on every worker's stream, so they have to be uploaded first
        build_stream.synchronize().unwrap();
        let threads = thread::available_parallelism()
            .map_or(2, |n| n.get())
            .saturating_sub(1)
            .max(2);
        let decoders = (threads / 6).max(1);
        let workers = (threads - decoders).max(1);
        let sources: Vec<Source> = files.iter().map(|_| Source(Mutex::new(None))).collect();
        let shared = Shared {
            state: Mutex::new(State {
                caches: files.iter().map(|_| Cache::default()).collect(),
                next_claim: 0,
                head: 0,
                stop: false,
            }),
            changed: Condvar::new(),
            rendered: Mutex::new(BTreeMap::new()),
            finished: Condvar::new(),
            failed: AtomicBool::new(false),
            total: self.input_plan.frame_count(),
            window: (2 * workers as u64).max(25),
        };
        let kernels = self.kernels.clone();

        thread::scope(|scope| {
            let (shared, exec, ctx, kernels) = (&shared, &exec, &ctx, &kernels);
            let (files, sources) = (&files, &sources);
            for _ in 0..decoders {
                scope.spawn(move || decode(shared, sources, files, ctx, kernels));
            }
            for _ in 0..workers {
                scope.spawn(move || work(shared, exec, ctx, kernels));
            }
            let _abort = Abort(shared);
            let mut taken = 0;

            #[cfg(feature = "instrument")]
            let t = Instant::now();
            let t1 = Instant::now();
            let first = take(shared, &mut taken).expect("no frames");
            input_us += t1.elapsed().as_micros() as u64;
            #[cfg(feature = "instrument")]
            {
                self.times.0 += t.elapsed().as_nanos();
            }

            let mut octx = format::output(&self.output_file_name).unwrap();
            let global_header = octx.format().flags().contains(format::Flags::GLOBAL_HEADER);

            let time_base = fps.invert();
            // NVENC fed straight from GPU memory if we can, otherwise any H.264 encoder fed from the host
            let mut gpu = None;
            let on_gpu = encoder::find_by_name("h264_nvenc")
                .filter(|_| self.expect_on == Processor::Gpu)
                .and_then(|c| {
                    let g = GpuEncode::new(&self.stream, w, h)?;
                    let e = open_encoder(c, w, h, fps, global_header, Some(g.frames)).ok()?;
                    gpu = Some(g);
                    Some((c, e))
                });
            let (codec, mut enc) = match on_gpu {
                Some(opened) => opened,
                None => ["h264_nvenc", "libx264"]
                    .into_iter()
                    .filter_map(encoder::find_by_name)
                    .chain(encoder::find(codec::Id::H264))
                    .find_map(|c| {
                        open_encoder(c, w, h, fps, global_header, None)
                            .ok()
                            .map(|e| (c, e))
                    })
                    .ok_or(ffmpeg::Error::EncoderNotFound)
                    .unwrap(),
            };

            let mut ost = octx.add_stream(codec).unwrap();
            ost.set_parameters(&enc);
            octx.write_header().unwrap();

            // The muxer may change the stream time base during write_header, so read it afterwards
            let stream_tb = octx.stream(0).unwrap().time_base();

            // the host path's encoder input frame, reused for every frame
            let mut yuv420 = match gpu {
                Some(_) => Video::empty(),
                None => Video::new(Pixel::YUV420P, w, h),
            };

            let mut next = Some(first);
            let mut i = 0;
            while let Some(frame) = next {
                assert!(
                    frame.width() == w && frame.height() == h,
                    "frame {} is {}x{} but the project is {}x{}",
                    i,
                    frame.width(),
                    frame.height(),
                    w,
                    h
                );
                #[cfg(feature = "instrument")]
                let t = Instant::now();
                let mut on_gpu;
                let to_send = match gpu.as_mut() {
                    Some(g) => {
                        on_gpu = g.write(&self.cuda_fn, &self.stream, &frame);
                        &mut on_gpu
                    }
                    None => {
                        let frame = flatten(self.pool.to_cpu(frame));
                        // the encoder may still hold a reference to last frame's buffers; if so this gives us fresh ones
                        unsafe {
                            assert!(ffi::av_frame_make_writable(yuv420.as_mut_ptr()) >= 0);
                        }
                        write_420(&frame, &mut yuv420);
                        &mut yuv420
                    }
                };
                #[cfg(feature = "instrument")]
                {
                    self.times.1 += t.elapsed().as_nanos();
                }
                to_send.set_pts(Some(i as i64));
                #[cfg(feature = "instrument")]
                let t = Instant::now();
                enc.send_frame(to_send).unwrap();
                self.drain(&mut enc, &mut octx, time_base, stream_tb);
                #[cfg(feature = "instrument")]
                {
                    self.times.2 += t.elapsed().as_nanos();
                }
                i += 1;
                if let Some((every, probe)) = self.probe.as_mut() {
                    if i % *every == 0 {
                        let t1 = Instant::now();
                        self.probe_samples.push(probe());
                        input_us += t1.elapsed().as_micros() as u64;
                    }
                }
                #[cfg(feature = "instrument")]
                let t = Instant::now();
                let t1 = Instant::now();
                next = take(shared, &mut taken);
                input_us += t1.elapsed().as_micros() as u64;
                #[cfg(feature = "instrument")]
                {
                    self.times.0 += t.elapsed().as_nanos();
                }
            }

            // the encoder flushes the frames it is still holding (B-frames, lookahead) here
            #[cfg(feature = "instrument")]
            let t = Instant::now();
            enc.send_eof().unwrap();
            self.drain(&mut enc, &mut octx, time_base, stream_tb);
            octx.write_trailer().unwrap();
            #[cfg(feature = "instrument")]
            {
                self.times.2 += t.elapsed().as_nanos();
            }
            self.time.0 += (t0.elapsed().as_micros() as u64).saturating_sub(input_us);
            self.time.1 += i;

            shared.state.lock().unwrap().stop = true;
            shared.changed.notify_all();
        });
    }

    fn drain(
        &self,
        enc: &mut encoder::video::Encoder,
        octx: &mut format::context::Output,
        enc_tb: Rational,
        stream_tb: Rational,
    ) {
        let mut packet = Packet::empty();
        while enc.receive_packet(&mut packet).is_ok() {
            packet.set_stream(0);
            packet.rescale_ts(enc_tb, stream_tb);
            packet.write_interleaved(octx).unwrap();
        }
    }
    pub fn new(
        output_file_name: &str,
        input_node: Node,
        input_plan: Arc<Plan>,
        config: ProjectConfig,
        kernels: Kernels,
        stream: Arc<CudaStream>,
        expect_on: Processor,
    ) -> Output {
        return Output {
            output_file_name: output_file_name.to_string(),
            input_node: Box::new(input_node),
            input_plan,
            hash: 0,
            config,
            cuda_fn: kernels.to_nv12.clone(),
            kernels,
            pool: PinnedPool::new(stream.clone()),
            expect_on,
            stream,
            time: Timings(0, 0),
            probe: None,
            probe_samples: vec![],
            #[cfg(feature = "instrument")]
            times: (0, 0, 0),
        };
    }
}
impl BlankNode for Output {
    fn fps(&mut self) -> Rational {
        return self.input_node.fps();
    }
    fn frame_count(&mut self) -> u64 {
        return self.input_node.frame_count();
    }
    fn next_frame(&mut self) -> Option<Frame> {
        return None;
    }
    fn time(&self) -> Timings {
        return self.time.clone();
    }
    fn previous_nodes(&self) -> Vec<&Node> {
        return vec![&*self.input_node];
    }
    fn reset(&mut self) {
        self.input_node.reset();
    }
    fn get_hash(&self) -> HashOutput {
        return self.hash;
    }
    fn node_hash(&mut self) {
        self.input_node.node_hash();
        let mut h = DefaultHasher::new();
        self.input_node.get_hash().hash(&mut h);
        self.config.hash(&mut h);
        self.hash = h.finish();
    }
}

/// A plan reduced to index arithmetic: output frame k of a node is a function of k alone.
enum Exec {
    Load(usize),
    /// (first output frame of the input, input)
    Concat(Vec<(u64, Exec)>),
    /// frame k is the input's frame k + start (trim and split)
    Shift(Box<Exec>, u64),
    /// frame k is the input's frame floor(k * num / den)
    Fps(Box<Exec>, u128, u128),
    ColorChange(Box<Exec>, f32),
    SaturationChange(Box<Exec>, f32),
    Transform(Box<Exec>, TransformConfig),
    Crop(Box<Exec>, (usize, usize, usize, usize)),
    Blur(Box<Exec>, BlurWeights),
    /// (bottom, top, bottom frames, top frames)
    Pancake(Box<Exec>, Box<Exec>, u64, u64),
    Transition {
        a: Box<Exec>,
        b: Box<Exec>,
        kind: TransitionKind,
        start: u64,
        a_len: u64,
        b_len: u64,
        blended: u64,
    },
}

enum Phase {
    A(u64),
    B(u64),
    Blend(u64, u64, f32),
}

impl Exec {
    /// Every load becomes its own source, the same way `to_graph` gives each use of a load its own node.
    fn build(plan: &Arc<Plan>, files: &mut Vec<String>, stream: &Arc<CudaStream>) -> Exec {
        if let Plan::Load { file, .. } = &**plan {
            files.push(file.clone());
            return Exec::Load(files.len() - 1);
        }
        let mut sub = |p: &Arc<Plan>| Box::new(Exec::build(p, files, stream));
        return match &**plan {
            Plan::Load { .. } => unreachable!(),
            Plan::Output { .. } => panic!("an output can only be the root of a plan"),
            Plan::Concat { inputs, .. } => {
                let mut offset = 0;
                let mut parts = vec![];
                for i in inputs {
                    parts.push((offset, *sub(i)));
                    offset += i.frame_count();
                }
                Exec::Concat(parts)
            }
            Plan::Trim { input, start, .. } => {
                Exec::Shift(sub(input), frames_at(*start, input.fps()))
            }
            Plan::Split {
                input, at, side, ..
            } => {
                let start = match side {
                    Side::First => 0,
                    Side::Second => frames_at(*at as usize, input.fps()),
                };
                Exec::Shift(sub(input), start)
            }
            Plan::FpsChange { input, target, .. } => {
                let src = input.fps();
                Exec::Fps(
                    sub(input),
                    src.numerator() as u128 * target.denominator() as u128,
                    src.denominator() as u128 * target.numerator() as u128,
                )
            }
            Plan::ColorChange {
                input, strength, ..
            } => Exec::ColorChange(sub(input), *strength),
            Plan::SaturationChange { input, factor, .. } => {
                Exec::SaturationChange(sub(input), *factor)
            }
            Plan::Transform { input, config, .. } => Exec::Transform(sub(input), *config),
            Plan::Crop {
                input,
                left_x,
                left_y,
                right_x,
                right_y,
                ..
            } => Exec::Crop(sub(input), (*left_x, *left_y, *right_x, *right_y)),
            Plan::Blur { input, sigma, .. } => {
                Exec::Blur(sub(input), BlurWeights::new(stream, *sigma))
            }
            Plan::Pancake { bottom, top, .. } => Exec::Pancake(
                sub(bottom),
                sub(top),
                bottom.frame_count(),
                top.frame_count(),
            ),
            Plan::Transition {
                a, b, kind, seconds, ..
            } => {
                let a_len = a.frame_count();
                let blended = frames_at(*seconds, plan.fps()).min(a_len);
                Exec::Transition {
                    a: sub(a),
                    b: sub(b),
                    kind: *kind,
                    start: a_len - blended,
                    a_len,
                    b_len: b.frame_count(),
                    blended,
                }
            }
        };
    }

    /// The concat input that output frame `k` comes from, and where that input starts.
    fn locate(parts: &[(u64, Exec)], k: u64) -> &(u64, Exec) {
        return &parts[parts.partition_point(|(offset, _)| *offset <= k) - 1];
    }

    /// Same frames as the transition node: `a` until the blend, then both, then `b`.
    fn phase(k: u64, start: u64, a_len: u64, b_len: u64, blended: u64) -> Phase {
        if k < start {
            return Phase::A(k);
        }
        if k >= a_len {
            return Phase::B(k - start);
        }
        if k - start >= b_len {
            return Phase::A(k);
        }
        let progress = ((k + 1 - start) as f32 / (blended + 1) as f32).min(1.0);
        return Phase::Blend(k, k - start, progress);
    }

    /// Adds every (source, source frame) that output frame `k` reads to `out`.
    fn needs(&self, k: u64, out: &mut Vec<(usize, u64)>) {
        match self {
            Exec::Load(s) => out.push((*s, k)),
            Exec::Concat(parts) => {
                let (offset, input) = Exec::locate(parts, k);
                input.needs(k - offset, out);
            }
            Exec::Shift(input, start) => input.needs(k + start, out),
            Exec::Fps(input, num, den) => input.needs((k as u128 * num / den) as u64, out),
            Exec::ColorChange(input, _)
            | Exec::SaturationChange(input, _)
            | Exec::Transform(input, _)
            | Exec::Crop(input, _)
            | Exec::Blur(input, _) => input.needs(k, out),
            Exec::Pancake(bottom, top, bottom_len, top_len) => {
                match (k < *bottom_len, k < *top_len) {
                    (true, true) => {
                        bottom.needs(k, out);
                        top.needs(k, out);
                    }
                    (false, true) => top.needs(k, out),
                    _ => bottom.needs(k, out),
                }
            }
            Exec::Transition {
                a,
                b,
                start,
                a_len,
                b_len,
                blended,
                ..
            } => match Exec::phase(k, *start, *a_len, *b_len, *blended) {
                Phase::A(i) => a.needs(i, out),
                Phase::B(j) => b.needs(j, out),
                Phase::Blend(i, j, _) => {
                    a.needs(i, out);
                    b.needs(j, out);
                }
            },
        }
    }

    /// Renders output frame `k` on the worker's stream; None if the render is being stopped.
    fn eval(&self, k: u64, w: &mut Worker) -> Option<GpuFrame> {
        return Some(match self {
            Exec::Load(s) => {
                let (f, ready) = w.fetch(*s, k)?;
                // the decode stream's copy has to land before this stream reads it
                w.stream.wait(&ready).unwrap();
                f
            }
            Exec::Concat(parts) => {
                let (offset, input) = Exec::locate(parts, k);
                input.eval(k - offset, w)?
            }
            Exec::Shift(input, start) => input.eval(k + start, w)?,
            Exec::Fps(input, num, den) => input.eval((k as u128 * num / den) as u64, w)?,
            Exec::ColorChange(input, strength) => {
                let f = input.eval(k, w)?;
                color_change(&w.stream, &w.kernels.color_change, *strength, &f)
            }
            Exec::SaturationChange(input, factor) => {
                let f = input.eval(k, w)?;
                saturation_change(&w.stream, &w.kernels.saturation, *factor, &f)
            }
            Exec::Transform(input, config) => {
                let f = input.eval(k, w)?;
                transform(&w.stream, &w.kernels.transform, config, &f)
            }
            Exec::Crop(input, window) => {
                let f = input.eval(k, w)?;
                crop(&w.stream, &w.kernels.crop, *window, &f)
            }
            Exec::Blur(input, weights) => {
                let f = input.eval(k, w)?;
                blur(&w.stream, &w.kernels.blur, weights, &f)
            }
            Exec::Pancake(bottom, top, bottom_len, top_len) => {
                match (k < *bottom_len, k < *top_len) {
                    (true, true) => {
                        let bot = bottom.eval(k, w)?;
                        let top = top.eval(k, w)?;
                        let opaque = opaque_plane(&w.stream, &mut w.opaque, bot.y.len());
                        pancake(&w.stream, &w.kernels.pancake, opaque, &bot, &top)
                    }
                    (false, true) => top.eval(k, w)?,
                    _ => bottom.eval(k, w)?,
                }
            }
            Exec::Transition {
                a,
                b,
                kind,
                start,
                a_len,
                b_len,
                blended,
            } => match Exec::phase(k, *start, *a_len, *b_len, *blended) {
                Phase::A(i) => a.eval(i, w)?,
                Phase::B(j) => b.eval(j, w)?,
                Phase::Blend(i, j, progress) => {
                    let fa = a.eval(i, w)?;
                    let fb = b.eval(j, w)?;
                    let opaque = opaque_plane(&w.stream, &mut w.opaque, fa.y.len());
                    transition::blend(
                        &w.stream,
                        &w.kernels.transition,
                        opaque,
                        *kind,
                        progress,
                        &fa,
                        &fb,
                    )
                }
            },
        });
    }
}

/// Decoded frames of one source. Each source is read in order, so once no claimed output frame
/// needs a frame below `floor`, nothing ever will again.
#[derive(Default)]
struct Cache {
    /// each frame with the event that fires once its copy off the decoder is done
    frames: BTreeMap<u64, (GpuFrame, Arc<CudaEvent>)>,
    decoded: u64,
    /// decode until this many frames are out
    wanted: u64,
    /// source frame -> claimed output frames still reading it
    needs: BTreeMap<u64, usize>,
    last_need: u64,
    eof: bool,
    /// the last decoded frame, repeated if the source ends before its header said it would
    last: Option<(GpuFrame, Arc<CudaEvent>)>,
    /// a decode thread is working on this source right now
    busy: bool,
}

/// A source's decoder, shared between decode threads; only the thread holding the source's
/// `busy` flag touches it.
struct Source(Mutex<Option<Load>>);
// Load holds raw ffmpeg/cuvid pointers. One thread uses a given Load at a time, and cuvid binds
// its own CUDA context per call, so moving it between threads is sound.
unsafe impl Sync for Source {}
unsafe impl Send for Source {}

/// Frames a decode thread takes from one source before letting another thread have a turn.
const BATCH: u64 = 4;
/// How far ahead of the decoder a source's next needed frame must be before seeking beats
/// decoding forward to it.
const SEEK_AFTER: u64 = 60;

impl Cache {
    fn floor(&self) -> u64 {
        return self.needs.keys().next().copied().unwrap_or(self.last_need);
    }
    fn evict(&mut self) {
        let floor = self.floor();
        self.frames = self.frames.split_off(&floor);
    }
}

struct State {
    caches: Vec<Cache>,
    next_claim: u64,
    /// the next output frame the encoder will take
    head: u64,
    stop: bool,
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
    rendered: Mutex<BTreeMap<u64, GpuFrame>>,
    finished: Condvar,
    failed: AtomicBool,
    total: u64,
    /// output frames that can be claimed past the encoder's head
    window: u64,
}

/// Stops the render if the thread holding it panics, so no other thread waits on it forever.
struct Abort<'a>(&'a Shared);

impl Drop for Abort<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.failed.store(true, Ordering::SeqCst);
            if let Ok(mut st) = self.0.state.lock() {
                st.stop = true;
            }
            self.0.changed.notify_all();
            self.0.finished.notify_all();
        }
    }
}

/// The next output frame in order, waiting for whichever worker is rendering it.
fn take(shared: &Shared, taken: &mut u64) -> Option<Frame> {
    if *taken >= shared.total {
        return None;
    }
    let frame = {
        let mut rendered = shared.rendered.lock().unwrap();
        loop {
            if let Some(f) = rendered.remove(taken) {
                break f;
            }
            assert!(
                !shared.failed.load(Ordering::SeqCst),
                "a render thread panicked"
            );
            rendered = shared
                .finished
                .wait_timeout(rendered, Duration::from_millis(100))
                .unwrap()
                .0;
        }
    };
    *taken += 1;
    shared.state.lock().unwrap().head = *taken;
    shared.changed.notify_all();
    return Some(Frame::Gpu(frame));
}

struct Worker<'a> {
    stream: Arc<CudaStream>,
    kernels: &'a Kernels,
    shared: &'a Shared,
    opaque: Option<CudaSlice<u8>>,
}

impl Worker<'_> {
    fn fetch(&self, s: usize, i: u64) -> Option<(GpuFrame, Arc<CudaEvent>)> {
        let mut st = self.shared.state.lock().unwrap();
        loop {
            if st.stop {
                return None;
            }
            let c = &st.caches[s];
            if let Some(f) = c.frames.get(&i) {
                return Some(f.clone());
            }
            assert!(
                i >= c.decoded,
                "frame {i} of source {s} was dropped before it was used"
            );
            if c.eof {
                return Some(c.last.clone().expect("a source with no frames"));
            }
            st = self.shared.changed.wait(st).unwrap();
        }
    }
}

/// Claims output frames in order, renders each on this thread's stream and hands it to the encoder.
fn work(shared: &Shared, exec: &Exec, ctx: &Arc<CudaContext>, kernels: &Kernels) {
    let _abort = Abort(shared);
    ctx.bind_to_thread().unwrap();
    let mut w = Worker {
        stream: ctx.new_stream().unwrap(),
        kernels,
        shared,
        opaque: None,
    };
    loop {
        let (k, needs) = {
            let mut st = shared.state.lock().unwrap();
            loop {
                if st.stop || st.next_claim >= shared.total {
                    return;
                }
                if st.next_claim < st.head + shared.window {
                    break;
                }
                st = shared.changed.wait(st).unwrap();
            }
            let k = st.next_claim;
            st.next_claim += 1;
            let mut needs = vec![];
            exec.needs(k, &mut needs);
            for &(s, i) in &needs {
                let c = &mut st.caches[s];
                *c.needs.entry(i).or_default() += 1;
                c.wanted = c.wanted.max(i + 1);
                c.last_need = c.last_need.max(i);
            }
            shared.changed.notify_all();
            (k, needs)
        };
        let Some(frame) = exec.eval(k, &mut w) else {
            return;
        };
        // the frame goes to another thread and its sources get freed, so nothing may still be reading them
        w.stream.synchronize().unwrap();
        {
            let mut st = shared.state.lock().unwrap();
            for (s, i) in needs {
                let c = &mut st.caches[s];
                let n = c.needs.get_mut(&i).unwrap();
                *n -= 1;
                if *n == 0 {
                    c.needs.remove(&i);
                }
                c.evict();
            }
        }
        shared.rendered.lock().unwrap().insert(k, frame);
        shared.finished.notify_all();
    }
}

/// Decodes every source in order, as far ahead as the claimed output frames need.
fn decode(
    shared: &Shared,
    sources: &[Source],
    files: &[String],
    ctx: &Arc<CudaContext>,
    kernels: &Kernels,
) {
    let _abort = Abort(shared);
    ctx.bind_to_thread().unwrap();
    loop {
        let s = {
            let mut st = shared.state.lock().unwrap();
            loop {
                if st.stop {
                    return;
                }
                // the free source with the least decoded past what is needed goes first
                let pick = st
                    .caches
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| !c.busy && !c.eof && c.decoded < c.wanted)
                    .min_by_key(|(_, c)| c.decoded.saturating_sub(c.floor()))
                    .map(|(s, _)| s);
                if let Some(s) = pick {
                    st.caches[s].busy = true;
                    break s;
                }
                st = shared.changed.wait(st).unwrap();
            }
        };
        let mut slot = sources[s].0.lock().unwrap();
        // each source has its own stream, so it can move between decode threads
        let load = slot.get_or_insert_with(|| {
            Load::new(
                &files[s],
                kernels.nv12_to_422.clone(),
                ctx.new_stream().unwrap(),
                Processor::Gpu,
            )
        });
        for _ in 0..BATCH {
            // nothing below the lowest needed frame will ever be read; jump instead of decoding to it
            let jump_to = {
                let st = shared.state.lock().unwrap();
                let c = &st.caches[s];
                let floor = c.floor();
                (floor > c.decoded + SEEK_AFTER).then_some(floor)
            };
            if let Some(target) = jump_to {
                load.seek(target);
                shared.state.lock().unwrap().caches[s].decoded = target;
            }
            let f = load.next_frame();
            let mut st = shared.state.lock().unwrap();
            let c = &mut st.caches[s];
            match f {
                Some(Frame::Gpu(g)) => {
                    let ready = Arc::new(load.stream().record_event(None).unwrap());
                    let i = c.decoded;
                    c.decoded += 1;
                    if i >= c.floor() {
                        c.frames.insert(i, (g.clone(), ready.clone()));
                    }
                    c.last = Some((g, ready));
                }
                Some(Frame::Cpu(_)) => panic!("a load set to output on the GPU gave a CPU frame"),
                None => c.eof = true,
            }
            let more = !c.eof && c.decoded < c.wanted;
            drop(st);
            shared.changed.notify_all();
            if !more {
                break;
            }
        }
        drop(slot);
        shared.state.lock().unwrap().caches[s].busy = false;
        shared.changed.notify_all();
    }
}

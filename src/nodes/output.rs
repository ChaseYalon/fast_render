use crate::nodes::load::cuda_device;
use crate::nodes::{
    BlankNode, CpuFrame, Frame, HashOutput, Node, PinnedPool, Processor, node::Timings,
};
use crate::project::ProjectConfig;
use cudarc::driver::{
    CudaEvent, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, sys,
};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Instant;

use ffmpeg::{
    Dictionary, Packet, Rational, codec, encoder, ffi, format, format::Pixel,
    util::frame::video::Video,
};
use ffmpeg_next as ffmpeg;

/// Frames that can wait between the graph and the encoder.
const ENCODE_AHEAD: usize = 4;

#[derive(Clone, Copy)]
pub struct EncodeSettings {
    pub quality: u8,
    pub b_frames: u8,
}

#[derive(Clone, Copy)]
pub enum EncoderType {
    Nvenc,
    X264,
}

impl EncodeSettings {
    pub fn encoder_options(&self, encoder: EncoderType) -> (&'static str, Dictionary<'static>) {
        let mut opts = Dictionary::new();
        opts.set("bf", &self.b_frames.to_string());
        match encoder {
            EncoderType::Nvenc => {
                opts.set("preset", "p5");
                opts.set("tune", "hq");
                opts.set("rc", "vbr");
                opts.set("cq", &self.quality.to_string());
                opts.set("b", "0");
                opts.set("spatial-aq", "1");
                return ("h264_nvenc", opts);
            }
            EncoderType::X264 => {
                opts.set("preset", "medium");
                opts.set("crf", &self.quality.to_string());
                return ("libx264", opts);
            }
        }
    }
}

pub struct Output {
    pub(crate) output_file_name: String,
    pub(crate) input_node: Box<Node>,
    hash: HashOutput,
    pub(crate) config: ProjectConfig,
    settings: EncodeSettings,
    cuda_fn: CudaFunction,
    /// the graph's stream
    stream: Arc<CudaStream>,
    encode_stream: Arc<CudaStream>,
    encode_pool: PinnedPool,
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
    kind: EncoderType,
    settings: &EncodeSettings,
    w: u32,
    h: u32,
    fps: Rational,
    global_header: bool,
    // a pool of CUDA frames to encode from; without one the encoder takes YUV420P from host memory
    hw_frames: Option<*mut ffi::AVBufferRef>,
) -> Result<(ffmpeg::Codec, encoder::video::Encoder), ffmpeg::Error> {
    let (name, opts) = settings.encoder_options(kind);
    let codec = encoder::find_by_name(name).ok_or(ffmpeg::Error::EncoderNotFound)?;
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
    return Ok((codec, enc.open_as_with(codec, opts)?));
}

fn drain(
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

impl Output {
    /// Pulls frames through the graph on this thread and hands them to an encode thread, which
    /// converts and encodes them while the graph works on the next ones.
    pub fn run(&mut self) {
        ffmpeg::init().unwrap();
        let fps = self.config.fps;
        assert_eq!(
            self.input_node.fps(),
            fps,
            "the input's fps doesn't match the project's fps"
        );
        let (w, h) = (self.config.width, self.config.height);
        assert!(w % 2 == 0 && h % 2 == 0, "the project size must be even");
        let total = self.input_node.frame_count();
        assert!(total > 0, "no frames");

        let (tx, rx) = mpsc::sync_channel::<(Frame, CudaEvent)>(ENCODE_AHEAD);
        // events come back once the encode stream has waited on them, so a few cover the whole run
        let (spare_tx, spare_rx) = mpsc::channel::<CudaEvent>();
        let file = &self.output_file_name;
        let (settings, to_nv12, expect_on) = (&self.settings, &self.cuda_fn, self.expect_on);
        let (encode_stream, encode_pool) = (&self.encode_stream, &mut self.encode_pool);
        let (input, stream) = (&mut self.input_node, &self.stream);
        let (probe, probe_samples) = (&mut self.probe, &mut self.probe_samples);

        let (own_us, _pull_ns, _convert_ns, _encode_ns) = thread::scope(|s| {
            let encoding = s.spawn(move || {
                encode_stream.context().bind_to_thread().unwrap();
                let t0 = Instant::now();
                let mut waiting_us = 0;
                let mut octx = format::output(file).unwrap();
                let global_header = octx.format().flags().contains(format::Flags::GLOBAL_HEADER);
                let time_base = fps.invert();

                // NVENC fed straight from GPU memory if we can, otherwise an encoder fed from the host
                let mut gpu = None;
                let on_gpu = (expect_on == Processor::Gpu)
                    .then(|| GpuEncode::new(encode_stream, w, h))
                    .flatten()
                    .and_then(|g| {
                        let opened = open_encoder(
                            EncoderType::Nvenc,
                            settings,
                            w,
                            h,
                            fps,
                            global_header,
                            Some(g.frames),
                        )
                        .ok()?;
                        gpu = Some(g);
                        return Some(opened);
                    });
                let (codec, mut enc) = match on_gpu {
                    Some(opened) => opened,
                    None => [EncoderType::Nvenc, EncoderType::X264]
                        .into_iter()
                        .find_map(|kind| {
                            open_encoder(kind, settings, w, h, fps, global_header, None).ok()
                        })
                        .expect("no H.264 encoder"),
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
                let (mut convert_ns, mut encode_ns) = (0, 0);
                let mut i = 0;
                loop {
                    let t = Instant::now();
                    let Ok((frame, ready)) = rx.recv() else {
                        break;
                    };
                    waiting_us += t.elapsed().as_micros() as u64;
                    let t = Instant::now();
                    encode_stream.wait(&ready).unwrap();
                    let _ = spare_tx.send(ready);
                    let mut on_gpu;
                    let to_send = match gpu.as_mut() {
                        Some(g) => {
                            on_gpu = g.write(to_nv12, encode_stream, &frame);
                            &mut on_gpu
                        }
                        None => {
                            let frame = flatten(encode_pool.to_cpu(frame));
                            // the encoder may still hold a reference to last frame's buffers; if so this gives us fresh ones
                            unsafe {
                                assert!(ffi::av_frame_make_writable(yuv420.as_mut_ptr()) >= 0);
                            }
                            write_420(&frame, &mut yuv420);
                            &mut yuv420
                        }
                    };
                    convert_ns += t.elapsed().as_nanos();
                    to_send.set_pts(Some(i));
                    let t = Instant::now();
                    enc.send_frame(to_send).unwrap();
                    drain(&mut enc, &mut octx, time_base, stream_tb);
                    encode_ns += t.elapsed().as_nanos();
                    i += 1;
                }

                // the encoder flushes the frames it is still holding (B-frames, lookahead) here
                let t = Instant::now();
                enc.send_eof().unwrap();
                drain(&mut enc, &mut octx, time_base, stream_tb);
                octx.write_trailer().unwrap();
                encode_ns += t.elapsed().as_nanos();
                let own_us = (t0.elapsed().as_micros() as u64).saturating_sub(waiting_us);
                return (own_us, convert_ns, encode_ns);
            });

            let mut pull_ns = 0;
            for k in 0..total {
                let t = Instant::now();
                let frame = input.frame(k);
                let ready = match spare_rx.try_recv() {
                    Ok(e) => e,
                    Err(_) => stream.context().new_event(None).unwrap(),
                };
                ready.record(stream).unwrap();
                pull_ns += t.elapsed().as_nanos();
                assert!(
                    frame.width() == w && frame.height() == h,
                    "frame {} is {}x{} but the project is {}x{}",
                    k,
                    frame.width(),
                    frame.height(),
                    w,
                    h
                );
                // the encode thread hung up, so it panicked; join below reports why
                if tx.send((frame, ready)).is_err() {
                    break;
                }
                if let Some((every, sample)) = probe.as_mut() {
                    if (k + 1) % *every as u64 == 0 {
                        probe_samples.push(sample());
                    }
                }
            }
            drop(tx);
            let (own_us, convert_ns, encode_ns) = encoding.join().unwrap();
            return (own_us, pull_ns, convert_ns, encode_ns);
        });

        #[cfg(feature = "instrument")]
        {
            self.times.0 += _pull_ns;
            self.times.1 += _convert_ns;
            self.times.2 += _encode_ns;
        }
        self.time.0 += own_us;
        self.time.1 += total as u32;
    }

    pub fn new(
        output_file_name: &str,
        input_node: Node,
        config: ProjectConfig,
        settings: EncodeSettings,
        cuda_fn: CudaFunction,
        stream: Arc<CudaStream>,
        expect_on: Processor,
    ) -> Output {
        let encode_stream = stream.context().new_stream().unwrap();
        return Output {
            output_file_name: output_file_name.to_string(),
            input_node: Box::new(input_node),
            hash: 0,
            config,
            settings,
            cuda_fn,
            encode_pool: PinnedPool::new(encode_stream.clone()),
            encode_stream,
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
    fn frame(&mut self, _k: u64) -> Frame {
        panic!("output writes to disk, it has no frames to give");
    }
    fn time(&self) -> Timings {
        return self.time.clone();
    }
    fn previous_nodes(&self) -> Vec<&Node> {
        return vec![&*self.input_node];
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

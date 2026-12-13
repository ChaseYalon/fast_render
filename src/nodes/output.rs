use crate::nodes::load::cuda_device;
use crate::nodes::{
    BlankNode, CpuFrame, Frame, HashOutput, Node, PinnedPool, Processor, node::Timings,
};
use crate::project::ProjectConfig;
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, sys};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;

use ffmpeg::{
    Dictionary, Packet, Rational, codec, encoder, ffi, format, format::Pixel,
    util::frame::video::Video,
};
use ffmpeg_next as ffmpeg;

pub struct Output {
    pub(crate) output_file_name: String,
    pub(crate) input_node: Box<Node>,
    hash: HashOutput,
    pub(crate) config: ProjectConfig,
    cuda_fn: CudaFunction,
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
        let t1 = Instant::now();
        let input_fps = self.input_node.fps();
        input_us += t1.elapsed().as_micros() as u64;
        assert_eq!(
            input_fps, fps,
            "the input's fps doesn't match the project's fps"
        );

        let (w, h) = (self.config.width, self.config.height);
        assert!(w % 2 == 0 && h % 2 == 0, "the project size must be even");
        #[cfg(feature = "instrument")]
        let t = Instant::now();
        let t1 = Instant::now();
        let total = self.input_node.frame_count();
        assert!(total > 0, "no frames");
        let first = self.input_node.frame(0);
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
            next = (i < total as u32).then(|| self.input_node.frame(i as u64));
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
        config: ProjectConfig,
        cuda_fn: CudaFunction,
        stream: Arc<CudaStream>,
        expect_on: Processor,
    ) -> Output {
        return Output {
            output_file_name: output_file_name.to_string(),
            input_node: Box::new(input_node),
            hash: 0,
            config,
            cuda_fn,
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

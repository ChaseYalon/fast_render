use crate::nodes::{BlankNode, Frame, HashOutput, Recycler};
use ffmpeg::{
    Packet, Rational,
    format::{Pixel, input},
    media::Type,
    software::scaling::{context::Context as Scaler, flag::Flags},
    util::frame::video::Video,
};
use ffmpeg_next as ffmpeg;
use std::fs;
use std::sync::Arc;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::time::SystemTime;
use ffmpeg::codec::Id;
struct Decoding {
    ictx: ffmpeg::format::context::Input,
    decoder: ffmpeg::decoder::Video,
    scaler: Option<Scaler>,
    idx: usize,
    w: u32,
    h: u32,
    fps: Rational,
    eof: bool,
}
pub struct Load {
    pub file_path: String,
    pub hash: HashOutput,
    state: Option<Decoding>,
    planes: Recycler,
}
impl Load {
    fn open(&self) -> Decoding {
        ffmpeg::init().unwrap();

        let mut ictx = input(&self.file_path).unwrap();
        let stream = ictx.streams().best(Type::Video).expect("no video stream");
        let idx = stream.index();
        let fps = stream.avg_frame_rate();
        assert!(
            fps.numerator() > 0 && fps.denominator() > 0,
            "could not read the frame rate of {}",
            self.file_path
        );
        let params = stream.parameters();
        let name = match params.id() {
            Id::H264 => Some("h264_cuvid"),
            Id::HEVC => Some("hevc_cuvid"),
            Id::AV1 => Some("av1_cuvid"),
            Id::VP9 => Some("vp9_cuvid"),
            Id::MPEG2VIDEO => Some("mpeg2_cuvid"),
            _ => None,
        };

        let hw = name.and_then(ffmpeg::decoder::find_by_name).and_then(|codec| {
            let ctx = ffmpeg::codec::context::Context::from_parameters(params.clone()).ok()?;
            ctx.decoder().open_as(codec).ok()?.video().ok()
        });
        let decoder = match hw {
            Some(d) => {
                d
            }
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
        };
    }
    pub fn new(path: &str) -> Load {
        return Load {
            file_path: path.to_string(),
            hash: 0,
            state: None,
            planes: Recycler::default(),
        };
    }
}
impl BlankNode for Load {
    fn fps(&mut self) -> Rational {
        if self.state.is_none() {
            self.state = Some(self.open());
        }
        return self.state.as_ref().unwrap().fps;
    }
    fn next_frame(&mut self) -> Option<Frame> {
        if self.state.is_none() {
            self.state = Some(self.open());
        }
        let s = self.state.as_mut().unwrap();
        let mut decoded = Video::empty();
        let mut packet = Packet::empty();
        loop {
            if s.decoder.receive_frame(&mut decoded).is_ok() {
                let mut yuv = Video::empty();
                let (w, h) = (s.w, s.h);
                let scaler = s.scaler.get_or_insert_with(|| {
                    Scaler::get(decoded.format(), w, h, Pixel::YUV422P, w, h, Flags::BILINEAR)
                        .unwrap()
                });
                scaler.run(&decoded, &mut yuv).unwrap();

                let cw = (s.w as usize + 1) / 2;
                let planes = &mut self.planes;
                let mut copy_plane = |plane: usize, row_len: usize| -> Arc<[u8]> {
                    let (stride, data) = (yuv.stride(plane), yuv.data(plane));
                    planes.make(row_len * s.h as usize, |out| {
                        for (y, row) in out.chunks_exact_mut(row_len).enumerate() {
                            row.copy_from_slice(&data[y * stride..y * stride + row_len]);
                        }
                    })
                };
                return Some(Frame {
                    width: s.w,
                    height: s.h,
                    y: copy_plane(0, s.w as usize),
                    u: copy_plane(1, cw),
                    v: copy_plane(2, cw),
                    a: None,
                });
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
    fn reset(&mut self) {
        self.state = None;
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

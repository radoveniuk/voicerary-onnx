//! Audio input (streamed, interleaved, at the source rate) and WAV output.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};

/// The sample format ffmpeg's decoder hands to a filter; silencedetect and
/// volumedetect compare in that format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// 8- and 16-bit PCM (8-bit is widened to 16 bits).
    S16,
    /// 24- and 32-bit PCM (24-bit is shifted into the top bits).
    S32,
    /// Float PCM and lossy codecs.
    F32,
}

/// A decoder that hands out interleaved f32 blocks at the source rate.
/// Integer PCM is scaled by 1 / 2^(bits - 1), so the integer is recoverable.
pub trait Source {
    fn sample_rate(&self) -> u32;
    fn channels(&self) -> usize;
    fn kind(&self) -> Kind;
    /// Total frames if the container says so.
    fn frames_hint(&self) -> Option<u64>;
    /// Appends up to ~64k interleaved frames; returns false at the end of the stream.
    fn read(&mut self, out: &mut Vec<f32>) -> Result<bool>;
}

struct WavSource {
    reader: hound::WavReader<BufReader<File>>,
    channels: usize,
    scale: f32,
    float: bool,
    kind: Kind,
}

impl Source for WavSource {
    fn sample_rate(&self) -> u32 {
        self.reader.spec().sample_rate
    }

    fn channels(&self) -> usize {
        self.channels
    }

    fn kind(&self) -> Kind {
        self.kind
    }

    fn frames_hint(&self) -> Option<u64> {
        Some(self.reader.duration() as u64)
    }

    fn read(&mut self, out: &mut Vec<f32>) -> Result<bool> {
        let block = 65_536 * self.channels;
        let mut produced = 0;
        if self.float {
            for s in self.reader.samples::<f32>() {
                out.push(s.context("corrupt WAV data")?);
                produced += 1;
                if produced == block {
                    return Ok(true);
                }
            }
        } else {
            for s in self.reader.samples::<i32>() {
                out.push(s.context("corrupt WAV data")? as f32 * self.scale);
                produced += 1;
                if produced == block {
                    return Ok(true);
                }
            }
        }
        // a truncated last frame is dropped, as ffmpeg does
        out.truncate(out.len() - produced % self.channels);
        Ok(false)
    }
}

fn open_wav(path: &Path) -> Result<WavSource> {
    let reader = hound::WavReader::open(path).map_err(|e| anyhow!("not a readable WAV file: {e}"))?;
    let spec = reader.spec();
    if spec.channels == 0 || spec.sample_rate == 0 {
        bail!("invalid WAV header");
    }
    let float = spec.sample_format == hound::SampleFormat::Float;
    if float && spec.bits_per_sample != 32 {
        bail!("unsupported {}-bit float WAV", spec.bits_per_sample);
    }
    let kind = if float {
        Kind::F32
    } else if spec.bits_per_sample <= 16 {
        Kind::S16
    } else {
        Kind::S32
    };
    Ok(WavSource {
        channels: spec.channels as usize,
        scale: 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32,
        float,
        kind,
        reader,
    })
}

#[cfg(feature = "formats")]
mod compressed {
    use super::*;
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::{CODEC_TYPE_NULL, Decoder, DecoderOptions};
    use symphonia::core::formats::{FormatOptions, FormatReader};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    pub struct SymphoniaSource {
        format: Box<dyn FormatReader>,
        decoder: Box<dyn Decoder>,
        track: u32,
        rate: u32,
        channels: usize,
        kind: Kind,
        frames: Option<u64>,
        buf: Option<SampleBuffer<f32>>,
    }

    pub fn open(path: &Path) -> Result<SymphoniaSource> {
        let file = File::open(path)?;
        let mss = MediaSourceStream::new(Box::new(file), Default::default());
        let mut hint = Hint::new();
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(ext);
        }
        let probed = symphonia::default::get_probe()
            .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
            .map_err(|e| anyhow!("unsupported or corrupt audio file: {e}"))?;
        let format = probed.format;
        let track = format.tracks().iter().find(|t| t.codec_params.codec != CODEC_TYPE_NULL).ok_or_else(|| anyhow!("no audio track"))?;
        let rate = track.codec_params.sample_rate.ok_or_else(|| anyhow!("unknown sample rate"))?;
        let frames = track.codec_params.n_frames;
        let decoder = symphonia::default::get_codecs()
            .make(&track.codec_params, &DecoderOptions::default())
            .map_err(|e| anyhow!("unsupported codec: {e}"))?;
        let id = track.id;
        let channels = track.codec_params.channels.map_or(1, |c| c.count().max(1));
        // ffmpeg decodes FLAC to s16 / s32 and lossy codecs to float
        let kind = match track.codec_params.bits_per_sample {
            Some(b) if b <= 16 => Kind::S16,
            Some(_) => Kind::S32,
            None => Kind::F32,
        };
        Ok(SymphoniaSource { format, decoder, track: id, rate, channels, kind, frames, buf: None })
    }

    impl Source for SymphoniaSource {
        fn sample_rate(&self) -> u32 {
            self.rate
        }

        fn channels(&self) -> usize {
            self.channels
        }

        fn kind(&self) -> Kind {
            self.kind
        }

        fn frames_hint(&self) -> Option<u64> {
            self.frames
        }

        fn read(&mut self, out: &mut Vec<f32>) -> Result<bool> {
            loop {
                let packet = match self.format.next_packet() {
                    Ok(p) => p,
                    Err(symphonia::core::errors::Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(false),
                    Err(e) => return Err(anyhow!("corrupt audio stream: {e}")),
                };
                if packet.track_id() != self.track {
                    continue;
                }
                let decoded = match self.decoder.decode(&packet) {
                    Ok(d) => d,
                    Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
                    Err(e) => return Err(anyhow!("decode error: {e}")),
                };
                let spec = *decoded.spec();
                let ch = spec.channels.count().max(1);
                if ch != self.channels {
                    bail!("the channel count changes inside the stream");
                }
                if self.buf.as_ref().is_none_or(|b| b.capacity() < decoded.capacity() * ch) {
                    self.buf = Some(SampleBuffer::new(decoded.capacity() as u64, spec));
                }
                let buf = self.buf.as_mut().unwrap();
                buf.copy_interleaved_ref(decoded);
                out.extend_from_slice(buf.samples());
                return Ok(true);
            }
        }
    }
}

pub fn open(path: &Path) -> Result<Box<dyn Source>> {
    let is_wav = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    if is_wav {
        return Ok(Box::new(open_wav(path)?));
    }
    #[cfg(feature = "formats")]
    {
        return Ok(Box::new(compressed::open(path)?));
    }
    #[allow(unreachable_code)]
    {
        bail!("only WAV input is supported in this build")
    }
}

pub const AUDIO_EXTENSIONS: &[&str] = &["wav", "mp3", "flac", "ogg"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    Pcm16,
    Float32,
}

pub fn wav_writer(path: &Path, sr: u32, format: SampleFormat) -> Result<hound::WavWriter<std::io::BufWriter<File>>> {
    let spec = match format {
        SampleFormat::Pcm16 => hound::WavSpec { channels: 1, sample_rate: sr, bits_per_sample: 16, sample_format: hound::SampleFormat::Int },
        SampleFormat::Float32 => hound::WavSpec { channels: 1, sample_rate: sr, bits_per_sample: 32, sample_format: hound::SampleFormat::Float },
    };
    hound::WavWriter::create(path, spec).with_context(|| format!("cannot write {}", path.display()))
}

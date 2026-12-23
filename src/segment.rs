//! Speech segments exactly as Voicerary finds them (audio_processing.py):
//! ffmpeg's `silencedetect` on the source, the printed timestamps parsed back,
//! a 0.2 s pad around every speech run, and each segment cut out with
//! `ffmpeg -ss <start> -to <end> -i <source>`.

use crate::audio::Kind;

/// ffmpeg 9 silencedetect with mono=0: a run of consecutive interleaved
/// samples inside (-noise, noise), compared in the decoder's sample format.
pub struct SilenceDetect {
    kind: Kind,
    noise_i: i64,
    noise_f: f32,
    channels: u64,
    notify: u64,
    count: u64,
    start: Option<u64>,
    pos: u64,
    /// (true = silence_start, frame index)
    events: Vec<(bool, u64)>,
}

/// av_rescale(a, b, c) with rounding to nearest, halves away from zero.
fn rescale(a: u64, b: u64, c: u64) -> u64 {
    ((a as u128 * b as u128 + c as u128 / 2) / c as u128) as u64
}

impl SilenceDetect {
    pub fn new(sr: u32, channels: usize, kind: Kind, noise_db: f64, min_seconds: f64) -> Self {
        let noise = 10f64.powf(noise_db / 20.0);
        let d = rescale((min_seconds * 1e6).round() as u64, sr as u64, 1_000_000);
        Self {
            kind,
            // config_input scales the threshold and the C comparison converts it to the sample type
            noise_i: match kind {
                Kind::S16 => (noise * i16::MAX as f64) as i16 as i64,
                Kind::S32 => (noise * i32::MAX as f64) as i32 as i64,
                Kind::F32 => 0,
            },
            noise_f: noise as f32,
            channels: channels as u64,
            notify: d * channels as u64,
            count: 0,
            start: None,
            pos: 0,
            events: vec![],
        }
    }

    pub fn push(&mut self, x: &[f32]) {
        for &v in x {
            let silent = match self.kind {
                Kind::S16 => {
                    let s = (v as f64 * 32768.0).round() as i64;
                    s < self.noise_i && s > -self.noise_i
                }
                Kind::S32 => {
                    let s = (v as f64 * 2_147_483_648.0).round() as i64;
                    s < self.noise_i && s > -self.noise_i
                }
                Kind::F32 => v < self.noise_f && v > -self.noise_f,
            };
            if silent {
                if self.start.is_none() {
                    self.count += 1;
                    if self.count >= self.notify {
                        let s = (self.pos / self.channels + 1).saturating_sub(self.notify / self.channels);
                        self.start = Some(s);
                        self.events.push((true, s));
                    }
                }
            } else {
                if self.start.take().is_some() {
                    self.events.push((false, self.pos / self.channels));
                }
                self.count = 0;
            }
            self.pos += 1;
        }
    }

    /// The events, ending an open silence at the end of the stream as
    /// silencedetect's uninit does.
    pub fn finish(mut self) -> Vec<(bool, u64)> {
        if self.start.take().is_some() {
            self.events.push((false, self.pos / self.channels));
        }
        self.events
    }
}

/// A timestamp as ffmpeg prints it (av_ts_make_time_string2) and Python reads it back.
pub fn printed_time(frame: u64, sr: u32) -> f64 {
    let val = (1.0 / sr as f64) * frame as f64;
    if val == 0.0 {
        return 0.0;
    }
    let log = val.abs().log10().floor();
    let precision = if log < 0.0 { (-log + 5.0) as usize } else { 6 };
    format!("{val:.precision$}").parse().unwrap_or(val)
}

/// ffprobe's format duration of `frames` samples, as Python parses it.
pub fn probed_duration(frames: u64, sr: u32) -> f64 {
    rescale(frames, 1_000_000, sr as u64) as f64 / 1e6
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub duration: f64,
}

pub const SPEECH_SAFETY_PAD: f64 = 0.2;

/// AudioProcessing._extract_speech_segments over the silencedetect events.
pub fn speech_segments(events: &[(bool, u64)], sr: u32, duration: f64) -> Vec<Segment> {
    let mut segments: Vec<Segment> = vec![];
    // None and 0.0 are both falsy in the Python original
    let mut speech_start: Option<f64> = None;
    let mut speech_end: Option<f64> = None;
    let truthy = |v: Option<f64>| v.is_some_and(|x| x != 0.0);
    for &(is_start, frame) in events {
        let t = printed_time(frame, sr);
        if !is_start {
            speech_start = Some((t - SPEECH_SAFETY_PAD).max(0.0));
        } else if t != 0.0 {
            speech_end = Some((t + SPEECH_SAFETY_PAD).min(duration));
        } else {
            continue;
        }
        if (truthy(speech_start) && truthy(speech_end)) || (!truthy(speech_start) && segments.is_empty() && t != 0.0) {
            let start = if truthy(speech_start) { speech_start.unwrap() } else { 0.0 };
            // Python raises on `None - x` here; it cannot happen for silences of 0.5 s or more
            let Some(end) = speech_end else { continue };
            segments.push(Segment { start, end, duration: end - start });
            speech_start = None;
            speech_end = None;
        }
    }
    if let (true, None) = (truthy(speech_start), speech_end) {
        let s = speech_start.unwrap();
        if duration - s > 0.0 {
            segments.push(Segment { start: s, end: duration, duration: duration - s });
        }
    }
    if segments.is_empty() {
        segments.push(Segment { start: 0.0, end: duration, duration });
    }
    segments
}

/// Microseconds av_parse_time reads from Python's str(t): the digits after
/// the sixth decimal are dropped.
fn parse_time_us(t: f64) -> u64 {
    let s = format!("{t}");
    let (int, frac) = s.split_once('.').unwrap_or((&s, ""));
    let mut us: u64 = int.parse::<u64>().unwrap_or(0) * 1_000_000;
    let mut n = 100_000;
    for c in frac.chars().take(6) {
        us += n * c.to_digit(10).unwrap_or(0) as u64;
        n /= 10;
    }
    us
}

/// `-ss` and `-to` of a segment in microseconds, as ffmpeg reads them.
pub fn times_us(seg: &Segment) -> (u64, u64) {
    let ss = parse_time_us(seg.start);
    (ss, parse_time_us(seg.end).max(ss))
}

/// Source frames [first, first + len) that `ffmpeg -ss start -to end -i src` decodes.
pub fn extract_range(seg: &Segment, sr: u32) -> (u64, u64) {
    let (ss, to) = times_us(seg);
    (rescale(ss, sr as u64, 1_000_000), rescale(to - ss, sr as u64, 1_000_000))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamps_and_ranges() {
        assert_eq!(printed_time(323752, 48000), 6.744833);
        assert_eq!(printed_time(24000, 48000), 0.5);
        assert_eq!(printed_time(1, 48000), 0.0000208333);
        assert_eq!(parse_time_us(8.824561999999998), 8_824_561);
        // measured with ffmpeg 9.0.2
        let seg = |a: f64, b: f64| Segment { start: a, end: b, duration: b - a };
        assert_eq!(extract_range(&seg(1.2345678, 3.3333333), 48000), (59259, 100741));
        assert_eq!(extract_range(&seg(12.00001, 12.99999), 48000), (576000, 47999));
        assert_eq!(extract_range(&seg(12.00001, 12.99999), 44100), (529200, 44099));
    }

    #[test]
    fn detector_and_segments() {
        let sr = 1000;
        // speech, 1 s of silence, speech; s16 threshold is |x| <= 102/32768
        let mut x = vec![0.5f32; 2000];
        x.extend(vec![100.0 / 32768.0; 1000]);
        x.extend(vec![0.5; 1500]);
        let mut d = SilenceDetect::new(sr, 1, Kind::S16, -50.0, 0.5);
        d.push(&x[..2100]);
        d.push(&x[2100..]);
        let ev = d.finish();
        assert_eq!(ev, vec![(true, 2000), (false, 3000)]);
        let segs = speech_segments(&ev, sr, 4.5);
        assert_eq!(segs.len(), 2);
        assert!((segs[0].end - 2.2).abs() < 1e-12 && segs[0].start == 0.0);
        assert!((segs[1].start - 2.8).abs() < 1e-12 && segs[1].end == 4.5);
    }

    #[test]
    fn trailing_silence_adds_the_tail_segment() {
        // silence_end at EOF leaves a 0.2 s segment, as in Voicerary
        let segs = speech_segments(&[(true, 2000), (false, 4000)], 1000, 4.0);
        assert_eq!(segs.len(), 2);
        assert!((segs[1].start - 3.8).abs() < 1e-12 && segs[1].end == 4.0);
        // all silent: a single tail segment
        let segs = speech_segments(&[(true, 0), (false, 4000)], 1000, 4.0);
        assert_eq!(segs.len(), 1);
        assert!((segs[0].duration - 0.2).abs() < 1e-12);
        // no silence at all
        assert_eq!(speech_segments(&[], 1000, 4.0), vec![Segment { start: 0.0, end: 4.0, duration: 4.0 }]);
    }
}

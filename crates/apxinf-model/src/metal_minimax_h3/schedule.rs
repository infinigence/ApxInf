use crate::VideoRequest;
use apxinf_core::{Error, Result};
use apxinf_mlx::fusions::ScaledAddF32;
use apxinf_mlx::{Array, MlxDType, Stream};

const TIME_SCALE: f64 = 5.0 / 3.0;
const TIME_DIM: usize = 256;

#[derive(Clone, Copy, Debug)]
pub struct JointLayout {
    pub frames: usize,
    pub video_time: usize,
    pub audio_time: usize,
    pub height: usize,
    pub width: usize,
    pub text_rows: usize,
    pub anchors: usize,
}

impl JointLayout {
    pub fn new(request: &VideoRequest<'_>, text_rows: usize, anchors: usize) -> Result<Self> {
        if !(5..=362).contains(&request.frames)
            || !(2..=1000).contains(&request.steps)
            || !(1..=4096).contains(&text_rows)
            || anchors > 2
            || [request.width, request.height]
                .iter()
                .any(|side| *side < 32 || side % 32 != 0)
            || request.width > (1344 * 768) / request.height
        {
            return Err(Error::Contract("invalid MiniMax-H3 video profile"));
        }
        let groups = (request.frames - 5).div_ceil(17);
        let frames = 5 + groups * 17;
        Ok(Self {
            frames,
            video_time: 2 + groups * 5,
            audio_time: (frames * 5 + 1) / 3,
            height: request.height / 16,
            width: request.width / 16,
            text_rows,
            anchors,
        })
    }

    pub fn spatial_rows(&self) -> usize {
        self.height * self.width / 4
    }
    pub fn video_rows(&self) -> usize {
        self.spatial_rows() * self.video_time
    }
    pub fn audio_rows(&self) -> usize {
        self.audio_time * 2
    }
    pub fn anchor_rows(&self) -> usize {
        self.spatial_rows() * self.anchors
    }
    pub fn sequence(&self) -> usize {
        self.text_rows + self.anchor_rows() + self.audio_rows() + self.video_rows()
    }

    fn positions(&self) -> Vec<[f64; 3]> {
        let side = (self.height as f64 * self.width as f64).sqrt();
        let axis = |extent: usize| {
            let ratio = extent as f64 / side;
            let step = ratio / ((extent / 2) as f64);
            let origin = (1. - ratio) * 0.5;
            (0..extent / 2)
                .map(|index| (index as f64).mul_add(step, origin) * 32.)
                .collect::<Vec<_>>()
        };
        let vertical = axis(self.height);
        let horizontal = axis(self.width);
        let mut positions = Vec::with_capacity(self.sequence());
        positions.extend((0..self.text_rows).map(|index| [index as f64, 0., 0.]));
        let origin = self.text_rows as f64;
        let frame_duration = |index: usize| {
            if index % 5 == 0 {
                TIME_SCALE
            } else {
                4. * TIME_SCALE
            }
        };
        let frame = |time: f64, target: &mut Vec<[f64; 3]>| {
            for &row in &vertical {
                target.extend(horizontal.iter().map(|&column| [time, row, column]));
            }
        };
        if self.anchors > 0 {
            frame(origin, &mut positions);
        }
        if self.anchors == 2 {
            let span = (0..self.video_time).map(frame_duration).sum::<f64>();
            frame(origin + span - TIME_SCALE, &mut positions);
        }
        for side in [horizontal[0], horizontal[horizontal.len() - 1]] {
            positions.extend((0..self.audio_time).map(|index| [origin + index as f64, 0., side]));
        }
        let mut time = origin;
        for index in 0..self.video_time {
            frame(time, &mut positions);
            time += frame_duration(index);
        }
        positions
    }

    pub fn rotary(&self, stream: &Stream, inverse: &[f32; 16]) -> Result<[Array; 2]> {
        let spatial_scale = if self.width == 16 && self.height == 16 {
            0.5
        } else {
            1.
        };
        let mut cosines = Vec::with_capacity(self.sequence() * 48);
        let mut sines = Vec::with_capacity(self.sequence() * 48);
        for [time, row, column] in self.positions() {
            for axis in [
                time as f32,
                row as f32 * spatial_scale,
                column as f32 * spatial_scale,
            ] {
                for frequency in inverse {
                    let (sine, cosine) = apxinf_mlx::sin_cos_f32(axis * frequency);
                    cosines.push(cosine);
                    sines.push(sine);
                }
            }
        }
        let shape = [self.sequence(), 48];
        Ok([
            Array::from_f32(stream, &shape, &cosines)?.cast(MlxDType::BF16)?,
            Array::from_f32(stream, &shape, &sines)?.cast(MlxDType::BF16)?,
        ])
    }

    pub fn noise(&self, stream: &Stream, seed: u64) -> Result<Latents> {
        let video_count = self.video_rows() * 96;
        let audio_count = self.audio_rows() * 32;
        let noise = NormalStream::generate(seed, video_count.max(audio_count));
        let video = Array::from_f32(
            stream,
            &[24, self.video_time, self.height / 2, 2, self.width / 2, 2],
            &noise[..video_count],
        )?
        .transpose(&[1, 2, 4, 0, 3, 5])?
        .reshape(&[self.video_rows(), 96])?
        .contiguous()?;
        let audio = Array::from_f32(stream, &[32, 2, self.audio_time], &noise[..audio_count])?
            .transpose(&[1, 2, 0])?
            .reshape(&[self.audio_rows(), 32])?
            .contiguous()?;
        Ok(Latents { video, audio })
    }

    pub fn unpack(&self, latents: &Latents) -> Result<Latents> {
        if latents.video.shape() != [self.video_rows(), 96]
            || latents.audio.shape() != [self.audio_rows(), 32]
        {
            return Err(Error::Contract("invalid packed latent dimensions"));
        }
        let video = latents
            .video
            .reshape(&[self.video_time, self.height / 2, self.width / 2, 24, 2, 2])?
            .transpose(&[3, 0, 1, 4, 2, 5])?
            .reshape(&[24, self.video_time, self.height, self.width])?
            .contiguous()?;
        let audio = latents
            .audio
            .reshape(&[2, self.audio_time, 32])?
            .transpose(&[2, 0, 1])?
            .contiguous()?;
        Ok(Latents { video, audio })
    }
}

pub struct Latents {
    pub video: Array,
    pub audio: Array,
}

pub struct EulerSampler {
    update: ScaledAddF32,
    coefficients: Array,
}

impl EulerSampler {
    pub fn new(stream: &Stream, schedule: &DenoisingSchedule) -> Result<Self> {
        let mut coefficients = Vec::with_capacity(schedule.steps() * 4);
        for step in 0..schedule.steps() {
            let [video, audio] = schedule.delta(step)?;
            coefficients.extend([1., video, 1., audio]);
        }
        Ok(Self {
            update: ScaledAddF32::new(stream)?,
            coefficients: Array::from_f32(stream, &[schedule.steps(), 2, 2], &coefficients)?,
        })
    }

    pub fn step(&self, step: usize, sample: &Latents, velocity: &Latents) -> Result<Latents> {
        if step >= self.coefficients.shape()[0]
            || velocity.video.dtype() != MlxDType::BF16
            || velocity.audio.dtype() != MlxDType::BF16
        {
            return Err(Error::Contract("invalid Euler step or velocity dtype"));
        }
        let scales = self
            .coefficients
            .slice_axis(0, step, step + 1)?
            .reshape(&[2, 2])?;
        Ok(Latents {
            video: self.update.call(
                &sample.video,
                &velocity.video,
                &scales.slice_axis(0, 0, 1)?.reshape(&[2])?,
            )?,
            audio: self.update.call(
                &sample.audio,
                &velocity.audio,
                &scales.slice_axis(0, 1, 2)?.reshape(&[2])?,
            )?,
        })
    }

    pub fn condition(&self, layout: &JointLayout, frames: &[Array], seed: u64) -> Result<Array> {
        let rows = layout.spatial_rows();
        if frames.len() != layout.anchors
            || frames
                .iter()
                .any(|frame| frame.shape() != [rows, 96] || frame.dtype() != MlxDType::F32)
        {
            return Err(Error::Contract(
                "visual conditioning rows do not match the video canvas",
            ));
        }
        let stream = self.coefficients.stream();
        if frames.is_empty() {
            return Array::zeros(stream, &[0, 96], MlxDType::F32);
        }
        let noise = Array::from_f32(
            stream,
            &[rows, 96],
            &NormalStream::generate(seed, rows * 96),
        )?;
        let scales = Array::from_f32(stream, &[2], &[0.001, 0.999])?;
        let patches = frames
            .iter()
            .map(|frame| self.update.call(&noise, frame, &scales))
            .collect::<Result<Vec<_>>>()?;
        Array::concat(&patches.iter().collect::<Vec<_>>(), 0)
    }
}

struct NormalStream {
    state: u64,
    increment: u64,
}

impl NormalStream {
    fn next(&mut self) -> u32 {
        let prior = self.state;
        self.state = prior
            .wrapping_mul(6364136223846793005)
            .wrapping_add(self.increment);
        let bits = (((prior >> 18) ^ prior) >> 27) as u32;
        bits.rotate_right((prior >> 59) as u32)
    }

    fn generate(seed: u64, count: usize) -> Vec<f32> {
        let mut stream = Self {
            state: 0,
            increment: (seed << 1) | 1,
        };
        stream.next();
        stream.state = stream.state.wrapping_add(seed ^ 0x9e3779b97f4a7c15);
        stream.next();
        let mut values = Vec::with_capacity(count);
        while values.len() < count {
            let radial = (stream.next() as f64 + 1.) / 4294967297.;
            let turn = (stream.next() as f64 + 0.5) / 4294967296.;
            let magnitude = (-2. * radial.ln()).sqrt();
            let (sine, cosine) = apxinf_mlx::sin_cos_f64(std::f64::consts::TAU * turn);
            values.push((magnitude * cosine) as f32);
            if values.len() < count {
                values.push((magnitude * sine) as f32);
            }
        }
        values
    }
}

pub struct DenoisingSchedule {
    times: Vec<f32>,
    rows: Vec<[usize; 3]>,
    sigmas: Vec<[f32; 2]>,
    conditioned: bool,
}

impl DenoisingSchedule {
    pub(super) fn new(steps: usize, conditioned: bool, turbo: bool) -> Result<Self> {
        let video_shift = match (turbo, steps) {
            (false, 20) => 12.,
            (true, 4) => 6.,
            (false, _) => {
                return Err(Error::Contract(
                    "MiniMax-H3 Metal requires 20 steps without Turbo LoRA",
                ))
            }
            (true, _) => {
                return Err(Error::Contract(
                    "MiniMax-H3 Metal requires 4 steps with Turbo LoRA",
                ))
            }
        };
        let mut times = Vec::with_capacity(2 * steps);
        let mut rows = Vec::with_capacity(steps);
        let mut sigmas = Vec::with_capacity(steps + 1);
        for step in 0..steps {
            let base = 1. - step as f32 / steps as f32;
            let shift = |amount: f32| amount * base / (amount - 1.).mul_add(base, 1.);
            let video = shift(video_shift);
            let audio = shift(3.);
            sigmas.push([video, audio]);
            let first = times.len();
            times.push(1. - video);
            if 1. - video != 1. - audio {
                times.push(1. - audio);
            }
            rows.push([first, times.len() - 1, first]);
        }
        sigmas.push([0., 0.]);
        if conditioned {
            for entry in &mut rows {
                if times[entry[0]] < 0.999 {
                    entry[2] = times.len();
                }
            }
            times.push(0.999);
        }
        Ok(Self {
            times,
            rows,
            sigmas,
            conditioned,
        })
    }

    pub fn steps(&self) -> usize {
        self.rows.len()
    }

    pub(super) fn times(&self) -> &[f32] {
        &self.times
    }

    pub fn delta(&self, step: usize) -> Result<[f32; 2]> {
        if step >= self.steps() {
            return Err(Error::Contract("denoising step out of range"));
        }
        let [video, audio] = self.sigmas[step];
        let [next_video, next_audio] = self.sigmas[step + 1];
        Ok([video - next_video, audio - next_audio])
    }

    pub fn features(&self, stream: &Stream) -> Result<Array> {
        let mut features = vec![0.; TIME_DIM * self.times.len()];
        for (row, &time) in self.times.iter().enumerate() {
            for index in 0..128 {
                let frequency = (-10000_f32.ln() * index as f32 / 128.).exp();
                let (sine, cosine) = apxinf_mlx::sin_cos_f32(time * frequency);
                features[row * TIME_DIM + index] = cosine;
                features[row * TIME_DIM + 128 + index] = sine;
            }
        }
        Array::from_f32(stream, &[self.times.len(), TIME_DIM], &features)
    }

    pub fn row_map(&self, layout: &JointLayout, tags: &[u8], step: usize) -> Result<Vec<i32>> {
        let &[video, audio, condition] = self
            .rows
            .get(step)
            .ok_or(Error::Contract("denoising step out of range"))?;
        if (layout.anchors != 0) != self.conditioned
            || tags.len() != layout.text_rows
            || tags.iter().any(|&tag| tag > 2)
        {
            return Err(Error::Contract(
                "condition or text does not match the denoising schedule",
            ));
        }
        let mut map = Vec::with_capacity(layout.sequence());
        map.extend(tags.iter().map(|&tag| (video * 3 + tag as usize) as i32));
        map.resize(map.len() + layout.anchor_rows(), (condition * 3) as i32);
        map.resize(map.len() + layout.audio_rows(), (audio * 3 + 2) as i32);
        map.resize(layout.sequence(), (video * 3) as i32);
        Ok(map)
    }

    pub(super) fn output_rows(&self, step: usize) -> Result<[usize; 2]> {
        let &[video, audio, _] = self
            .rows
            .get(step)
            .ok_or(Error::Contract("denoising step out of range"))?;
        Ok([video, audio])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turbo_uses_four_shifted_euler_steps_and_separate_condition_time() -> Result<()> {
        let plain = DenoisingSchedule::new(4, false, true)?;
        assert_eq!(
            plain.sigmas,
            [
                [1., 1.],
                [18. / 19., 9. / 10.],
                [6. / 7., 3. / 4.],
                [2. / 3., 1. / 2.],
                [0., 0.]
            ]
        );
        assert_eq!(plain.rows, [[0, 0, 0], [1, 2, 1], [3, 4, 3], [5, 6, 5]]);
        assert_eq!(plain.delta(3)?, [2. / 3., 1. / 2.]);
        assert!(plain.delta(4).is_err());
        let conditioned = DenoisingSchedule::new(4, true, true)?;
        assert_eq!(conditioned.sigmas, plain.sigmas);
        assert_eq!(
            conditioned.rows,
            [[0, 0, 7], [1, 2, 7], [3, 4, 7], [5, 6, 7]]
        );
        assert_eq!(conditioned.times[7], 0.999);
        Ok(())
    }

    #[test]
    fn turbo_and_standard_schedules_are_not_interchangeable() -> Result<()> {
        let base = DenoisingSchedule::new(20, false, false)?;
        assert_eq!(base.sigmas[10], [12. / 13., 3. / 4.]);
        assert_eq!(base.steps(), 20);
        assert!(DenoisingSchedule::new(20, false, true).is_err());
        assert!(DenoisingSchedule::new(4, true, false).is_err());
        assert!(DenoisingSchedule::new(8, false, true).is_err());
        Ok(())
    }
}

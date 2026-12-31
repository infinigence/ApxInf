use apxinf_core::{Error, Result};

/// Static conditioning time and FP32 Euler step size. RTC-pinned rows use
/// separate conditioning at time 1 and are held fixed during evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowStep {
    pub time: f32,
    pub delta: f32,
}

#[derive(Debug, serde::Deserialize)]
pub struct FlowConfig {
    num_inference_timesteps: usize,
    #[serde(default = "default_time_scale")]
    s: f32,
    #[serde(default = "default_time_shift")]
    time_shift: f32,
}

impl FlowConfig {
    pub fn steps(&self) -> Result<Vec<FlowStep>> {
        let count = self.num_inference_timesteps;
        if count == 0 || count >= (1 << f32::MANTISSA_DIGITS) {
            return Err(Error::Contract(
                "Nano flow step count is outside the FP32 grid",
            ));
        }
        if !self.s.is_finite()
            || !(0.0 < self.s && self.s <= 1.0)
            || !self.time_shift.is_finite()
            || self.time_shift <= 0.0
        {
            return Err(Error::Contract("invalid Nano flow scale or shift"));
        }
        let increment = 1.0 / count as f32;
        let t = |index: usize| {
            let x = if index <= count / 2 {
                index as f32 * increment
            } else {
                1.0 - (count - index) as f32 * increment
            };
            match index {
                0 => 0.0,
                i if i == count => self.s,
                _ if self.time_shift == 1.0 => x * self.s,
                _ => self.s * ((self.time_shift * x) / (1.0 + (self.time_shift - 1.0) * x)),
            }
        };
        let mut time = 0.0;
        (1..=count)
            .map(|index| {
                let next = t(index);
                if !next.is_finite() || next <= time {
                    return Err(Error::Contract(
                        "Nano flow grid must be finite and increasing",
                    ));
                }
                let step = FlowStep {
                    time,
                    delta: next - time,
                };
                time = next;
                Ok(step)
            })
            .collect()
    }
}

fn default_time_scale() -> f32 {
    0.999
}

fn default_time_shift() -> f32 {
    1.0
}

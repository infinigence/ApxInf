use apxinf_core::{Error, Result};

/// Canonical visibility for action queries over `[prompt capacity | actions]`.
/// Prompt padding is invisible. RTC-pinned queries see the live prompt and
/// the pinned prefix; other queries see the live prompt and all actions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActionVisibility {
    horizon: usize,
    keys: usize,
    visible: Vec<bool>,
}

impl ActionVisibility {
    pub fn new(
        prompt_tokens: usize,
        prompt_capacity: usize,
        horizon: usize,
        pinned_rows: usize,
    ) -> Result<Self> {
        if prompt_tokens == 0
            || prompt_tokens > prompt_capacity
            || horizon == 0
            || pinned_rows > horizon
        {
            return Err(Error::Contract(
                "invalid Nano prompt capacity or RTC prefix",
            ));
        }
        let keys = prompt_capacity
            .checked_add(horizon)
            .ok_or(Error::Contract("Nano action attention width overflow"))?;
        let elements = keys
            .checked_mul(horizon)
            .filter(|&size| size <= isize::MAX as usize)
            .ok_or(Error::Contract("Nano action attention size overflow"))?;
        let mut visible = vec![false; elements];
        for (index, row) in visible.chunks_exact_mut(keys).enumerate() {
            row[..prompt_tokens].fill(true);
            let action_keys = if index < pinned_rows {
                pinned_rows
            } else {
                horizon
            };
            row[prompt_capacity..prompt_capacity + action_keys].fill(true);
        }
        Ok(Self {
            horizon,
            keys,
            visible,
        })
    }

    pub fn shape(&self) -> [usize; 4] {
        [1, 1, self.horizon, self.keys]
    }

    pub fn as_slice(&self) -> &[bool] {
        &self.visible
    }
}

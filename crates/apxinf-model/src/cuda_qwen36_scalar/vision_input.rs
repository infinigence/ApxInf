use apxinf_core::{Error, Result};
pub(crate) struct ImagePositions {
    pub prompt: Vec<[u32; 3]>,
    pub delta: i64,
}
impl ImagePositions {
    pub(super) fn text_continuation_start(
        &self,
        start: usize,
        rows: usize,
    ) -> Result<Option<usize>> {
        if rows == 0 {
            return Err(invalid("image continuation needs nonzero rows"));
        }
        if start < self.prompt.len() {
            return Ok(None);
        }
        let last = start
            .checked_add(rows - 1)
            .ok_or_else(|| invalid("image continuation position overflow"))?;
        let shifted = |position: usize| {
            i64::try_from(position)
                .ok()
                .and_then(|p| p.checked_add(self.delta))
                .and_then(|p| i32::try_from(p).ok())
                .filter(|p| *p >= 0)
                .ok_or_else(|| invalid("image continuation exceeds nonnegative i32 positions"))
        };
        let first = shifted(start)?;
        shifted(last)?;
        Ok(Some(first as usize))
    }

    /// Token-major positions for shifted MTP teacher forcing and draft rows.
    pub fn token_major_values(&self, start: usize, tokens: usize) -> Result<Vec<i32>> {
        let values = self.values(start, tokens)?;
        Ok((0..tokens)
            .flat_map(|i| [values[i], values[tokens + i], values[2 * tokens + i]])
            .collect())
    }

    /// Axis-major [3, tokens] used by the target attention kernels.
    pub fn values(&self, start: usize, tokens: usize) -> Result<Vec<i32>> {
        let mut values = Vec::with_capacity(3 * tokens);
        for axis in 0..3 {
            for index in start
                ..start
                    .checked_add(tokens)
                    .ok_or_else(|| invalid("image position overflow"))?
            {
                let value = self
                    .prompt
                    .get(index)
                    .map(|p| p[axis] as i64)
                    .unwrap_or(index as i64 + self.delta);
                values.push(
                    i32::try_from(value)
                        .ok()
                        .filter(|v| *v >= 0)
                        .ok_or_else(|| invalid("image position exceeds i32"))?,
                );
            }
        }
        Ok(values)
    }
}
fn invalid(message: &str) -> Error {
    Error::Other(message.into())
}

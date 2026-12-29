//! Model-neutral text-to-video-and-audio API.

use apxinf_core::{Error, Result};

/// One complete text-to-video request. Families document the sizes, frame counts and step counts they support and reject others before
/// any device work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoRequest<'a> {
    pub prompt: &'a str,
    pub width: usize,
    pub height: usize,
    /// Frames asked for; a family may snap it onto the grid its model was trained on and reports the result in [`GeneratedVideo::frames`].
    pub frames: usize,
    pub seed: u64,
    pub steps: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameConditionedVideo<'a> {
    request: VideoRequest<'a>,
    first_rgb: &'a [u8],
    last_rgb: Option<&'a [u8]>,
}

impl<'a> VideoRequest<'a> {
    pub fn with_first_frame(self, first_rgb: &'a [u8]) -> Result<FrameConditionedVideo<'a>> {
        let expected = self
            .width
            .checked_mul(self.height)
            .and_then(|pixels| pixels.checked_mul(3))
            .filter(|&bytes| bytes != 0)
            .ok_or(Error::Contract("invalid RGB video canvas"))?;
        if first_rgb.len() != expected {
            return Err(Error::Contract("first frame must be canvas-sized RGB8"));
        }
        Ok(FrameConditionedVideo {
            request: self,
            first_rgb,
            last_rgb: None,
        })
    }
}

impl<'a> FrameConditionedVideo<'a> {
    pub fn with_last_frame(mut self, last_rgb: &'a [u8]) -> Result<Self> {
        if last_rgb.len() != self.first_rgb.len() || self.request.frames < 2 {
            return Err(Error::Contract(
                "last frame needs matching RGB8 and at least two frames",
            ));
        }
        self.last_rgb = Some(last_rgb);
        Ok(self)
    }

    pub fn request(&self) -> &VideoRequest<'a> {
        &self.request
    }

    pub fn first_rgb(&self) -> &'a [u8] {
        self.first_rgb
    }

    pub fn last_rgb(&self) -> Option<&'a [u8]> {
        self.last_rgb
    }
}

/// A generated clip owned by the caller. `rgb` is row-major RGB8 frames `[frames, height, width, 3]`; `audio` holds interleaved samples in
/// `[-1, 1]` with `audio_channels` per sample frame, empty for a silent family. Later requests never overwrite it.
#[derive(Clone, Debug, PartialEq)]
pub struct GeneratedVideo {
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub frame_rate: u32,
    pub rgb: Vec<u8>,
    pub audio_sample_rate: u32,
    pub audio_channels: usize,
    pub audio: Vec<f32>,
}

/// Text-to-video runtime. Implementations own their weights and preparation; request state (prompt embeddings, latents, noise) lives for one
/// request.
pub trait VideoRuntime {
    /// Replace one model-defined LoRA slot with a file and strength, or clear it
    /// with `None`. An error leaves the previous selection intact.
    fn set_lora(&mut self, _slot: &str, _file: Option<(&std::path::Path, f32)>) -> Result<()> {
        Err(Error::Contract(
            "this video model does not support LoRA switching",
        ))
    }

    fn generate(&mut self, request: &VideoRequest<'_>) -> Result<GeneratedVideo>;

    fn generate_conditioned(
        &mut self,
        _request: &FrameConditionedVideo<'_>,
    ) -> Result<GeneratedVideo> {
        Err(Error::Contract(
            "this video model does not support frame conditioning",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LoadedModel;

    const REQUEST: VideoRequest<'static> = VideoRequest {
        prompt: "Evening over a lake",
        width: 2,
        height: 1,
        frames: 2,
        seed: 42,
        steps: 20,
    };

    struct TextOnly;

    impl VideoRuntime for TextOnly {
        fn generate(&mut self, _: &VideoRequest<'_>) -> Result<GeneratedVideo> {
            panic!("must not discard supplied frames")
        }
    }

    #[test]
    fn rejects_invalid_frame_geometry() {
        for width in [0, usize::MAX] {
            let request = VideoRequest { width, ..REQUEST };
            assert!(request.with_first_frame(&[]).is_err());
        }
        assert!(REQUEST.with_first_frame(&[0; 5]).is_err());
        let single = VideoRequest {
            frames: 1,
            ..REQUEST
        };
        assert!(single
            .with_first_frame(&[0; 6])
            .unwrap()
            .with_last_frame(&[1; 6])
            .is_err());
        assert!(REQUEST
            .with_first_frame(&[0; 6])
            .unwrap()
            .with_last_frame(&[1; 7])
            .is_err());
    }

    #[test]
    fn preserves_frames_and_rejects_text_only_models() -> Result<()> {
        let request = REQUEST.with_first_frame(&[1; 6])?;
        assert_eq!(request.last_rgb(), None);
        let pair = request.with_last_frame(&[2; 6])?;
        assert_eq!(pair.request(), &REQUEST);
        assert_eq!(pair.first_rgb(), &[1; 6]);
        assert_eq!(pair.last_rgb(), Some([2; 6].as_slice()));
        let mut model = LoadedModel::Video(Box::new(TextOnly));
        assert!(matches!(
            model.video_mut()?.set_lora("lora", None),
            Err(Error::Contract(_))
        ));
        assert!(matches!(
            model.generate_conditioned_video(&pair),
            Err(Error::Contract(_))
        ));
        Ok(())
    }
}

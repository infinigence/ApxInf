use super::model::BlockOps;
use super::schedule::{DenoisingSchedule, EulerSampler, JointLayout, Latents};
use super::weights::{
    DitProjections, DitWeights, Modulation, NormWeights, PatchWeights, BLOCKS, HIDDEN,
};
use crate::VideoRequest;
use apxinf_core::{Error, Result};
use apxinf_mlx::fusions::OrderedProjection;
use apxinf_mlx::{Array, Compiled, MlxDType, Stream};
use std::rc::Rc;

struct Layer {
    weights: DitProjections,
    norms: NormWeights,
}

struct Step {
    indices: Array,
    video: Array,
    audio: Array,
}

pub struct JointDenoiser {
    stream: Stream,
    layout: JointLayout,
    layers: Vec<Layer>,
    modulation: Modulation,
    patches: PatchWeights,
    projection: OrderedProjection,
    ops: Rc<BlockOps>,
    block: Compiled,
    prepared: bool,
    steps: Vec<Step>,
    rotary: [Array; 2],
    prefix: Array,
    sampler: EulerSampler,
    sample: Latents,
    position: usize,
}

impl JointDenoiser {
    pub fn prepare(
        stream: &Stream,
        weights: &DitWeights,
        request: &VideoRequest<'_>,
        text: &Array,
        tags: &[u8],
        anchors: &[Array],
    ) -> Result<Self> {
        let layout = JointLayout::new(request, tags.len(), anchors.len())?;
        if text.shape() != [layout.text_rows, HIDDEN] || text.dtype() != MlxDType::BF16 {
            return Err(Error::Contract("expected refined BF16 MiniMax-H3 text"));
        }
        let schedule = DenoisingSchedule::new(request.steps, !anchors.is_empty())?;
        let sampler = EulerSampler::new(stream, &schedule)?;
        let sample = layout.noise(stream, request.seed)?;
        let projection = OrderedProjection::new(stream)?;
        let patches = weights.patch_weights()?;
        let prefix = if anchors.is_empty() {
            text.clone()
        } else {
            let condition = sampler.condition(&layout, anchors, request.seed)?;
            let projected =
                projection.call(&condition, &patches.video_in[0], &patches.video_in[1])?;
            Array::concat(&[text, &projected], 0)?
        };
        prefix.eval()?;
        let rotary = layout.rotary(stream, &weights.rotary_frequencies()?)?;
        let mut steps = Vec::with_capacity(schedule.steps());
        for index in 0..schedule.steps() {
            let indices = schedule.row_map(&layout, tags, index)?;
            let [video, audio] = schedule.output_rows(index)?;
            let repeat = |value: usize, rows: usize| {
                Array::from_i32(stream, &[rows], &vec![value as i32; rows])
            };
            steps.push(Step {
                indices: Array::from_i32(stream, &[layout.sequence()], &indices)?,
                video: repeat(video, layout.video_rows())?,
                audio: repeat(audio, layout.audio_rows())?,
            });
        }
        let modulation = weights.modulation(&schedule)?;
        let mut layers = Vec::with_capacity(BLOCKS);
        for index in 0..BLOCKS {
            layers.push(Layer {
                weights: weights.prepare_block(index)?,
                norms: weights.norms(index)?,
            });
        }
        let ops = Rc::new(BlockOps::new(stream)?);
        let traced = ops.clone();
        let block = Compiled::new(stream, 1, move |inputs| Ok(vec![traced.forward(inputs)?]))?;
        Ok(Self {
            stream: stream.clone(),
            layout,
            layers,
            modulation,
            patches,
            projection,
            ops,
            block,
            prepared: false,
            steps,
            rotary,
            prefix,
            sampler,
            sample,
            position: 0,
        })
    }

    pub fn predict(&mut self) -> Result<(Array, Latents)> {
        let step = self
            .steps
            .get(self.position)
            .ok_or(Error::Contract("denoising already finished"))?;
        let project = |input: &Array, weight: &[Array; 2]| {
            self.projection.call(input, &weight[0], &weight[1])
        };
        let video = project(&self.sample.video, &self.patches.video_in)?;
        let audio = project(&self.sample.audio, &self.patches.audio_in)?;
        let mut hidden = Array::concat(&[&self.prefix, &audio, &video], 0)?;
        for (index, layer) in self.layers.iter().enumerate() {
            let norms = &layer.norms;
            let weights = &layer.weights;
            let mut inputs = vec![
                hidden,
                step.indices.clone(),
                self.rotary[0].clone(),
                self.rotary[1].clone(),
                self.modulation.blocks[index].clone(),
                norms.attention.clone(),
                norms.mlp.clone(),
                norms.query.clone(),
                norms.key.clone(),
            ];
            for matrix in [
                &weights.qkv,
                &weights.attention_out,
                &weights.gate_up,
                &weights.down,
            ] {
                inputs.extend([matrix.words().clone(), matrix.scales().clone()]);
            }
            let mut outputs = if self.prepared {
                self.block.call(&inputs)?
            } else {
                let result = self.block.prepare(&inputs)?;
                self.prepared = true;
                result
            };
            hidden = outputs.remove(0);
            self.stream.async_eval(std::slice::from_ref(&hidden))?;
        }
        let head = |start: usize, indices: &Array, weight: &[Array; 2]| -> Result<Array> {
            let slice = hidden.slice_axis(0, start, start + indices.shape()[0])?;
            let normalized = self.ops.modulation.normalize(
                &slice,
                &self.patches.final_gain,
                &self.modulation.output,
                indices,
                0,
            )?;
            project(&normalized, weight)
        };
        let audio_start = self.layout.text_rows + self.layout.anchor_rows();
        let video_start = audio_start + self.layout.audio_rows();
        let velocity = Latents {
            video: head(video_start, &step.video, &self.patches.video_out)?,
            audio: head(audio_start, &step.audio, &self.patches.audio_out)?,
        };
        Ok((hidden, velocity))
    }

    pub fn advance(&mut self, velocity: &Latents) -> Result<()> {
        let next = self.sampler.step(self.position, &self.sample, velocity)?;
        self.stream
            .eval(&[next.video.clone(), next.audio.clone()])?;
        self.sample = next;
        self.position += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<Latents> {
        while self.position < self.steps.len() {
            let (_, velocity) = self.predict()?;
            self.advance(&velocity)?;
        }
        let latents = self.layout.unpack(&self.sample)?;
        self.stream
            .eval(&[latents.video.clone(), latents.audio.clone()])?;
        Ok(latents)
    }
}

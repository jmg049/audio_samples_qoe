//! Audio preprocessing for SCOREQ: arbitrary input → 16 kHz mono f32,
//! zero-padded to a multiple of the wav2vec2 CNN stride.
//!
//! Mirrors upstream `load_processing` + `dynamic_pad`.
//!
//! Resampler fidelity: upstream resamples with torchaudio's `sinc_interp_hann`
//! kernel; we use `rubato` (`ResamplingQuality::High`, via `audio_samples`).
//! Measured against a torchaudio oracle on real 48 kHz speech, this costs
//! ~0.05–0.09 MOS versus upstream. Inputs already at 16 kHz bypass resampling
//! and therefore match upstream exactly — feed 16 kHz audio when upstream
//! conformance matters.

use audio_samples::operations::ResamplingQuality;
use audio_samples::operations::types::MonoConversionMethod;
use audio_samples::{
    AudioChannelOps, AudioProcessing, AudioSamples, AudioTypeConversion, StandardSample,
};
use core::num::NonZeroU32;

use crate::error::AudioQoEResult;

/// wav2vec2 feature-extractor total stride; input length must be a multiple.
const PADDING_MULTIPLE: usize = 320;
/// SCOREQ operates at 16 kHz.
const TARGET_SR: NonZeroU32 = audio_samples::sample_rate!(16_000);

/// Produce the model input vector: 16 kHz mono f32, padded to a multiple of 320.
pub(crate) fn to_model_input<T: StandardSample>(
    audio: &AudioSamples<'_, T>,
) -> AudioQoEResult<Vec<f32>> {

    let mut samples = audio.as_f32().to_mono(MonoConversionMethod::Average)?.resample(TARGET_SR, ResamplingQuality::High)?.as_vec();
    let remainder = samples.len() % PADDING_MULTIPLE;
    if remainder != 0 {
        samples.resize(samples.len() + (PADDING_MULTIPLE - remainder), 0.0);
    }
    Ok(samples)
}

//! Python bindings for `audio_samples_qoe`.
//!
//! Compiled into the private extension module `audio_samples_qoe._native`
//! (gated behind the `python` Cargo feature). The public, documented, typed
//! API lives in the `audio_samples_qoe` Python package next to this crate —
//! it forwards `audio_samples.AudioSamples` objects and paths straight
//! through to the functions defined here. Every entry point takes an
//! `audio_samples.AudioSamples` instance or a path directly; paths are
//! decoded via `audio_samples.read()`.

use std::num::NonZeroU32;

use audio_samples::{AudioData, AudioSamples};
use ndarray::{ArrayViewD, Ix1, Ix2};
use numpy::{AllowTypeChange, PyArrayLikeDyn};
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyIOError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyString;

use crate::{AudioQoEError, AudioSamplesQoE, VisqolOptions};
#[cfg(feature = "scoreq")]
use crate::{Scoreq, ScoreqDomain, ScoreqMode};

create_exception!(
    _native,
    VisqolError,
    PyException,
    "Raised when the ViSQOL computation itself fails.\n\n\
     This covers errors inside the metric pipeline — e.g. signals that are\n\
     too short to extract a single analysis patch, resampling failures, or\n\
     alignment failures. Invalid arguments raise ``ValueError`` or\n\
     ``TypeError`` instead, and unreadable files raise ``OSError``."
);

#[cfg(feature = "scoreq")]
create_exception!(
    _native,
    ScoreqError,
    PyException,
    "Raised when the SCOREQ computation itself fails.\n\n\
     This covers errors inside the metric pipeline — e.g. model-weight\n\
     download failures or calling ``predict``/``predict_ref`` on a model\n\
     loaded for the other mode. Invalid arguments raise ``ValueError`` or\n\
     ``TypeError`` instead, and unreadable files raise ``OSError``."
);

/// Map a core-library error onto the appropriate Python exception type.
fn qoe_err(e: AudioQoEError) -> PyErr {
    match e {
        AudioQoEError::IOError(io) => PyIOError::new_err(io.to_string()),
        #[cfg(feature = "scoreq")]
        AudioQoEError::ScoreqError(msg) => ScoreqError::new_err(msg),
        other => VisqolError::new_err(other.to_string()),
    }
}

fn options_for_mode(mode: &str) -> PyResult<VisqolOptions> {
    match mode {
        "audio" => Ok(VisqolOptions::audio()),
        "speech" => Ok(VisqolOptions::speech()),
        other => Err(PyValueError::new_err(format!(
            "mode must be 'audio' or 'speech', got {other:?}"
        ))),
    }
}

#[cfg(feature = "scoreq")]
fn scoreq_domain(domain: &str) -> PyResult<ScoreqDomain> {
    match domain {
        "natural" => Ok(ScoreqDomain::Natural),
        "synthetic" => Ok(ScoreqDomain::Synthetic),
        other => Err(PyValueError::new_err(format!(
            "domain must be 'natural' or 'synthetic', got {other:?}"
        ))),
    }
}

#[cfg(feature = "scoreq")]
fn scoreq_mode(mode: &str) -> PyResult<ScoreqMode> {
    match mode {
        "nr" => Ok(ScoreqMode::Nr),
        "ref" => Ok(ScoreqMode::Ref),
        other => Err(PyValueError::new_err(format!(
            "mode must be 'nr' or 'ref', got {other:?}"
        ))),
    }
}

/// Convert a NumPy view into an owned `AudioSamples` buffer.
///
/// Accepts 1-D (mono) or 2-D `(channels, samples)` arrays; anything else is a
/// `ValueError`. `name` identifies the offending argument in error messages.
fn to_audio(
    arr: ArrayViewD<'_, f64>,
    sample_rate: u32,
    name: &str,
) -> PyResult<AudioSamples<'static, f64>> {
    let rate = NonZeroU32::new(sample_rate).ok_or_else(|| {
        PyValueError::new_err(format!("{name}: sample rate must be a positive integer, got 0"))
    })?;
    let data = match arr.ndim() {
        1 => {
            let mono = arr
                .to_owned()
                .into_dimensionality::<Ix1>()
                .expect("ndim checked above");
            AudioData::new_mono(mono)
        }
        2 => {
            let multi = arr
                .to_owned()
                .into_dimensionality::<Ix2>()
                .expect("ndim checked above");
            AudioData::new_multi(multi)
        }
        n => {
            return Err(PyValueError::new_err(format!(
                "{name}: expected a 1-D mono array or a 2-D (channels, samples) array, \
                 got a {n}-D array"
            )));
        }
    };
    let data = data.map_err(|e| PyValueError::new_err(format!("{name}: {e}")))?;
    Ok(AudioSamples::new(data, rate))
}

/// Normalise a Python argument — an `audio_samples.AudioSamples` instance or
/// a path (`str`/`os.PathLike`) — into this crate's own `AudioSamples<f64>`.
/// `name` identifies the offending argument in error messages.
fn coerce(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<AudioSamples<'static, f64>> {
    let audio_samples_mod = PyModule::import(py, "audio_samples")?;

    let audio_obj = if obj.is_instance_of::<PyString>() || obj.hasattr("__fspath__")? {
        let path = PyModule::import(py, "os")?
            .call_method1("fspath", (obj,))?
            .extract::<String>()?;
        audio_samples_mod
            .call_method1("read", (path,))
            .map_err(|e| PyIOError::new_err(e.value(py).to_string()))?
    } else if obj.is_instance(&audio_samples_mod.getattr("AudioSamples")?)? {
        obj.clone()
    } else {
        return Err(PyTypeError::new_err(format!(
            "{name} must be an audio_samples.AudioSamples, str, or os.PathLike, got \
             {}; wrap raw sample arrays with audio_samples.AudioSamples.new_mono(arr, \
             sample_rate) or new_multi",
            obj.get_type().name()?
        )));
    };

    // as_f64() normalises integer sample formats to [-1, 1].
    let f64_obj = audio_obj.call_method0("as_f64")?;
    let rate: u32 = f64_obj.getattr("sample_rate")?.extract()?;
    // Go through `numpy.asarray` explicitly rather than extracting
    // `PyArrayLikeDyn` straight from `f64_obj`: for a dynamic-dimension,
    // `AllowTypeChange` target, `PyArrayLikeDyn` first tries a flat `Vec<T>`
    // sequence extraction before falling back to the array protocol, which
    // misinterprets a 2-D `AudioSamples` object.
    let np_array =
        PyModule::import(py, "numpy")?.call_method1("asarray", (f64_obj, "float64"))?;
    let arr: PyArrayLikeDyn<'_, f64, AllowTypeChange> = np_array.extract()?;
    to_audio(arr.as_array(), rate, name)
}

/// Compute the ViSQOL score. Private — use ``audio_samples_qoe.visqol``.
///
/// ``reference`` and ``degraded`` are each an ``audio_samples.AudioSamples``
/// instance or a path (``str``/``os.PathLike``); ``mode`` is ``"audio"`` or
/// ``"speech"``. Returns the MOS-LQO score in [1.0, 5.0]. The GIL is
/// released while the score is computed.
#[pyfunction]
#[pyo3(signature = (reference, degraded, mode))]
fn _score(py: Python<'_>, reference: &Bound<'_, PyAny>, degraded: &Bound<'_, PyAny>, mode: &str) -> PyResult<f64> {
    let opts = options_for_mode(mode)?;
    let ref_audio = coerce(py, reference, "reference")?;
    let deg_audio = coerce(py, degraded, "degraded")?;
    py.detach(|| ref_audio.visqol_with_options(&deg_audio, &opts))
        .map_err(qoe_err)
}

/// A loaded SCOREQ model. Private — use ``audio_samples_qoe.Scoreq``.
///
/// Wraps the ONNX Runtime session; construction downloads model weights on
/// first use (~378 MB, cached under ``~/.cache/scoreq/``) and loads the
/// session, so instances should be created once and reused across calls.
#[cfg(feature = "scoreq")]
#[pyclass(name = "_Scoreq")]
struct PyScoreq {
    inner: Scoreq,
}

#[cfg(feature = "scoreq")]
#[pymethods]
impl PyScoreq {
    /// Load the model for `domain` ("natural"/"synthetic") and `mode`
    /// ("nr"/"ref"). The GIL is released while the model loads.
    #[new]
    fn new(py: Python<'_>, domain: &str, mode: &str) -> PyResult<Self> {
        let domain = scoreq_domain(domain)?;
        let mode = scoreq_mode(mode)?;
        let inner = py.detach(|| Scoreq::new(domain, mode)).map_err(qoe_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn domain(&self) -> &'static str {
        match self.inner.domain() {
            ScoreqDomain::Natural => "natural",
            ScoreqDomain::Synthetic => "synthetic",
        }
    }

    #[getter]
    fn mode(&self) -> &'static str {
        match self.inner.mode() {
            ScoreqMode::Nr => "nr",
            ScoreqMode::Ref => "ref",
        }
    }

    /// No-reference MOS prediction. Private — use ``Scoreq.predict``.
    ///
    /// ``test`` is an ``audio_samples.AudioSamples`` instance or a path.
    fn _predict(&mut self, py: Python<'_>, test: &Bound<'_, PyAny>) -> PyResult<f64> {
        let test_audio = coerce(py, test, "test")?;
        py.detach(|| self.inner.predict(&test_audio)).map_err(qoe_err)
    }

    /// Reference-based embedding distance. Private — use ``Scoreq.predict_ref``.
    ///
    /// ``test`` and ``reference`` are each an ``audio_samples.AudioSamples``
    /// instance or a path.
    fn _predict_ref(
        &mut self,
        py: Python<'_>,
        test: &Bound<'_, PyAny>,
        reference: &Bound<'_, PyAny>,
    ) -> PyResult<f64> {
        let test_audio = coerce(py, test, "test")?;
        let ref_audio = coerce(py, reference, "reference")?;
        py.detach(|| self.inner.predict_ref(&test_audio, &ref_audio))
            .map_err(qoe_err)
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("VisqolError", m.py().get_type::<VisqolError>())?;
    m.add_function(wrap_pyfunction!(_score, m)?)?;
    #[cfg(feature = "scoreq")]
    {
        m.add("ScoreqError", m.py().get_type::<ScoreqError>())?;
        m.add_class::<PyScoreq>()?;
    }
    Ok(())
}

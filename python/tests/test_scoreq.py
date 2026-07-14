"""End-to-end tests for the audio_samples_qoe SCOREQ Python bindings.

SCOREQ models are downloaded on first use (~378 MB per domain/mode pair)
into ``~/.cache/scoreq/onnx-models/``. Tests that need a model not already
cached there are skipped rather than triggering the download.
"""

from pathlib import Path

import numpy as np
import pytest

import audio_samples_qoe

if not getattr(audio_samples_qoe, "ScoreqError", None):
    pytest.skip("built without the `scoreq` Cargo feature", allow_module_level=True)

from audio_samples import AudioSamples

from audio_samples_qoe import Scoreq, ScoreqError

CACHE_DIR = Path.home() / ".cache" / "scoreq" / "onnx-models"

MODEL_FILES = {
    ("natural", "nr"): "adapt_nr_telephone.onnx",
    ("natural", "ref"): "fixed_nmr_telephone.onnx",
    ("synthetic", "nr"): "adapt_nr_synthetic.onnx",
    ("synthetic", "ref"): "fixed_nmr_synthetic.onnx",
}

RATE = 16_000


def cached(domain: str, mode: str) -> bool:
    return (CACHE_DIR / MODEL_FILES[(domain, mode)]).exists()


def require_cached(domain: str, mode: str) -> None:
    if not cached(domain, mode):
        pytest.skip(
            f"{domain}/{mode} model not cached; skipping to avoid a ~378 MB download"
        )


def sine(freq: float = 220.0, seconds: float = 3.0, rate: int = RATE) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return np.sin(2 * np.pi * freq * t)


def mono(samples: np.ndarray, rate: int = RATE) -> AudioSamples:
    return AudioSamples.new_mono(samples, rate)


def test_nr_predict_is_finite_and_deterministic():
    require_cached("natural", "nr")
    model = Scoreq(domain="natural", mode="nr")
    x = mono(sine())
    mos1 = model.predict(x)
    mos2 = model.predict(x)
    assert np.isfinite(mos1)
    assert 1.0 <= mos1 <= 5.0
    assert mos1 == mos2


def test_nr_model_rejects_predict_ref():
    require_cached("natural", "nr")
    model = Scoreq(domain="natural", mode="nr")
    x = mono(sine())
    with pytest.raises(ScoreqError):
        model.predict_ref(x, x)


def test_nr_model_reports_domain_and_mode():
    require_cached("natural", "nr")
    model = Scoreq(domain="natural", mode="nr")
    assert model.domain == "natural"
    assert model.mode == "nr"


def test_ref_self_distance_near_zero():
    require_cached("natural", "ref")
    model = Scoreq(domain="natural", mode="ref")
    x = mono(sine())
    assert model.predict_ref(x, x) == pytest.approx(0.0, abs=1e-4)


def test_ref_degraded_farther_than_self():
    require_cached("natural", "ref")
    model = Scoreq(domain="natural", mode="ref")
    rng = np.random.default_rng(0)
    ref = sine()
    deg = ref + rng.normal(0.0, 0.1, ref.shape)
    self_dist = model.predict_ref(mono(ref), mono(ref))
    cross_dist = model.predict_ref(mono(deg), mono(ref))
    assert cross_dist > self_dist


def test_ref_model_rejects_predict():
    require_cached("natural", "ref")
    model = Scoreq(domain="natural", mode="ref")
    x = mono(sine())
    with pytest.raises(ScoreqError):
        model.predict(x)


def test_file_path_input_accepted(tmp_path):
    require_cached("natural", "nr")
    from audio_samples import save

    path = tmp_path / "test.wav"
    save(str(path), mono(sine()))
    model = Scoreq(domain="natural", mode="nr")
    mos_from_path = model.predict(path)
    mos_from_str = model.predict(str(path))
    assert mos_from_path == pytest.approx(mos_from_str)


def test_missing_file_raises_oserror(tmp_path):
    require_cached("natural", "nr")
    model = Scoreq(domain="natural", mode="nr")
    with pytest.raises(OSError):
        model.predict(tmp_path / "nope.wav")


def test_bad_domain_rejected():
    with pytest.raises(ValueError, match="domain"):
        Scoreq(domain="music", mode="nr")  # type: ignore[arg-type]


def test_bad_mode_rejected():
    with pytest.raises(ValueError, match="mode"):
        Scoreq(domain="natural", mode="bogus")  # type: ignore[arg-type]


def test_raw_array_rejected_with_helpful_message():
    require_cached("natural", "nr")
    model = Scoreq(domain="natural", mode="nr")
    x = sine()
    with pytest.raises(TypeError, match="new_mono"):
        model.predict(x)  # type: ignore[arg-type]


def test_public_api_surface():
    for name in ("Scoreq", "ScoreqDomain", "ScoreqError", "ScoreqMode"):
        assert hasattr(audio_samples_qoe, name), name
    assert issubclass(ScoreqError, Exception)


def test_docstrings_present():
    assert "SCOREQ" in Scoreq.__doc__
    assert Scoreq.predict.__doc__
    assert Scoreq.predict_ref.__doc__
    assert ScoreqError.__doc__

"""Type stubs for the private extension module ``audio_samples_qoe._native``.

The public API is ``audio_samples_qoe.visqol`` and ``audio_samples_qoe.Scoreq``
— see the package ``__init__``. This module only carries the low-level
functions/classes they dispatch to. Every entry point takes an
``audio_samples.AudioSamples`` instance or a path directly; there is no raw
ndarray-and-sample-rate boundary anywhere in this API.
"""

from os import PathLike
from typing import Literal, Union

from audio_samples import AudioSamples

__version__: str

_AudioInput = Union[AudioSamples, str, "PathLike[str]"]

class VisqolError(Exception):
    """Raised when the ViSQOL computation itself fails.

    This covers errors inside the metric pipeline — e.g. signals that are
    too short to extract a single analysis patch, resampling failures, or
    alignment failures. Invalid arguments raise ``ValueError`` or
    ``TypeError`` instead, and unreadable files raise ``OSError``.
    """

def _score(
    reference: _AudioInput,
    degraded: _AudioInput,
    mode: Literal["audio", "speech"],
) -> float:
    """Compute the ViSQOL score. Private — use ``audio_samples_qoe.visqol``.

    ``reference`` and ``degraded`` are each an ``audio_samples.AudioSamples``
    instance or a path. ``mode`` is ``"audio"`` or ``"speech"``. Returns the
    MOS-LQO score in [1.0, 5.0]. The GIL is released while the score is
    computed.
    """

class ScoreqError(Exception):
    """Raised when the SCOREQ computation itself fails.

    This covers errors inside the metric pipeline — e.g. model-weight
    download failures or calling ``predict``/``predict_ref`` on a model
    loaded for the other mode. Invalid arguments raise ``ValueError`` or
    ``TypeError`` instead, and unreadable files raise ``OSError``.
    """

class _Scoreq:
    """A loaded SCOREQ model. Private — use ``audio_samples_qoe.Scoreq``."""

    def __init__(
        self, domain: Literal["natural", "synthetic"], mode: Literal["nr", "ref"]
    ) -> None: ...
    @property
    def domain(self) -> Literal["natural", "synthetic"]: ...
    @property
    def mode(self) -> Literal["nr", "ref"]: ...
    def _predict(self, test: _AudioInput) -> float: ...
    def _predict_ref(self, test: _AudioInput, reference: _AudioInput) -> float: ...

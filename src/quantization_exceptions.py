"""Shared exception type for optional GPU-only quantization paths."""


class QuantizationUnavailable(Exception):
    """
    Raised when GPTQ/AWQ cannot run (missing CUDA, missing optional wheels, etc.).

    The experiment driver logs these as ``status=skipped`` with the message in
    ``error_message``, not as hard failures.
    """

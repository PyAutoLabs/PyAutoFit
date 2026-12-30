import warnings


def warn_deprecated(name: str, instead: str):
    """
    Warn, as a ``FutureWarning`` so end users see it, that ``name`` is deprecated.

    Call it directly from the deprecated function, so that the warning points at the
    line which used it.
    """
    warnings.warn(
        f"{name} is deprecated and will be removed in a future release: {instead}.",
        FutureWarning,
        stacklevel=3,
    )

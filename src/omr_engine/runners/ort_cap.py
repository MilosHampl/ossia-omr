"""Cap onnxruntime intra/inter-op threads for engines that build their own InferenceSession (oemer, homr).

Env OMP_NUM_THREADS does not affect ORT's own thread pool, so patch InferenceSession.__init__ to inject
SessionOptions(intra_op_num_threads=N) when the caller did not set one.
"""
from __future__ import annotations

import os


def cap(n: int | None = None) -> int:
    import onnxruntime as ort

    n = n or int(os.environ.get("OMR_ORT_THREADS", "4"))
    orig = ort.InferenceSession.__init__

    def patched(self, path_or_bytes, sess_options=None, *args, **kwargs):  # noqa: ANN001
        if sess_options is None:
            sess_options = ort.SessionOptions()
        if not sess_options.intra_op_num_threads:
            sess_options.intra_op_num_threads = n
        if not sess_options.inter_op_num_threads:
            sess_options.inter_op_num_threads = 1
        return orig(self, path_or_bytes, sess_options, *args, **kwargs)

    ort.InferenceSession.__init__ = patched  # type: ignore[method-assign]
    return n

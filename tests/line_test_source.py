"""Process-boundary doubles for fast PLC/HMI tests, never imported by production."""

from unittest.mock import Mock, patch
from rtl_runtime import FIXTURES


def simulator_output(w):
    proc = w.runner.process = Mock()
    proc.readAllStandardOutput.return_value = (
        FIXTURES / "nailong_0590.txt"
    ).read_bytes()
    w.runner.finish(proc, False, 0)


def stub_process(case, w, immediate=True):
    """Keep real submit(), RGB565 serialization, finish(), signal checks and PLC."""
    w.runner.compiled = True
    path = next(path for path in w.upstream if path.endswith("/nailong_0590.jpg"))
    sample = patch("line_hmi.random.choice", return_value=path)
    sample.start()
    case.addCleanup(sample.stop)
    launch = patch.object(
        w.runner,
        "launch",
        side_effect=(lambda compile_first: simulator_output(w)) if immediate else None,
    )
    calls = launch.start()
    case.addCleanup(launch.stop)
    return calls

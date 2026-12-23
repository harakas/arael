"""An unsuccessful load must leave the generated bindings ready for retry."""

import ctypes
import importlib
import os
import pathlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "model/python"))
from cxx_fit import fit

path = os.environ["ARAEL_CAPI"]
lib = ctypes.CDLL(path)
names = [name for name, _, _ in fit._f.SIGS]


def check_stale_file(module, attr, consumer):
    with patch.object(module, attr, None):
        try:
            importlib.reload(consumer)
        except ImportError as error:
            assert "different ABIs" in str(error), error
        else:
            raise AssertionError("a stale Python support file was accepted")


check_stale_file(fit._solver, "_ABI_REVISION", fit._f)
check_stale_file(fit._f, "_ABI", fit)


def check_failure(candidate, reason):
    with patch.object(ctypes, "CDLL", return_value=candidate):
        try:
            fit.load(path)
        except fit.AraelError as error:
            assert reason in str(error) and path in str(error), error
        else:
            raise AssertionError("an incompatible library was accepted")
    assert fit._lib is None
    assert not any(hasattr(fit._f, name) for name in names)


check_failure(object(), "fit_arael_abi")


class WrongModel:
    @staticmethod
    def fit_arael_abi():
        return b"incompatible"


check_failure(WrongModel(), "incompatible")


class MissingLastSymbol:
    def __getattr__(self, name):
        if name == names[-1]:
            raise AttributeError(name)
        return getattr(lib, name)


check_failure(MissingLastSymbol(), names[-1])

# A successful retry publishes one complete table even on concurrent first use.
start = threading.Barrier(4, timeout=10)


def construct(_):
    start.wait()
    return fit.SparseOptions()


with patch.object(ctypes, "CDLL", wraps=ctypes.CDLL) as open_library:
    with ThreadPoolExecutor(max_workers=4) as pool:
        options = list(pool.map(construct, range(4)))
    assert open_library.call_count == 1
assert fit._lib is not None
assert all(hasattr(fit._f, name) for name in names)
fit.Fit().free()

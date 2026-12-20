from numpy.typing import NDArray
from typing import Any, TypeAlias, TypeVar
import numpy as np

_Integer = TypeVar('_Integer', bound=np.integer[Any])
_Number = TypeVar('_Number', bound=np.integer[Any] | np.floating[Any])
_Index: TypeAlias = int | np.integer[Any]
_Value: TypeAlias = int | float | np.integer[Any] | np.floating[Any]

__all__ = ['atomic_add', 'atomic_max', 'atomic_min', 'atomic_sub', 'atomic_xchg']

def atomic_add(ary: NDArray[_Number], i: _Index | tuple[_Index, ...], v: _Value) -> _Number:
    """
    Atomically, perform `ary[i] += v` and return the previous v of `ary[i]`.

    i must be a simple i for a single element of ary. Broadcasting and vector operations are not supported.

    This should be used from numba compiled code.
    """

def atomic_sub(ary: NDArray[_Number], i: _Index | tuple[_Index, ...], v: _Value) -> _Number:
    """
    Atomically, perform `ary[i] -= v` and return the previous v of `ary[i]`.

    i must be a simple i for a single element of ary. Broadcasting and vector operations are not supported.

    This should be used from numba compiled code.
    """

def atomic_max(ary: NDArray[_Integer], i: _Index | tuple[_Index, ...], v: _Value) -> _Integer:
    """
    Atomically, perform `ary[i] = max(ary[i], v)` and return the previous v of `ary[i]`.
    This operation does not support floating-point values.

    i must be a simple i for a single element of ary. Broadcasting and vector operations are not supported.

    This should be used from numba compiled code.
    """

def atomic_min(ary: NDArray[_Integer], i: _Index | tuple[_Index, ...], v: _Value) -> _Integer:
    """
    Atomically, perform `ary[i] = min(ary[i], v)` and return the previous v of `ary[i]`.
    This operation does not support floating-point values.

    i must be a simple i for a single element of ary. Broadcasting and vector operations are not supported.

    This should be used from numba compiled code.
    """

def atomic_xchg(ary: NDArray[_Number], i: _Index | tuple[_Index, ...], v: _Value) -> _Number:
    """
    Atomically, perform `ary[i] = v` and return the previous v of `ary[i]`.

    i must be a simple i for a single element of ary. Broadcasting and vector operations are not supported.

    This should be used from numba compiled code.
    """

from kittenlearn._core import Tensor

__all__ = ["log_softmax", "relu", "sigmoid", "softmax", "tanh"]


def relu(x: Tensor) -> Tensor:
    """``max(x, 0)``, element by element."""
    return x.relu()


def sigmoid(x: Tensor) -> Tensor:
    """``1 / (1 + exp(-x))``, element by element."""
    return x.sigmoid()


def tanh(x: Tensor) -> Tensor:
    """The hyperbolic tangent, element by element."""
    return x.tanh()


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Exponentials scaled to sum to 1 along ``axis``."""
    return x.softmax(axis)


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    """The logarithm of ``softmax``, without overflowing on large values."""
    return x.log_softmax(axis)

import numpy as np
from .base import Criterion
from .activations import LogSoftmax


class MSELoss(Criterion):
    """
    Mean squared error criterion
    """
    def compute_output(self, input: np.ndarray, target: np.ndarray) -> float:
        assert input.shape == target.shape, 'input and target shapes not matching'
        loss = np.sum((input - target) ** 2) / (input.shape[0] * input.shape[1])
        return loss.astype(input.dtype)

    def compute_grad_input(self, input: np.ndarray, target: np.ndarray) -> np.ndarray:
        assert input.shape == target.shape, 'input and target shapes not matching'
        grad = 2.0 * (input - target) / (input.shape[0] * input.shape[1])
        return grad.astype(input.dtype)


class CrossEntropyLoss(Criterion):
    """
    Cross-entropy criterion over distribution logits
    """
    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.log_softmax = LogSoftmax()
        self.label_smoothing = label_smoothing

    def compute_output(self, input: np.ndarray, target: np.ndarray) -> float:
        logp = self.log_softmax.compute_output(input)
        B, C = input.shape
        if self.label_smoothing and self.label_smoothing > 0.0:
            eps = self.label_smoothing
            q = np.full_like(logp, eps / C)
            q[np.arange(B), target] = (1.0 - eps) + eps / C
            loss = -np.sum(q * logp, axis=1).mean()
        else:
            loss = -logp[np.arange(B), target].mean()
        return loss.astype(input.dtype)

    def compute_grad_input(self, input: np.ndarray, target: np.ndarray) -> np.ndarray:
        B, C = input.shape
        if self.label_smoothing and self.label_smoothing > 0.0:
            eps = self.label_smoothing
            q = np.full((B, C), eps / C, dtype=input.dtype)
            q[np.arange(B), target] = (1.0 - eps) + eps / C
        else:
            q = np.zeros((B, C), dtype=input.dtype)
            q[np.arange(B), target] = 1.0
        grad = -1.0 / B * self.log_softmax.compute_grad_input(input, q)
        return grad.astype(input.dtype)

from typing import Optional

import numpy as np
import torch
from scipy.special import logsumexp as scipy_logsumexp
from torch import Tensor
from grelu.transforms.prediction_transforms import Specificity

LOGSUMEXP = "logsumexp"


class AdvancedSpecificity(Specificity):
    """
    Extended Specificity class to support:
    1. Weighted MinGap: Separate weights for ON and OFF targets.
    2. Bent MinGap: Applies g(x) = x - exp(-x) + 1 to penalize high off-target activity.
    3. Clamping: Constrains predictions to [min, max] before bending.
    4. LogSumExp MinGap: off_aggfunc="logsumexp" gives ON - logsumexp(OFF), the
       smooth max.
    """
    def __init__(
        self,

        on_tasks,
        off_tasks=None,
        on_aggfunc="mean",
        off_aggfunc="max",
        compare_func="subtract",
        model=None,
        positions=None,
        length_aggfunc="sum",
        off_weight: float = 1.0,
        use_bending: bool = False,
        clip_min: Optional[float] = None,
        clip_max: Optional[float] = None,
    ):
        self.use_logsumexp = (off_aggfunc == LOGSUMEXP)
        if self.use_logsumexp:
            off_aggfunc = "max"

        # Initialize parent
        super().__init__(
            on_tasks=on_tasks,
            off_tasks=off_tasks,
            on_aggfunc=on_aggfunc,
            off_aggfunc=off_aggfunc,
            off_weight=off_weight,
            positions=positions,
            length_aggfunc=length_aggfunc,
            compare_func=compare_func,
            model=model
        )
        
        self.off_weight = off_weight 
        self.use_bending = use_bending
        self.clip_min = clip_min
        self.clip_max = clip_max

    def _off_logsumexp(self, x, is_tensor=True):
        agg = self.off_transform
        x = agg.filter(x)
        if is_tensor:
            if agg.length_aggfunc is not None:
                x = agg.length_aggfunc(x, axis=-1, keepdims=True)
            return torch.logsumexp(x, dim=-2, keepdim=True)
        if agg.length_aggfunc_numpy is not None:
            x = agg.length_aggfunc_numpy(x, axis=-1, keepdims=True)
        return scipy_logsumexp(x, axis=-2, keepdims=True)

    def _apply_bending(self, x):
        """Applies g(x) = x - e^(-x) + 1"""
        if isinstance(x, torch.Tensor):
            return x - torch.exp(-x) + 1
        return x - np.exp(-x) + 1

    def _process_values(self, x, is_tensor=True):
        # 1. Clamping (Crucial for Bent MinGap to prevent exploding gradients)
        if self.clip_min is not None or self.clip_max is not None:
            if is_tensor:
                x = torch.clamp(x, min=self.clip_min, max=self.clip_max)
            else:
                x = np.clip(x, a_min=self.clip_min, a_max=self.clip_max)

        # 2. Bending
        if self.use_bending:
            x = self._apply_bending(x)
        
        return x

    def forward(self, x: Tensor) -> Tensor:
        # 1. Aggregate
        on = self.on_transform(x)
        off = self._off_logsumexp(x, is_tensor=True) if self.use_logsumexp \
            else self.off_transform(x)

        # 2. Clamp & Bend (Pre-processing)
        on = self._process_values(on, is_tensor=True)
        off = self._process_values(off, is_tensor=True)

        # 3. Apply Weights (Weighted MinGap)
        off = off * self.off_weight

        # 4. Compare (MinGap: on - off)
        return self.compare_func(on, off)

    def compute(self, x: np.ndarray) -> np.ndarray:
        # 1. Aggregate
        on = self.on_transform.compute(x)
        off = self._off_logsumexp(x, is_tensor=False) if self.use_logsumexp \
            else self.off_transform.compute(x)

        # 2. Clamp & Bend
        on = self._process_values(on, is_tensor=False)
        off = self._process_values(off, is_tensor=False)

        # 3. Apply Weights
        off = off * self.off_weight

        # 4. Compare
        return self.compare_func_numpy(on, off)

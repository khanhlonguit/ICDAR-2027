"""Training-free looping at inference: apply a contiguous window of decoder layers K times with shared weights.

  naive   x <- g(x)
  damped  x <- x + (1/K) (g(x) - x)        (Training-Free Looped Transformers, arXiv 2605.23872)

g is the window [start, start+length). K=1 is exactly the original model in both modes.

Cache policy (the window layers read the cache of earlier tokens in every iteration):
  exact  one cache per iteration: cached decoding equals a full forward pass of the looped model.
  last   all iterations read the same cache and only the last one writes it (the paper's stash pass). Cheaper, but
         iteration t of a new token sees the last-iteration states of earlier tokens.
"""

import copy


def _snapshot(layer):
    """Copy of a cache layer's state. Linear-attention states are updated in place, so tensors must be cloned."""
    return copy.deepcopy(layer.__dict__)


class DecoderLoop:
    def __init__(self, model, start, length, k, mode="damped", cache="exact"):
        layers = model.model.language_model.layers
        assert 0 <= start and length >= 1 and start + length <= len(layers) and k >= 1, (start, length, k)
        assert mode in ("naive", "damped") and cache in ("exact", "last"), (mode, cache)
        self.start, self.end, self.k, self.cache = start, start + length, k, cache
        self.step = 1 / k if mode == "damped" else 1.0
        self.layers = layers
        self.forwards = {i: layers[i].forward for i in range(start, self.end)}
        self.kwargs = {}
        for i in range(start, self.end):
            layers[i].forward = self._stub(i)

    def remove(self):
        for i in self.forwards:
            del self.layers[i].forward  # restores the class method

    def _stub(self, i):
        # Each layer gets its own attention mask from the model, so the window runs once the last one has been called.
        def forward(hidden_states, **kwargs):
            self.kwargs[i] = kwargs
            return self._run(hidden_states) if i == self.end - 1 else hidden_states

        return forward

    def _g(self, x):
        for i in range(self.start, self.end):
            x = self.forwards[i](x, **self.kwargs[i])
        return x

    def _run(self, x):
        pkv = self.kwargs[self.start].get("past_key_values")
        window = [] if pkv is None else [pkv.layers[i] for i in range(self.start, self.end)]
        if self.cache == "exact" and window and not hasattr(pkv, "_loop_states"):
            pkv._loop_states = [[_snapshot(c) for c in window] for _ in range(self.k)]
        before = [_snapshot(c) for c in window] if self.cache == "last" and self.k > 1 else None
        for t in range(self.k):
            if self.cache == "exact":
                for j, c in enumerate(window):
                    c.__dict__ = pkv._loop_states[t][j]
            elif t > 0:
                for j, c in enumerate(window):
                    c.__dict__ = copy.deepcopy(before[j])
            gx = self._g(x)
            x = gx if self.step == 1.0 else x + self.step * (gx - x)
        self.kwargs = {}
        return x

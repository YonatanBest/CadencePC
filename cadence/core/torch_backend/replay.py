"""Optional CUDA graph for repeated deterministic, clamped dense solves."""

from copy import copy
from dataclasses import replace

import torch

from ...layers.dense import Dense
from ..inference import Inference
from .inference import relax


class Replay:
    @staticmethod
    def supports(layers, cfg):
        return cfg.init in ("forward", "zeros") and all(
            type(layer.operation) is Dense
            # A hidden full or block map uses only matrix products. A supervised
            # readout with that map would require a synchronizing linear solve.
            and (
                layer.latent is None
                or layer.latent.diagonal
                or (layer.latent.rank is None and layer.loss is None)
            )
            and layer.activation in ("relu", "linear", "tanh", "sigmoid")
            for layer in layers
        )

    def __init__(self, plan, layers, fixed, cfg, options):
        self.inputs = {j: value.clone() for j, value in fixed.items()}
        self.layers = tuple(copy(layer) for layer in layers)
        for layer in self.layers:
            layer.params = {k: v.clone() for k, v in layer.params.items()}
            if layer.latent:
                layer.latent = replace(
                    layer.latent, parameters=(layer.latent.parameters[0].clone(),)
                )

        def solve():
            return relax(plan, self.layers, self.inputs, cfg, None, options, recording=True)

        with torch.cuda.device(options["device"]):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                solve()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.trace = solve()

    def __call__(self, layers, fixed):
        # Only the addresses are fixed. Refresh all inputs, including the two
        # parameter groups, after every task step or consolidation.
        for j, x in fixed.items():
            self.inputs[j].copy_(x)
        for dst, src in zip(self.layers, layers, strict=True):
            for key, p in src.params.items():
                dst.params[key].copy_(p)
            if dst.latent:
                dst.latent.parameters[0].copy_(src.latent.parameters[0])
        self.graph.replay()
        trace = self.trace
        if not torch.isfinite(trace.energy).all():
            raise FloatingPointError("Nonfinite inference energy. Reduce step_size.")
        # Adaptive T freezes individual rows. Trim the repeated tail and copy
        # snapshots so that subsequent replays cannot overwrite user results.
        end = int(trace.steps.max()) + 1

        def snapshot(values):
            return tuple(v.clone() for v in values)

        return Inference(
            snapshot(trace.states),
            snapshot(trace.errors),
            snapshot(trace.deltas),
            trace.energy[:end].clone(),
            trace.steps.clone(),
            trace.plan,
            trace.example_energies.clone(),
        )

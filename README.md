# CadencePC

CadencePC is a Python library for training neural networks with **predictive coding**. Its central idea is to separate two kinds of change. **Inference** adjusts the network’s internal states for the current input. **Learning** updates the parameters that the network carries forward to future inputs.

## How predictive coding works

CadencePC represents a network as a graph. Each node holds a state and predicts what that state should be from the nodes feeding into it. The difference between the state and its prediction is the node’s **local prediction error**.

A hidden state plays two roles. It receives a prediction from earlier nodes and helps predict the states of later nodes. Changing it can reduce its own error while increasing errors elsewhere. During inference, each hidden state uses feedback from both directions to balance these competing demands. This iterative process is called **relaxation**.

## How the network learns

During supervised training, CadencePC holds the inputs and targets fixed while the hidden states adjust. Learning then uses the inferred states and local errors to update each node’s parameters. When several nodes share parameters, CadencePC combines their contributions before applying the update.

In CadencePC’s [local learning design](VARIANTS.md#local-derivatives-and-feedback), feedback travels between neighboring states as they relax. Stage-wise predictors use derivatives of individual operations. A grouped PyTorch predictor can use its own output error to update several internal operations together. Derivatives stop at the predictor’s inputs and never cross the history of relaxation.

## Latent transformations

CadencePC can also learn how a node’s state is compared with its prediction. An optional transformation $V$ maps the state $z$ into the space where the prediction $\hat{z}$ is made. The local error becomes

$$
e = V(z) - \hat{z}.
$$

When $V$ is the identity, the node compares its state directly with its prediction. Learning $V$ lets the node adjust that relationship alongside its predictive weights.

Two optional mechanisms move these adjustments into the network’s weights. **Transfer** uses the current activity to update the transformation and weights together. **Consolidation** folds some or all of the transformation into compatible weights while preserving the equilibrium prediction.

## Prediction

With the input fixed and the output free, CadencePC can produce a prediction in one forward pass or refine it through relaxation. Both modes leave the learned parameters unchanged.

## PyTorch blocks

Use `cadence.torch.LocalGraph` to train residual MLPs, causal attention and convolutions with local prediction errors. The residual helpers default to a separate state at each stage. Pass `grouped=True` to keep one state per branch with Oja learning for internal features. Add `learning_rule="prediction_error"` to train the internal projections from the branch error.

For a decoder, stack [`cadence.torch.TransformerBlock` modules](VARIANTS.md#transformer-blocks). Each block defaults to grouped prediction errors for both attention and the MLP.

The following example trains one batch. Each call builds a fresh graph, and the model keeps its weights and V between batches.

```python
import torch
from torch import nn
from cadence.torch import CadencePC, LocalGraph, LocalTransform

class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(32, 64)
        self.up = nn.Linear(64, 128)
        self.down = nn.Linear(128, 64)
        self.v = LocalTransform(64, structure="diagonal")
        self.head = nn.Linear(64, 10)

    def groups(self):
        for layer in (self.input, self.up, self.down, self.head):
            yield tuple(layer.parameters())

    def transfer_pairs(self):
        return ()

    def features(self, x):
        graph = LocalGraph()
        h = graph.linear(x, self.input, "relu")
        h = graph.residual_mlp(h, self.up, self.down, gain=self.v)
        return graph, h

    def local_directions(self, x, y):
        graph, _ = self.features(x)
        return graph.solve(y, self.head, self.groups())

    def forward(self, x):
        _, h = self.features(x)
        return self.head(h.initial)

model = Classifier()
trainer = CadencePC(model)
x = torch.randn(16, 32)
rounds, residual = trainer.step(x, torch.arange(16) % 10)
with torch.inference_mode():
    predictions = model.eval()(x)
```

See [local graph components](VARIANTS.md#pytorch-local-graph-components) for attention, convolution and structured V.

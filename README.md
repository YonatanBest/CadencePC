# Cadence

Cadence trains tensor computation graphs using predictive coding. Each node predicts its own state from one or more parents. The solver relaxes free states, then learns from local prediction errors. Dense and convolutional layers can also learn a latent transformation $V$. NumPy is the default backend. The optional PyTorch backend runs the solver and local updates on CUDA or CPU.

**Start with [Fundamentals.ipynb](Fundamentals.ipynb)** to train a small CNN with integer class labels, dropout and batch normalization. [Graphs.ipynb](Graphs.ipynb) covers a two-head image model, an unrolled recurrent network and a custom trainable operation. [Cadence.ipynb](Cadence.ipynb) explores the dense API, learning rates, inference and consolidation on noisy parity data. The notebooks generate their data locally.

## Setup

Use Python 3.10 or later. Run these commands from the project root for the notebook environment.

```powershell
python -m pip install -e ".[notebook]"
python -m jupyterlab Fundamentals.ipynb
```

For the library alone, `python -m pip install -e .` installs the package with NumPy as its only runtime dependency. You can also import `cadence` directly when working from this folder with NumPy installed.

For recurrent layers, self-attention and Transformer blocks, add the optional PyTorch dependency in your environment.

```powershell
python -m pip install -e ".[torch]"
```

## Run on CUDA

[MNIST](experiments/MNIST.ipynb) trains a digit classifier. [Fashion-MNIST](experiments/FashionMNIST.ipynb) compares Cadence without V, diagonal V, block sizes 4, 8 and 16, and full V. Backpropagation provides a reference. Each seed uses matching initial weights, batches and Adam settings. Select the **Cadence CUDA** kernel in either notebook. The first cell prints the GPU name or a CPU fallback message.

The [Fashion-MNIST results](experiments/results/fashion_mnist_v.csv) record the 10-epoch run on an RTX 3070 Ti Laptop GPU, with one row per model and seed. Accuracy is a fraction, and columns ending in `_pp` are paired differences in percentage points. Training time includes all epochs. Predictive metrics use the checkpoint with the lowest validation cross-entropy. Bypass columns use the same checkpoint with V omitted during prediction.

[Transfer and consolidation](experiments/FashionMNIST_Transfer.ipynb) compares neither mechanism, continuous transfer, scheduled consolidation and both. It repeats each condition for block sizes 4, 8 and 16 and for full V. The [per-seed measurements](experiments/results/fashion_mnist_transfer.csv) use the same three seeds and validation rule as the V comparison. Each change in test accuracy is measured against the control with the same seed and structure.

Transfer scales the activity-dependent update by 0.1 every batch. Consolidation folds 10% of the correction into the readout every 25 batches. With both enabled, transfer comes first. The CSV reports the number of folds at checkpoint selection and across all 10 epochs. Compare the selected and final validation metrics to spot late deterioration. The deployment check separately folds the entire correction into a copy of each selected model and compares one-pass scores with equilibrium scores on all 10,000 test images.

Full V became unstable under this 10% schedule. A separate [CPU check on seed 42](experiments/results/fashion_mnist_full_stability.csv) tracked the output weight norms and validation metrics each epoch. At each scheduled fold we measured the largest absolute change in logits divided by the largest absolute pre-update logit on the first 128 validation examples, after projection. This stayed below 0.000001 even as the output weights grew. Reducing the fraction to 1% kept final validation accuracy above 88% in this single-seed check, with and without transfer. The CPU check used no test data.

[Adaptive transfer and consolidation](experiments/FashionMNIST_Adaptive.ipynb) uses the same splits, seeds, architecture and Adam settings. It caps both rates at 0.1, keeps the 25-batch schedule and compares 36 adaptive runs with the previous fixed and disabled controls. Nine extra Full V runs hold each rate at the mean measured during its corresponding adaptive run. This checks how much the timing of the updates matters. The [per-run CSV](experiments/results/fashion_mnist_adaptive.csv) includes rate ranges, output weight norms, final validation metrics and paired test differences. Training jobs overlapped on the GPU, so use the time column only as a rough guide.

For a fresh environment on Windows, these PowerShell commands install the CUDA 12.6 build used for these experiments. Choose a [compatible PyTorch build](https://pytorch.org/get-started/previous-versions/) for other driver versions.

```powershell
python -m venv .venv-cuda
.\.venv-cuda\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv-cuda\Scripts\python.exe -m pip install -e ".[notebook,torch]"
.\.venv-cuda\Scripts\python.exe -m ipykernel install --sys-prefix --name cadence-cuda --display-name "Cadence CUDA"
.\.venv-cuda\Scripts\jupyter.exe lab
```

To request CUDA explicitly in Python, set the device on the model. This raises an error if CUDA is unavailable.

```python
import torch
from cadence import Cadence, Dense, InferenceConfig

model = Cadence(
    784,
    [Dense(128, activation="relu", structure="diagonal"), Dense(10, use_v=False)],
    loss="cross_entropy",
    backend="torch",
    device="cuda",
    dtype="float32",
    training=InferenceConfig(steps=30, adaptive_t=True, init="forward"),
    cuda_graphs=True,
)
x = torch.rand(256, 784, device=model.device)
y = torch.randint(10, (256,), device=model.device)
trace = model.train_batch(x, y)
print(trace.energy.device, model.equilibrium(x).argmax(-1))
```

The model initializes weights once with NumPy for reproducibility. Parameters, latent maps, relaxation states, local updates and predictions then use PyTorch tensors on the selected device. NumPy inputs are accepted. Keep repeated batches on the device to avoid copying them each step. Diagnostics and update decisions read some scalars on the host. Use `tensor.cpu().numpy()` for plotting and `dtype="float64"` for close comparisons with NumPy. Setting `device="cuda"` also selects the torch backend automatically.

Optional `cuda_graphs=True` replays repeated label-clamped dense solves with forward or zero initialization and simple activations. Hidden layers can use identity, diagonal, block or full maps. Factorized maps and supervised readouts that require a matrix solve use regular PyTorch execution on the same device. Adaptive T freezes each settled example and records its active step count. Replay still executes the full step budget on the GPU. For a custom operation on this backend, implement `TorchOperation.compute` with PyTorch tensor operations.

## Choose a local optimizer

Pass an optimizer to `Cadence` to use it in `train_batch` and `fit` on NumPy, Torch CPU or CUDA. The components are available from `cadence` and `cadence.optimizers`. Omitting the optimizer preserves the original local gradient updates with separate rates for W and V.

```python
import numpy as np
from cadence import SGD, AdamW, Cadence, Dense, InferenceConfig

model = Cadence(
    4,
    [Dense(8, activation="relu"), Dense(3, use_v=False)],
    loss="cross_entropy",
    training=InferenceConfig(steps=5, init="forward", step_size=0.08),
    optimizer=SGD(lr=0.02, momentum=0.9, nesterov=True),
    seed=42,
)
x = np.eye(4)
y = np.array([0, 1, 2, 0])
history = model.fit(x, y, epochs=3, batch_size=2)
model.optimizer = AdamW(lr=0.001, v_lr=0.0005, weight_decay=0.01)
trace = model.train_batch(x, y)
```

| Component | Example | Update |
|---|---|---|
| SGD | `SGD(lr=0.02)` | Plain stochastic gradient descent |
| Momentum | `SGD(lr=0.02, momentum=0.9)` | Accumulate past gradient directions |
| Nesterov | `SGD(lr=0.02, momentum=0.9, nesterov=True)` | Combine the current gradient and momentum |
| Adagrad | `Adagrad(lr=0.01)` | Accumulate squared gradients per coordinate |
| RMSprop | `RMSprop(lr=0.001, alpha=0.99)` | Smooth squared gradients, with optional momentum |
| Adam | `Adam(lr=0.001, betas=(0.9, 0.999))` | Bias-correct the first and second moments |
| AdamW | `AdamW(lr=0.001, weight_decay=0.01)` | Apply weight decay separately from Adam's moment estimates |

The optimizer's `lr` sets the model-wide rate for task parameters and V. Set `v_lr` to choose a separate rate for the latent correction. Setting `v_lr=0` skips its gradient update. Transfer and consolidation remain independent. An explicit layer-level `LearningConfig` overrides both rates for that layer. The existing adaptive W/V flags can still estimate step sizes along the optimizer's directions. Inference momentum controls state relaxation independently of SGD momentum.

Optimizer `weight_decay` applies to all optimized tensors, including biases and latent parameters. `LearningConfig.weight_decay` separately decays only task weight arrays with two or more dimensions. Leave one at zero to avoid applying both. Gradient clipping in `LearningConfig` limits the proposed directions after the optimizer computes them.

Each model owns its history. Shared nodes accumulate their gradients before one optimizer update. An accepted update advances history once, including when the solver halves its trial step. Transfer and manual or scheduled consolidation preserve history. Assigning `model.optimizer` starts fresh history and keeps weights and batch counters. Assign `None` to restore the original model-wide learning rates. Growing a layer resets the history of resized layers.

Block, diagonal and full V use their stored correction coordinates. Fixed rank uses the two factors. With adaptive rank, momentum and adaptive optimizers store history in dense correction coordinates so it survives changes to the factor basis. Plain SGD without weight decay retains the compact projected update.

### Use a PyTorch optimizer for local learning

The Fashion-MNIST baseline trains weights and biases only. The V comparison adds a learned hidden correction and keeps transfer and consolidation off. The example below enables both mechanisms for block V. All conditions use five fixed relaxation steps and independent Adam instances with the same settings. The step size and momentum control hidden-state inference. Adam sets the parameter learning rate.

```python
import torch
from cadence import Cadence, ConsolidationConfig, Dense, InferenceConfig, TransferConfig

hidden_map = dict(structure="block", block_size=8)
pc = Cadence(
    784,
    [
        Dense(128, activation="relu", initializer="he_normal", **hidden_map),
        Dense(10, use_v=False),
    ],
    backend="torch",
    device="cuda" if torch.cuda.is_available() else "cpu",
    loss="cross_entropy",
    training=InferenceConfig(steps=5, init="forward", step_size=0.08, momentum=0.3),
    transfer=TransferConfig(enabled=True, rate=0.1, adaptive=False),
    consolidation=ConsolidationConfig(every=25, fraction=0.1),
)
optimizer = torch.optim.Adam(pc.parameters(), lr=0.001)
x = torch.rand(256, 784, device=pc.device)
y = torch.randint(10, (256,), device=pc.device)
optimizer.zero_grad(set_to_none=True)
trace = pc.local_backward(x, y)
optimizer.step()
pc.finish_optimizer_step(trace)
logits = pc.equilibrium(x)
```

`parameters()` includes each trainable latent correction once. Full, block and diagonal maps support external optimizers. Use the built-in `train_batch` for factorized maps.

With an external optimizer, call `finish_optimizer_step(trace)` once after each optimizer step. It projects V onto its radius constraint, uses the relaxed activities from the supplied batch for continuous transfer, applies any scheduled consolidation and advances the batch counter. Adam keeps its parameter references and moment estimates. The example enables both mechanisms. Omit either configuration to turn that mechanism off. Calling only `project_latents()` enforces the radius without running the mechanisms or advancing the counter.

Change `hidden_map` to `dict(use_v=False)`, `dict(structure="diagonal")` or `dict(structure="full")` to run the other configurations. For 128 hidden features, a block size of 8 permits 1,024 trainable correction entries. The PyTorch backend masks a dense matrix, so block and full maps allocate the same amount of storage for V.

`equilibrium(x)` solves $zV=h$ for the hidden state before applying the output layer. The notebook also evaluates `predict(x, mode="one_pass")` on each selected checkpoint to measure the effect of bypassing V at prediction time.

`local_backward` holds relaxed states fixed and accumulates gradients of the batch-mean energy in each parameter's `.grad`. Shared weights accumulate contributions from every use. The external optimizer controls the task learning rates. Cadence's built-in gradient clipping and adaptive task updates are bypassed. Use one training path per batch. Recreate the optimizer if you replace the model or grow a layer.

## Build a graph

Use `inputs` to name the fixed inputs and declare their shapes **without** the batch dimension. Define each prediction as `Node(operation, *parent_names)`. Cadence checks shapes and sorts the graph before training. Nodes with no outgoing edges are the outputs.

```python
import numpy as np
from cadence import Cadence, Conv2D, Flatten, Layer, LearningConfig, Node, TransferConfig

net = Cadence(
    inputs={"image": (6, 6, 1)},
    nodes={
        "features": Node(Conv2D(8, kernel_size=3, activation="relu", rank="auto"), "image"),
        "flat": Node(Flatten(), "features"),
        "orientation": Node(Layer(2), "flat"),
        "position": Node(Layer(1), "flat"),
    },
    learning=LearningConfig(adaptive_w_lr=True, adaptive_v_lr=True),
    transfer=TransferConfig(enabled=True, adaptive=True),
    seed=4,
)
images = np.zeros((4, 6, 6, 1))
images[:2, 2, :, 0] = 1
images[2:, :, 3, 0] = 1
orientation = np.eye(2)[[0, 0, 1, 1]]
position = np.array([[-1.], [-1.], [1.], [1.]])
net.train_batch(images, {"orientation": orientation, "position": position})
trace = net.infer(images, {"orientation": orientation})
print(trace.state("features").shape)  # (4, 4, 4, 8)
print(trace.error("orientation").shape)  # (4, 2)
print(net.predict(images)["position"].shape)  # (4, 1)
```

- Supply a dictionary for multiple inputs. All arrays start with the same nonempty batch dimension. An integer width is shorthand for a one-dimensional shape.
- A target dictionary clamps exactly the named prediction nodes, including intermediate states if desired. The remaining nodes stay free. A single target array clamps the sole output. All inputs are always fixed.
- `predict`, `equilibrium` and `trace.output` return an array for a single output and a dictionary for multiple outputs. `trace.outputs` always gives a dictionary.
- `net.shapes` includes the inputs. `net.nodes` maps prediction names to bound layers. The order of `net.layers`, `trace.errors` and `trace.deltas` matches `net.nodes`. The input tensors come first in `trace.states`.
- Shapes are static except for batch size. The graph must be acyclic. To give each timestep an independently relaxed state, unroll temporal dependencies explicitly and use `Share("original")` to reuse a node's parameters, activation, latent map and diagnostics. Each use has its own state. Parent shapes must match those of the original. The parameter update sums over uses and the parameter count includes the group once.

### Available operations

All spatial layers use channels last, with batch first. In the table, a `2D` suffix on standard convolutions, pooling or upsampling can also be `1D` or `3D`.

| Operation | Prediction |
|---|---|
| `Dense(16)` or `Layer(16)` | Transform the last axis using the same matrix at every position |
| `Conv2D(8, (3, 5), padding="same", stride=2)` | Convolve with configurable kernel, padding, stride, dilation and groups |
| `ConvTranspose2D(8, stride=2)` | Learn a transposed convolution with the same spatial options |
| `DepthwiseConv2D(depth_multiplier=2)`, `SeparableConv2D(8)` | Learn filters per channel, optionally followed by a learned channel projection. Both are 2D only |
| `MaxPool2D(2)`, `AvgPool2D(3, stride=1, padding="same")` | Pool over windows, excluding padding from averages. The first maximum receives feedback in a tie |
| `AdaptiveMaxPool2D((2, 3))`, `AdaptiveAvgPool2D(2)` | Pool to a specified output size |
| `GlobalMaxPool2D()`, `GlobalAvgPool2D()` | Reduce all spatial axes to one vector per example |
| `Upsample2D(scale=2)` | Repeat nearest neighbors along spatial axes |
| `Add()`, `Multiply()` | Sum equal-shaped parents or multiply two element by element |
| `Concat(axis=-1)`, `Stack(axis=0)` | Join along an existing axis or insert a new one |
| `Flatten()`, `Reshape((4, -1))`, `Unflatten((4, 4, 8))` | Rearrange each example. One dimension may be inferred |
| `Permute((1, 0))`, `Mean(axis=0)`, `Select(t)` | Reorder axes, average along an axis or select a position on the first axis |
| `LayerNorm()`, `RMSNorm()` | Normalize features at each position |
| `BatchNorm()`, `BatchNorm1D()`, `BatchNorm2D()`, `BatchNorm3D()` | Normalize each channel over the batch and its spatial or time positions |
| `GroupNorm(4)`, `InstanceNorm()` | Normalize channel groups or individual channels over spatial positions per example |
| `Dropout(0.2)`, `SpatialDropout(0.2)`, `DropPath(0.2)` | Mask elements, entire channels or whole residual branches during supervised solves |
| `WeightNorm(Dense(16))`, `SpectralNorm(Conv2D(8))` | Reparameterize the flattened weight matrix by column magnitude or largest singular value |
| `Embedding(vocab_size=64, dim=8)` | Learn a lookup table from integer token IDs supplied directly as graph inputs |
| `PositionalEncoding()` | Add sinusoidal position vectors to a sequence, or use `learned=True` to train one vector per position |
| `LIF(threshold=1.0, decay=0.9)` | Convert a sequence of currents into leaky integrate-and-fire spikes, starting each example at zero voltage |
| `RNN(16)` or `LSTM(16)` | Optional Torch operations. Return a hidden sequence, or the final hidden vector with `return_sequences=False` |
| `SelfAttention(heads=2)` | Optional Torch operation. Multi-head scaled dot-product attention with optional causal masking and attention dropout |
| `CrossAttention(heads=2)` | Optional Torch operation. Attend to a second sequence using the query's output length and width |
| `TransformerBlock(heads=2, ff_dim=32)` | Optional Torch operation. Pre-normalization, attention and a GELU feedforward network with residual connections |

Axes exclude the batch dimension. Kernel sizes, strides, dilation and upsampling scales accept a single integer or one per spatial axis. Padding defaults to `"valid"`. Choose `"same"` for output sizes rounded up after dividing by the stride, or pass nonnegative symmetric padding per axis. Transposed `"same"` multiplies sizes by the stride. Both input and output channels must be divisible by `groups`.

Every operation above gets its own predicted state, including reshapes and merges. Its output equals its prediction at zero error. During relaxation it can deviate from that prediction. Sequence positions and relaxation steps are independent. The unrolled solver uses feedback across the whole supplied sequence, so use only the available prefix for causal prediction.

### Activations and initialization

Set `activation=` on a dense or convolutional layer, or insert an independent state with `Activation("gelu")`. The explicit choices are `linear`, `tanh`, `sigmoid`, `relu`, `relu6`, `leaky_relu`, `elu`, `selu`, `gelu`, `silu` (also `swish`), `mish`, `softplus`, `softsign`, `hard_sigmoid`, `hard_swish`, `softmax` and `log_softmax`. Softmax operates along the feature axis. `PReLU()` learns a slope for each feature. `GLU()` and `SwiGLU()` split an even feature width in half for values and gates.

Dense and convolutional layers default to `initializer="xavier_uniform"` and `bias_initializer="zeros"`. Choose `xavier_uniform`, `xavier_normal`, `he_uniform`, `he_normal`, `lecun_uniform`, `lecun_normal`, `orthogonal`, `normal`, `uniform`, `ones` or `zeros`. Custom operations can use `initialize(rng, shape, method)`.

### Supervised losses and regularization

```python
import numpy as np
from cadence import (
    Activation, BatchNorm2D, Cadence, Conv2D, Dense, Flatten,
    InferenceConfig, LearningConfig, MaxPool2D, SpatialDropout,
)

classifier = Cadence(
    (6, 6, 1),
    [
        Conv2D(4, padding="same", activation="linear", initializer="he_normal",
               bias=False, use_v=False),
        BatchNorm2D(), Activation("relu"), MaxPool2D(2),
        SpatialDropout(0.15), Flatten(), Dense(2),
    ],
    loss="cross_entropy",
    training=InferenceConfig(init="forward", steps=20, step_size=0.04, momentum=0.6),
    learning=LearningConfig(clip_norm=1.0, weight_decay=0.0001),
    seed=12,
)
batch = np.random.default_rng(7).normal(size=(4, 6, 6, 1))
trace = classifier.train_batch(batch, np.array([0, 1, 1, 0]))
print(trace.example_energies.shape)  # (4,)
print(classifier.predict(batch).argmax(axis=-1))
```

Pass one `loss` for every output or a mapping such as `loss={"orientation": "cross_entropy", "position": Loss("huber", delta=0.5)}`. Unspecified outputs retain `"mse"`. Losses sum over positions and features and average over examples.

| Loss | Target |
|---|---|
| `"mse"` | Default half-squared prediction error |
| `"mae"`, `"huber"` | Continuous values. Huber uses a default transition of 1 |
| `"cross_entropy"` | Integer class IDs without a final feature axis, or probability vectors summing to one |
| `"binary_cross_entropy"` | One probability per binary label |
| `"kl_divergence"` | Target distributions compared with the predicted class distributions |

Use raw linear logits for the three classification losses. The loss applies the probability transformation internally. For a clamped output with a non-default loss, Cadence evaluates that loss at the local readout $h_i V_i^{-1}$ and uses its derivative for feedback and learning. The remaining predictions keep their quadratic energies. `trace.error(name)` still returns the raw residual. Use `trace.example_energies` for the final per-example objective.

- Supervised `infer(x, y)` and `train_batch(x, y)` keep each dropout mask fixed across relaxation and local learning trials. `SelfAttention`, `CrossAttention` and `TransformerBlock` accept `dropout=` on attention weights. Free prediction and unlabeled transfer disable masking.
- During supervised inference batch normalization uses current batch statistics. A successful training batch updates running means and variances once, using `momentum` as the fraction of new statistics. Free prediction reads these averages. Calling `infer` alone leaves them unchanged. Batch-dependent operations with live training state cannot be tied with `Share`.
- `LearningConfig(l1=..., l2=..., weight_decay=..., clip_norm=...)` enables L1 and L2 penalties, decoupled weight decay and gradient clipping. Penalties and decay apply to matrix and higher-dimensional task parameters. Clipping acts separately on each layer's task and latent gradients. Diagnostics report the norms before clipping and local trial energies include the penalties.

### Sequence layers

```python
import numpy as np
from cadence import (
    Cadence, Embedding, InferenceConfig, LSTM, Layer, PositionalEncoding, TransformerBlock,
)

net = Cadence(
    4,  # tokens per example
    [
        Embedding(32, 8), PositionalEncoding(), TransformerBlock(heads=2),
        LSTM(6, return_sequences=False), Layer(2),
    ],
    training=InferenceConfig(steps=5, step_size=0.03, momentum=0.2),
    seed=1,
)
tokens = np.array([[1, 2, 3, 4], [4, 3, 2, 1]])
net.train_batch(tokens, np.eye(2))
print(net.predict(tokens, mode="one_pass").shape)  # (2, 2)
```

- `RNN`, `LSTM`, `SelfAttention`, `CrossAttention` and `TransformerBlock` use the optional `TorchOperation` adapter. Each block is **one prediction node**. PyTorch differentiates inside that node, including through the recurrent timesteps. With the NumPy backend, a node's `device` applies only to that node. With the torch backend, the model device applies to all nodes and the solver.
- Sequence layers expect `(batch, time, features)`. For named graphs, an RNN accepts an optional initial hidden state as its second parent. An LSTM accepts optional initial hidden and memory states together. The default states are zeros. Attention requires a query feature width divisible by the head count. Add `PositionalEncoding()` after the embedding to represent order. The `causal=True` mask applies to the attention calculation only. Relaxation can carry feedback from later tokens.
- In a named graph, `Node(CrossAttention(heads=2), "query", "memory")` uses the same memory sequence for keys and values. You can also supply three separate parents in query, key, value order. Keys and values must have the same number of positions. They can have different feature widths. A causal mask keeps key indices up to and including the query index.
- `LIF` uses hard threshold crossings, subtractive resets and a sigmoid surrogate derivative for feedback. This derivative approximates spike feedback. A relaxed spike node can have continuous values. Use `one_pass` to observe the actual binary predictions of a terminal LIF operation.

### Define a custom operation

Subclass `cadence.Operation`. Operations normally act independently on batch rows. All methods must leave their arguments unchanged. Shapes exclude the batch dimension. `inputs` is a tuple of arrays in edge order. Cadence owns a dictionary of trainable arrays for each bound operation in `node.params`.

| Method | Contract |
|---|---|
| `output_shape(*shapes)` | Validate parent shapes and return the output shape |
| `forward(inputs, params)` | Return the raw prediction including the batch axis |
| `feedback(inputs, params, delta)` | Return one input Jacobian-transpose product per edge as a tuple, including repeated edges |
| `initialize(rng, *shapes)` | Return a dictionary of initial arrays for a trainable operation. Defaults to an empty dictionary |
| `parameter_gradients(inputs, params, delta)` | Return parameter Jacobian-transpose products with exactly the same names and shapes as `params`. Sum over batch and positions. Cadence divides by batch size and **adds** the resulting descent direction |
| `parameter_response(inputs, params, direction)` | For adaptive task rates, return the prediction's directional derivative in the proposed parameter direction |

For a shape-dependent operation, implement `bind(*shapes)` to return a specialized operation. `for_batch(shape, size, rng)` returns a temporary training operation. Keep any masks aligned with active rows using `subset(keep)` and return persistent evaluation state from `after_batch(inputs)`. Set `couples_examples` on the training operation if rows must remain together. See [dropout](cadence/layers/dropout.py) and [batch normalization](cadence/operations/normalization.py).

For a custom Torch operation, subclass `TorchOperation` and implement `output_shape`, `compute(inputs, params)` with PyTorch tensors, and optionally `initialize` with NumPy arrays. The adapter computes feedback, parameter gradients and directional derivatives on demand.

By default a custom operation has an identity latent map and no extra activation. To opt in, give it a `spec` attribute such as `Layer(8, bias=False, rank=2)` matching the last output dimension. Cadence applies the configured activation and its derivative outside the operation. The operation controls its own parameter initialization, including any bias. See the complete `Gain` example in [Graphs.ipynb](Graphs.ipynb) and the numerical derivative checks in [test_graph.py](tests/test_graph.py).

## Create a sequential network

```python
import numpy as np

from cadence import (
    Cadence, Layer, LearningConfig, InferenceConfig,
    TransferConfig, ConsolidationConfig,
)

net = Cadence(
    input_dim=3,
    layers=[
        Layer(16, rank="auto"),        # W and a variable-rank correction to I
        Layer(12, use_v=False),        # W only
        Layer(2),                      # W and a full V, linear output
    ],
    learning=LearningConfig(adaptive_w_lr=True, adaptive_v_lr=True),
    transfer=TransferConfig(enabled=True, adaptive=True),
    consolidation=ConsolidationConfig(every=None, fraction=0.1),
    training=InferenceConfig(steps=30, init="random"),
    post_training=InferenceConfig(steps=30, init="forward"),
    prediction=InferenceConfig(steps=120, adaptive_t=True, tolerance=0.01),
    prediction_mode="multi_pass",
    seed=1,
)

rng = np.random.default_rng(7)
x = rng.choice([-1.0, 1.0], size=(1024, 3))
y = np.eye(2)[(x > 0).sum(axis=1) % 2]
history = net.fit(x, y, epochs=10, batch_size=64)

one = net.predict(x[:8], mode="one_pass")
multi = net.predict(x[:8], mode="multi_pass")
result = net.infer(x[:8])
print(result.steps, result.energy)
print(multi.argmax(axis=1))
```

This example uses two-dimensional arrays with examples in rows. The output contains raw scores. `fit` returns the mean final clamped energy for each epoch. `train_batch(x, y)` performs one task update and returns the inference snapshot **before** that update. `infer(x, y)` runs the same clamped state solver without learning. A sequential model also accepts tensor shapes and operations, e.g. `Cadence((6, 6, 1), [Conv2D(4), Flatten(), Layer(2)])`. The generated state names are `input`, `layer_0`, `layer_1`, and so on.

## Build each layer independently

`Layer` is a reusable specification. The model determines input widths and owns the trained parameters in `net.layers`. A hidden layer defaults to tanh. The final layer defaults to linear so the output transformation can be absorbed exactly, including its bias. For an explicit nonlinear output, set `use_v=False`.

| Specification | Behavior |
|---|---|
| `Layer(32, use_v=False)` | No latent parameters. Its state still participates in relaxation with the identity map. |
| `Layer(32)` | Full latent matrix starting at identity. |
| `Layer(32, structure="diagonal")` | One correction per unit. |
| `Layer(32, structure="block", block_size=4)` | Independent blocks, with a smaller final block if needed. |
| `Layer(32, rank=3)` | Two trainable factors of width three. |
| `Layer(32, rank="auto", rank_energy=0.99, rank_budget=0.5)` | Select a compact correction rank from local data each task update. |
| `Layer(32, activation="relu", bias=False)` | Set the activation and disable the bias. |

For a W-only layer omit `rank` and `structure`. Each bound layer exposes `params`, `V`, `rank`, `parameter_count` and `stats`. Dense and convolutional layers also provide `W` and `b`. The bias is separate from `W`. An absent bias or latent map returns `None`. Reading `V` creates a read-only dense snapshot. The implementation uses the stored blocks or factors during learning and inference. `rank` reports stored columns only for factored layers.

A layer-specific config replaces the corresponding model default. For example, this layer freezes its own task update to $V$, enables adaptive $W$ learning, and disables outgoing transfer.

```python
layer = Layer(
    32,
    learning=LearningConfig(adaptive_w_lr=True, v_lr=0),
    transfer=TransferConfig(enabled=False),
)
```

An earlier layer can still transfer into this layer's incoming weights. Setting a task rate to zero only freezes that group during the task step. To make a read-only prediction, call `predict` or `infer`.

## Inference and adaptive T

With the default squared-error objective and a batch of $B$ examples, write $h_i=f_i(Z_{\mathrm{parents}(i)},\theta_i)$, $e_i=Z_iV_i-h_i$ and $\mathcal E=\sum_i\|e_i\|_F^2/(2B)$. A latent map acts independently on the last axis at each position. The default map is identity. The norm sums over every tensor element, with normalization by batch size only. For large spatial or temporal tensors, consider adaptive learning rates.

Each free state receives feedback from **all** its consumers. With $J_{j,i}^*$ denoting the adjoint of the local derivative of $h_j$ with respect to $Z_i$, the per-example gradient is

$$
G_i=e_iV_i^\top-\sum_{j\in\mathrm{children}(i)}J_{j,i}^*(e_j).
$$

All free states move simultaneously using these gradients and momentum. Parameter updates use the final inferred states directly. There is no differentiation through relaxation.

| Mode | Computation |
|---|---|
| `predict(x, mode="one_pass")` | Evaluate each node once in topological order. Skip all latent operators and state optimization. |
| `predict(x, mode="multi_pass")` | Clamp the input, update hidden states and output using $W$ and the enabled $V$ maps, and return the final output. |
| `infer(x)` | Return the same free relaxation with states, errors, local deltas, mean energy trace and per-example step counts. |
| `equilibrium(x)` | Diagnostic reference that solves $Z_iV_i=h_i$ sequentially. Finite relaxation can return different scores. |

### Separate initialization by phase

The dense notebook exposes `TRAIN_INIT`, `POST_TRAIN_INIT` and `PREDICTION_INIT` in Section 1. They control the initial free states at the start of each batch. Learned weights carry over between phases.

| Operation | Inference settings | Output |
|---|---|---|
| `net.fit(x, y)` or `net.train_batch(x, y)` | `net.training` | Clamped to the target |
| `net.fit(x, y, phase="post_training")` or `net.train_batch(x, y, phase="post_training")` | `net.post_training` | Clamped to the target |
| `net.transfer_batch(x)` | `net.post_training` | Free, unlabeled transfer only |
| `net.predict(x, mode="multi_pass")` | `net.prediction` | Free, weights frozen |

Change the starting states after training without rebuilding the network.

```python
from dataclasses import replace

net.post_training = replace(net.post_training, init="zeros")
preview = net.infer(x[:8], phase="post_training")  # No learning
net.fit(x, y, phase="post_training", epochs=1)     # Optional supervised updates
```

Every phase accepts `"forward"`, `"zeros"`, `"random"` (Gaussian with `noise_std=0.25` by default), and `"auto"`. Auto starts randomly with a target and from W with a free output. Each phase has a separate random stream. An explicit `seed=` repeats a batch start, and a per-call `config=` takes precedence. If omitted at construction, `post_training` starts with a copy of the prediction settings to preserve existing transfer behavior.

Supervised post-training continues the configured local updates and batch schedule. It runs only when explicitly requested. The notebook uses a copy of the model and defaults to zero extra epochs. One-pass prediction and consolidation have no state initialization.

With `adaptive_t=True` each independent row can stop after `min_steps`, checked every `check_every` steps. A free example stops when its energy reaches `tolerance` times its initial energy plus $10^{-12}$, or at the step cap. Free prediction restarts overshooting rows without momentum and then halves the step as needed. Clamped training also permits a plateau for `patience` consecutive checks because the target can prevent zero residual. Stopped rows leave subsequent matrix products. When batch normalization uses current statistics, all rows stop together to preserve the statistics and feedback. The returned arrays retain input order. Adaptive T is off by default.

## Learning, transfer and consolidation

One training batch proceeds in this order.

1. **Relax states.** Clamp the input and output to the supplied examples and targets. Freeze all parameters.
2. **Learn locally.** Use each layer's error and adjacent states. Fixed default rates are `w_lr=0.02` and `v_lr=0.1`. Enable `adaptive_w_lr` and `adaptive_v_lr` independently. The adaptive estimate for a unit error reduction $H$ is $q[\langle e,H\rangle]_+/(\|H\|_F^2+\epsilon)$. The defaults are `q_w=0.2`, `q_v=0.4`, `tau=0.02` and `epsilon=1e-12`. Movement limits constrain the adaptive groups. If either task group adapts, a joint fixed-state energy check can halve both proposed steps up to `max_halvings=8` times, then reject the layer update. `adaptive_controls=True` optionally scales both fractions and the movement budget using recent local improvement.
3. **Constrain V during each trial.** The correction $D=V-I$ is bounded by `radius=0.5` by default, with any radius below one allowed. Automatic rank uses the smallest number of singular directions that retains the requested squared singular-value energy, capped at $\max(1,\lfloor d\,\mathrm{rank\_budget}/2\rfloor)$. A zero correction stores zero columns. Projection can change predictions. Fixed rank uses gradients of the two factors.
4. **Continuously transfer when enabled.** `TransferConfig(enabled=True, rate=0.1)` couples a hidden $V_i$ to the following $W_{i+1}$ using the inferred activities. At the output it transforms the readout and bias in transposed coordinates. `adaptive=True` chooses $\lambda=\lambda_{\max}\tau/(\tau+r)$ from the relative size $r$ of the full receiving-weight proposal. A zero `rate` disables transfer. Both partners move together even if ordinary prediction error is zero. `net.transfer_batch(x)` performs a separate unlabeled transfer using enabled interfaces.
5. **Optionally consolidate.** Set `ConsolidationConfig(every=25, fraction=0.1)` for a partial fold every 25 training batches. The counter persists across `fit` calls. The default schedule is off. Call `net.consolidate(0.25, indices=[0])` to fold only the first layer or `net.consolidate()` for all layers. Indices are zero-based.

To enable both adaptive mechanisms, pass these settings to `Cadence`.

```python
transfer = TransferConfig(enabled=True, adaptive=True, lambda_max=0.1)
consolidation = ConsolidationConfig(every=25, fraction=0.1, adaptive=True)
```

Adaptive transfer uses `lambda_max` as its ceiling. Adaptive consolidation uses `fraction` as its ceiling and keeps the scheduled interval. For a hidden layer, let $A$ collect its receiving weights and $B=V^{-1}A$. The schedule computes $r=\|B-A\|_F/(\|A\|_F+\epsilon)$ and applies $f=\mathrm{fraction}\,\tau/(\tau+r)$ to this interface. Here $\tau$ includes the layer's control scale. The new weights are $(1-f)A+fB$, and the new correction is $(1-f)(V-I)$. Read the last applied fraction from `node.stats.last_consolidation_fraction`. Manual calls to `net.consolidate(fraction)` always use the requested value.

For a hidden pair, full consolidation replaces $W_{i+1}$ by $V_i^{-1}W_{i+1}$ and $V_i$ by identity. The paired transfer and consolidation operations preserve the direct equilibrium function up to rounding. Finite-step predictions, clamped energy and later learning can change. Full consolidation keeps the configured layers trainable. Use `one_pass` to skip their latent work at deployment.

On branches, Cadence applies **one joint update to all receiving weights**. Ordinary dense and ungrouped convolutional receivers support exact transfer, including a dense readout after a single flatten. A linear source of one of these types can alternatively absorb its own transformation into its weights and bias. Grouped, separable and weight-normalized kernels are ineligible for these direct weight transformations. Shared parameters and unsupported combinations such as a nonlinear source feeding an addition are excluded. Automatic transfer and scheduled consolidation use only eligible interfaces. Manual `consolidate()` raises without committing if any requested latent source is unsupported. Use `net.consolidate(indices=net.transferable_indices)` to fold eligible sources only. Any remaining nonidentity latent maps can still create a gap between one-pass and equilibrium predictions.

Inspect the last decision through `node.current_w_lr`, `node.current_v_lr` and `node.current_transfer_rate`. The two energies in `node.stats` bracket the local task update before transfer. The same object tracks gradient norms, trial halvings and cumulative rejected updates.

## Widening and tests

Widening is available on unshared dense chains of vectors. `net.grow(1, 32)` widens the first hidden width to 32. Index zero adds input features. Softmax and log-softmax widths are fixed because adding features would change the normalization of existing features. New outgoing weights are zero and new latent coordinates begin at identity. This preserves W-only and direct scores at the widening boundary. New random training trajectories can differ.

Run `python -m unittest discover -s tests -v` from the project root. The suite includes numerical checks of local derivatives, graph behavior, transfer, sharing, pooling, embeddings and spiking dynamics. [Fundamental component tests](tests/test_fundamentals.py) cover losses, gradients, dropout, normalization and convolution. The Torch-specific checks run when PyTorch is installed.

## Package layout

The public API remains available through `from cadence import ...`. The previous flat module imports resolve to the reorganized modules for compatibility.

| Package | Responsibility |
|---|---|
| [core](cadence/core/) | Model API, graph compilation, configuration, energy, losses, initialization, relaxation and learning. [numpy.py](cadence/core/numpy.py) defines the operation contract and array helpers. [torch.py](cadence/core/torch.py) adapts optional PyTorch nodes. [torch_backend](cadence/core/torch_backend/) runs a whole model on CUDA or CPU |
| [layers](cadence/layers/) | Bound parameters and diagnostics, dense projections, convolution, pooling, upsampling, regularization, recurrent, LSTM, attention, Transformer and spiking layers |
| [mechanisms](cadence/mechanisms/) | Latent maps, continuous transfer, consolidation and widening |
| [operations](cadence/operations/) | Activations, normalization, token embeddings and tensor manipulation |
| [optimizers](cadence/optimizers.py) | Native SGD, momentum, Nesterov, Adagrad, RMSprop, Adam and AdamW |

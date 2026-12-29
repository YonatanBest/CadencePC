# CadencePC variants and components

[CadencePC](README.md) separates **inference**, which adjusts states for the current input, from **learning**, which changes parameters that persist across inputs.

A variant describes a choice about part of that process. A model can be grouped, use diagonal transformations, and adapt how long it spends on inference. Each choice answers a different question.

| Design question | Component |
| --- | --- |
| Which predictions depend on each other? | [Graph structure](#graph-structure) |
| Where can states adjust independently? | [Grouped and stage-wise prediction](#grouped-and-stage-wise-prediction) |
| How far can a derivative reach? | [Local derivatives and feedback](#local-derivatives-and-feedback) |
| How does a state enter its local error? | [Latent transformations](#latent-transformations) |
| How do states and parameters change? | [Relaxation and local learning](#relaxation-and-local-learning) |
| Where does a learned correction reside? | [Transfer and consolidation](#transfer-and-consolidation) |
| How does the model produce an output? | [Prediction after training](#prediction-after-training) |

## Graph structure

A **predictor** uses its inputs to estimate a state. The difference between that estimate and the state being inferred gives the predictor a local error.

In a **chain**, each intermediate state helps predict the next one. In a **branching graph**, the same state can support several predictions. As that state adjusts, it must balance its own prediction error with feedback from every branch that depends on it.

Both chains and branching graphs can use grouped or stage-wise prediction. Graph structure determines which parts communicate. Grouping determines where they exchange feedback through adjustable states.

## Grouped and stage-wise prediction

**Grouped prediction** treats several operations as one predictor. The group has a local error at its output. Its internal values follow directly from the inputs and parameters. Grouping leaves the choice of activation function open.

**Stage-wise CadencePC** gives each stage its own predictive state and local error. An intermediate state can move away from the value predicted by the preceding stage in response to feedback from the next stage.

Consider two operations, $f$ followed by $g$, acting on an input $x$.

| Design | What happens between the operations? |
| --- | --- |
| Grouped | The group predicts $g(f(x))$. The intermediate value $f(x)$ follows directly from the input and the current parameters. |
| Stage-wise | The first stage predicts a state $h$ from $f(x)$. The second predicts $g(h)$. During inference, $h$ can adjust to help the second stage while staying close to the first stage’s prediction. |

The two designs can give the same initial prediction and still learn differently. If $h$ starts at $f(x)$, both predict $g(f(x))$. During relaxation, only the stage-wise design lets $h$ move independently.

## Local derivatives and feedback

Grouping determines where a model has adjustable states. A separate choice determines how it computes derivatives. Stage-wise learning keeps these derivatives local to individual operations.

For example, suppose a predictor computes $a = Wx$ and applies an activation $\phi(a)$. To find the slope $\phi'(a)$, the trainer takes a detached copy of $a$ and differentiates only $\phi$ at that value. The derivative calculation stops at $a$. The predictor then uses the slope, its own prediction error, and its input $x$ to form a local weight update.

When two stages need to exchange feedback during relaxation, the stage-wise trainer places a predictive state between them. Grouped residual branches keep their features fixed during relaxation and send feedback along the identity skip. After relaxation, a group can use Oja updates for internal projections or differentiate the combined predictor $g(f(x))$ with respect to its parameters using the group's own error. The latter uses analytical derivatives or an isolated PyTorch computation. Both stop at the group input. See [residual branches](#residual-branches) for the available learning rules.

## Latent transformations

Predictive weights $W$ determine what a predictor expects from its inputs. A latent transformation $V$ determines how the current state $z$ enters the comparison with that prediction $\hat z$.

$$
e = V(z) - \hat z, \qquad V(z) = z + D(z).
$$

Here $e$ is the local prediction error and $D$ is a learned correction to the identity. The structure of $D$ determines which features can influence one another in this comparison.

| Variant | What the correction can do |
| --- | --- |
| Weights only | The correction stays zero. States still relax, and predictive weights still learn. |
| Diagonal | Each feature has its own gain. A feature can be rescaled independently of the others. |
| Block diagonal | Features can mix freely within a block. The correction keeps different blocks separate. |
| Full | Every feature can contribute to the correction of every other feature. |
| Fixed rank | Features across the state can interact through a fixed number of shared directions. |
| Adaptive rank | The number of shared directions can grow or shrink as the learned correction changes. |

Block structure limits **which features interact**. Low rank limits **how many independent directions carry those interactions**. A low-rank correction can connect distant features, while a block correction can represent many independent relationships within each block.

Grouping operations and grouping features are separate choices. A grouped predictor can use any of these transformation structures in principle.

## Relaxation and local learning

**Relaxation** adjusts the free states while holding the parameters fixed. During supervised training, the input and supplied targets also stay fixed. Each hidden state balances the prediction it receives with the feedback it gets from predictions that depend on it.

In **synchronous relaxation**, every state computes its proposed change from the same snapshot. The trainer applies the changes together. If three states form a chain $a \to b \to c$, new feedback from $c$ can change $b$ in one round and reach $a$ in the next. This lets distant states influence each other without differentiating through earlier rounds.

- **Fixed-duration inference** gives each input a predetermined number of adjustment steps.
- **Adaptive inference** uses the progress of relaxation to decide when to stop. Inputs that settle quickly can finish earlier.

**Local learning** uses the inferred states and their errors to update the predictive weights and any learned transformations. When several predictors share a parameter, their contributions combine into one update.

A fixed learning rate sets a common scale for successive updates. An adaptive rate changes that scale in response to the local learning signal. Inference duration governs how much a state can settle for the current input. The learning rate governs how much of a change carries forward to future inputs.

## Transfer and consolidation

A learned correction can remain in the latent transformation or move into compatible predictive weights.

| Mechanism | What guides the change? | What changes? |
| --- | --- | --- |
| Transfer | Activity in the inferred states | The transformation and weights adjust together, moving corrections along directions represented in the current data. |
| Consolidation | The mathematical relationship between the transformation and the weights | Part or all of the correction is folded into the weights while preserving the equilibrium prediction. |

Transfer can use unlabeled inputs. Consolidation can proceed without data wherever the weights can absorb the transformation exactly. A full fold returns the corresponding transformation to identity.

The two mechanisms can work together. Transfer can gradually move corrections as the model encounters inputs, and consolidation can fold the remaining correction into compatible weights.

## Prediction after training

**One-pass prediction** applies the predictive operations once. Any correction already absorbed into the weights contributes to the prediction. Corrections that remain in the latent transformations are bypassed.

**Multi-pass prediction** keeps the input fixed and lets the output and hidden states adjust through relaxation. The remaining latent transformations participate in this process.

**Equilibrium** is the reference state at which the local forces balance. Where a direct solution is available, it helps distinguish two reasons predictions can differ. A gap between multi-pass prediction and equilibrium can indicate unfinished relaxation. A gap between one-pass prediction and equilibrium shows the effect of the remaining latent transformations.

## PyTorch local graph components

The following helpers belong to the optional `cadence.torch` API. A call to `LocalGraph.solve` consumes one batch. Use `state.initial` for a forward prediction before training. Call `model.eval()` to disable dropout when scoring.

### Residual branches

- `graph.residual_mlp(parent, up, down, activation="gelu", norm=None, dropout=None, hidden_gain=None, gain=None, grouped=False)` creates states for the hidden activation, the projected output and the residual sum. The optional normalization precedes the first projection. Dropout on the hidden and output projections uses a separate mask per projection, held fixed during relaxation.
- `graph.residual_attention(parent, qkv, out, heads, rotary=None, norm=None, dropout=None, context_gain=None, gain=None, grouped=False)` accepts a packed `nn.Linear` or a sequence of three linears. The projected features, causal attention probabilities, mixture of values, output projection and sum each get local errors. Probability feedback reaches queries and keys one round later than value feedback in the packed layout. Separate projections also introduce a concatenation state.
- Both helpers expect a parent state in the same graph. `gain` applies at the residual sum. A hidden or context gain requires a separate state at that location. With `grouped=True`, the branch uses one output state and an identity message along the skip. Choose `learning_rule="oja"` (default), `"frozen"` or `"prediction_error"` independently per branch. Prediction-error learning supports `derivative="analytical"` (default) or `"local_autograd"`.
- `graph.residual_branch(parent, module, gain=None, derivative="local_autograd")` adds a shape-preserving module to its input with one adjustable output state. The module supplies only the branch contribution. The graph supplies the skip and learns the branch parameters from its output error.

For causal attention with 128 features and eight heads, construct the modules once on the model and reuse them. A learned absolute position table is optional. RoPE rotates queries and keys and applies the inverse rotation to the corresponding feedback.

```python
from torch import nn
from cadence.torch import LocalGraph, LocalTransform, RMSNorm, RotaryEmbedding

token = nn.Embedding(65, 128)
qkv = nn.Linear(128, 384)
out = nn.Linear(128, 128)
rotary = RotaryEmbedding(head_dim=16, context=64)
norm = RMSNorm(128)
v = LocalTransform(128, structure="full")

def attention_features(ids):
    graph = LocalGraph()
    h = graph.embedding(ids, token)
    h = graph.residual_attention(h, qkv, out, 8, norm=norm, rotary=rotary, gain=v)
    return graph, h
```

### Transformer blocks

`TransformerBlock(width, heads)` combines `CausalSelfAttention` and `FeedForward`. Call `h = block.add_to(graph, h)` for each block during training and `x = block(x)` for a forward prediction. By default, each block has two adjustable states. The attention error trains the query, key, value and output projections. The MLP error trains both feedforward projections.

Set `attention_rule` and `mlp_rule` independently in `add_to` to `"prediction_error"`, `"oja"`, `"frozen"` or `"stagewise"`. Pass a `LocalTransform(width)` as `attention_gain` or `mlp_gain` when constructing the block to learn V at that residual sum.

### Convolutions

`graph.conv2d(parent, layer, activation="linear", gain=None, dropout=None)` accepts a clamped tensor or a predictive state in **batch, height, width, channels** order. Supply a standard `nn.Conv2d` with numeric padding and zero padding mode. Stride, dilation and grouped convolutions are supported. `graph.flatten(parent)` keeps the batch axis for an image classifier. Both the convolution and flattening return messages to their immediate parent. For channel dropout, use a mask appropriate to the channels-last layout. Standard `nn.Dropout` supplies elementwise masks.

### V and precision

`LocalTransform(width)` stores a diagonal correction by default. Choose `structure="full"`, `structure="block", block_size=4`, or `structure="full", rank=8` for a dense, block-diagonal or factorized correction. With `structure="full", rank="auto"`, the adaptive update retains a bounded number of singular directions. It uses a dense proposal and SVD and reserves the factor capacity in the checkpoint. All variants start at identity and use a default correction radius of 0.5. Attach the transform to the model before moving it to a device. Its learned values are registered buffers in the model state dictionary. Leave them out of the W optimizer groups. Shared occurrences contribute one summed V update per batch.

For row vectors, initialization and displacement use the inverse of V. The returning message uses its inverse transpose. Local V gradients use the settled state and prediction error. The trainer projects the updated correction back into its radius constraint. Plain tensor gains retain the original centered diagonal update and optional paired transfer. Use `transfer_pairs()` only for those tensor gains.

The automatic precision calculation accounts for outgoing weights in the appropriate V coordinates, activation slope bounds, dropout scaling, convolutional patch overlap, normalization and the current attention projections. A large causal softmax shift triggers direct masked probability evaluation on that row. Small displacements use the scaled difference formula. Monitor the returned residual when changing the model depth or fixing the number of rounds. A short fixed budget can stop before the label signal reaches the earliest states.

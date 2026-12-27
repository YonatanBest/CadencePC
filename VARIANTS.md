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

Grouping determines where a model has adjustable states. A separate choice determines how it computes derivatives. **CadencePC’s local trainer limits automatic differentiation to one operation at a time**, even within a group.

For example, suppose a predictor computes $a = Wx$ and applies an activation $\phi(a)$. To find the slope $\phi'(a)$, the trainer takes a detached copy of $a$ and differentiates only $\phi$ at that value. The derivative calculation stops at $a$. The predictor then uses the slope, its own prediction error, and its input $x$ to form a local weight update.

When two trainable stages need to exchange feedback, the local trainer places a predictive state between them. It never backpropagates the output error through the combined function $g(f(x))$.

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

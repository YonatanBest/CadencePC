# CadencePC

CadencePC is a Python library for training neural networks with **predictive coding**. Its central idea is to separate two kinds of change. **Inference** adjusts the network’s internal states for the current input. **Learning** updates the parameters that the network carries forward to future inputs.

## How predictive coding works

CadencePC represents a network as a graph. Each node holds a state and predicts what that state should be from the nodes feeding into it. The difference between the state and its prediction is the node’s **local prediction error**.

A hidden state plays two roles. It receives a prediction from earlier nodes and helps predict the states of later nodes. Changing it can reduce its own error while increasing errors elsewhere. During inference, each hidden state uses feedback from both directions to balance these competing demands. This iterative process is called **relaxation**.

## How the network learns

During supervised training, CadencePC holds the inputs and targets fixed while the hidden states adjust. Learning then uses the inferred states and local errors to update each node’s parameters. When several nodes share parameters, CadencePC combines their contributions before applying the update.

In CadencePC’s [local learning design](VARIANTS.md#local-derivatives-and-feedback), a predictor can use the derivative of a single operation, such as the slope of an activation. Feedback travels between neighboring states as they relax. The trainer never backpropagates a loss through a group of operations or through the history of relaxation.

## Latent transformations

CadencePC can also learn how a node’s state is compared with its prediction. An optional transformation $V$ maps the state $z$ into the space where the prediction $\hat{z}$ is made. The local error becomes

$$
e = V(z) - \hat{z}.
$$

When $V$ is the identity, the node compares its state directly with its prediction. Learning $V$ lets the node adjust that relationship alongside its predictive weights.

Two optional mechanisms move these adjustments into the network’s weights. **Transfer** uses the current activity to update the transformation and weights together. **Consolidation** folds some or all of the transformation into compatible weights while preserving the equilibrium prediction.

## Prediction

With the input fixed and the output free, CadencePC can produce a prediction in one forward pass or refine it through relaxation. Both modes leave the learned parameters unchanged.

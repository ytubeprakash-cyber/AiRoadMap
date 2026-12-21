# Modelcraft Lab

![How a model learns. For input 5 and target 10, backpropagation gives a gradient of −75. A learning rate of 0.01 moves the weight from 0.5 to 1.25, raising the prediction from 2.5 to 6.25 and reducing squared loss by 75%.](docs/images/how-a-model-learns.svg)

## How a model learns

The example above has one adjustable number. The **input** `x = 5` and the **target** `y = 10` stay fixed while the model learns what to multiply 5 by.

### 1. Make a prediction

A **model** is a function that turns inputs into predictions. Here the function is `ŷ = x × w`. The **weight** `w` is a **parameter**, a number that training can change. A **prediction** `ŷ` (read “y-hat”) is the model’s current answer.

The **forward pass** runs the calculation with the current weight. Starting at `w = 0.5`, the model predicts `5 × 0.5 = 2.5`.

### 2. Measure the loss

The **error** is the signed difference between prediction and target. Here it’s `2.5 − 10 = −7.5`. The minus sign tells us the prediction is too low.

A **loss function** assigns a cost to that error. **Squared loss** gives equal costs to equally large misses in either direction, and doubling the error makes the cost four times as large. Here `L = (ŷ − y)² = 56.25`.

### 3. Trace the error backward

A **derivative** measures how quickly one quantity changes as another changes. It’s the slope at a particular point on a curve. **Backpropagation** works backward through the forward pass, using the **chain rule** to multiply the slopes along each path.

| Question | Local slope |
| --- | --- |
| How does the loss change as the prediction changes? | `dL/dŷ = 2 × (2.5 − 10) = −15` |
| How does the prediction change as the weight changes? | `dŷ/dw = 5` |
| How does the loss change as the weight changes? | `dL/dw = −15 × 5 = −75` |

The **gradient** collects the loss derivatives for all trainable parameters. With one weight, it’s just `−75`. The negative sign tells us that increasing the weight a little will lower the loss. In PyTorch, `loss.backward()` computes this gradient and stores it in `w.grad`.

### 4. Update the weight

An **optimizer** uses gradients to update parameters. **Gradient descent** takes a step opposite the gradient. The **learning rate** scales that step. Too small a rate can slow learning, and too large a rate can overshoot the minimum.

```text
new weight     = weight − learning rate × gradient
               = 0.5 − 0.01 × (−75) = 1.25
new prediction = 5 × 1.25 = 6.25
new loss       = (6.25 − 10)² = 14.0625
```

**Why did the loss drop by 75%?** The prediction is now 3.75 away from the target, half the original gap of 7.5. Squaring half the gap gives one quarter of the loss. Each new step recomputes the gradient as the weight approaches `2`, where `5 × 2 = 10`.

---

![Why activation functions matter. Without ReLU the two layers form a straight line. ReLU introduces a bend at x = −1.5. Two ReLU neurons can then detect the two ways that binary inputs differ.](docs/images/why-activations-matter.svg)

## Why activation functions matter

The first model learned to multiply by a single weight. What if the answer needs to rise, reach a peak, then fall? Think of a phone’s battery level while it charges and then runs on battery power. One straight line can’t describe both parts of that day.

### 1. From a neuron to a network

A **neuron** multiplies each input by its own weight, adds the results, then adds a **bias**. The bias shifts the result even when all inputs are zero. For two inputs, the calculation is `z = w₁ × A + w₂ × B + b`. An **activation function** transforms that value before the neuron passes it on.

A **layer** is a group of neurons working on the same inputs. In a **multilayer perceptron (MLP)**, each neuron in a fully connected layer receives every output from the previous layer.

| Layer | Job | Example in an app |
| --- | --- | --- |
| Input | Supplies the measurements | Minutes in the app, crashes, days since the last visit |
| Hidden | Combines measurements into intermediate features | A neuron might respond strongly to frequent crashes during short sessions |
| Output | Turns those features into a prediction | Estimated probability of uninstalling the app |

### 2. Why 100 layers can still draw one straight line

Follow the left graph. The first layer computes `2x + 3`. The second multiplies that result by 4 and adds 5.

```text
y = 4 × (2x + 3) + 5
  = 8x + 12 + 5
  = 8x + 17
```

A weighted sum plus a bias is an **affine transformation**. Combining any number of affine layers still gives one affine transformation. In this example, every extra unit of input adds exactly 8 to the output, wherever you start.

**Computational cost** describes how much work the model does. **Expressiveness** describes which patterns it can represent. Evaluating 100 affine layers can take more work while still giving a single straight line for one input and one output.

### 3. What ReLU changes

**ReLU** stands for **Rectified Linear Unit**. It applies the same rule to each value it receives.

```python
def relu(z):
    return max(0, z)
```

On the right graph, ReLU sits between the two layers. Try following one row at a time.

| Input `x` | First layer `2x + 3` | After ReLU | Final output `4 × ReLU(2x + 3) + 5` |
| ---: | ---: | ---: | ---: |
| −3 | −3 | 0 | 5 |
| −2 | −1 | 0 | 5 |
| −1.5 | 0 | 0 | 5 |
| −1 | 1 | 1 | 9 |
| 0 | 3 | 3 | 17 |

**Why does the line bend at −1.5?** That’s where `2x + 3` crosses zero. Below that point, ReLU returns zero and the second layer adds 5. Above it, the output rises by 8 for each extra unit of input. That change in slope is **nonlinearity**.

ReLU acts like an `if` statement inside a neuron. Both layers still run. During training, backpropagation computes gradients and the optimizer adjusts the weights and biases. Those adjustments can move the bend.

### 4. How two neurons solve XOR

**XOR** means “exactly one input is 1.” A single straight line can’t separate the two matching pairs from the two differing pairs because the pairs in each group sit at opposite corners of a square.

Give each hidden neuron one pattern to detect. The first responds when `A > B`. The second responds when `B > A`. The output adds their responses.

```python
def xor_mlp(a, b):
    h1 = relu(a - b)
    h2 = relu(b - a)
    return h1 + h2
```

| A | B | `ReLU(A − B)` | `ReLU(B − A)` | Output |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 0 | 1 | 1 |
| 1 | 0 | 1 | 0 | 1 |
| 1 | 1 | 0 | 0 | 0 |

**Try removing ReLU.** The output becomes `(A − B) + (B − A)`, which always equals zero. With ReLU, the negative term becomes zero before it can cancel the positive one.

We chose these weights by hand. The next exercise is to start with random weights and train an MLP to discover a solution from the four examples.

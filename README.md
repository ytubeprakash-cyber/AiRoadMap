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

---

![A 2–2–1 network. Each hidden neuron receives A and B. Two weights connect the hidden neurons to the output. Six weights and three biases make nine trainable parameters.](docs/images/xor-network.png)

## Train your first neural network from scratch

Last time we picked weights that solved XOR. This time we give the network just four examples, start with nine random numbers, and let backpropagation do the work. Can it discover that the answer is 1 exactly when the bits differ?

### 1. Count the parameters

The **architecture** is `2 → 2 → 1`. Two input values feed two hidden neurons, which feed one output neuron. Each **weight** scales one incoming signal. Each **bias** shifts the sum, even if all incoming signals are zero.

| Neuron | Incoming weights | Bias | Calculation |
| --- | --- | --- | --- |
| H1 | `w1`, `w2` | `b1` | `ReLU(w1 × A + w2 × B + b1)` |
| H2 | `w3`, `w4` | `b2` | `ReLU(w3 × A + w4 × B + b2)` |
| Output | `v1`, `v2` | `b3` | `v1 × H1 + v2 × H2 + b3` |

That gives **6 weights + 3 biases = 9 trainable parameters**. The two input values are data. Training leaves them alone.

### 2. Follow the first update

Start with `A = 0`, `B = 1`. The target is 1. Here’s the first forward pass with values rounded for readability.

```text
H1     = ReLU( 0.405 + 0.304) = 0.709
H2     = ReLU(−0.458 − 0.488) = 0
Score  = 0.468 × 0.709 + 0.317 × 0 − 0.394 ≈ −0.062
```

The output is a raw **score**, so it can be negative. We use 0.5 as the cutoff for predicting class 1. This first guess gets the label wrong.

The network processes all four examples as one **batch**. We square each prediction error and average the four results to get the **mean squared error (MSE)**. One complete pass through the dataset is an **epoch**. Here each epoch produces one update.

Backpropagation gives the output bias a gradient of about `−1.489`. With a learning rate of `0.1`, its new value is `−0.394 − 0.1 × (−1.489) ≈ −0.245`. All nine parameters follow the same rule, each with its own gradient. After the update, the score for `01` rises to `0.145`.

### Watch the machine learn

[![Animated preview of four XOR predictions moving toward target rings while loss falls over 200 updates. Open the full 75-second video.](docs/images/xor-preview.gif)](https://raw.githubusercontent.com/ytubeprakash-cyber/AiRoadMap/branchx/docs/videos/watch-xor-learn.mp4)

**[Watch the full video · 1 min 15 sec · MP4](https://raw.githubusercontent.com/ytubeprakash-cyber/AiRoadMap/branchx/docs/videos/watch-xor-learn.mp4)** · [Video file on GitHub](docs/videos/watch-xor-learn.mp4)

Watch the third row, `10`, at **0:38**. Its score crosses 0.5 at step 11. For the first time all four labels are correct, yet that score is barely halfway to its target of 1. The loss keeps rewarding smaller errors.

| Updates | 00 → 0 | 01 → 1 | 10 → 1 | 11 → 0 | MSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | −0.252 | −0.062 | −0.270 | −0.394 | 0.73966057 |
| 1 | −0.075 | 0.145 | −0.097 | −0.245 | 0.50036035 |
| 10 | 0.380 | 0.712 | 0.489 | 0.271 | 0.14051782 |
| **11** | **0.382** | **0.717** | **0.512** | **0.271** | **0.13433229** |
| 50 | 0.209 | 0.856 | 0.847 | 0.125 | 0.02592504 |
| 100 | 0.044 | 0.966 | 0.981 | 0.022 | 0.00098996 |
| 200 | 0.001 | 0.999 | 0.999 | 0.001 | 0.00000084 |

### 3. Look inside the trained network

At **0:53**, follow the two hidden neurons. The values below are rounded to three decimals.

| Input | H1 | H2 | Final score | Score after training without ReLU |
| --- | ---: | ---: | ---: | ---: |
| 00 | 0.000 | 0.000 | 0.001 | 0.497 |
| 01 | **0.943** | 0.000 | 0.999 | 0.501 |
| 10 | 0.000 | **0.938** | 0.999 | 0.499 |
| 11 | 0.000 | 0.000 | 0.001 | 0.503 |

H1 responds to `01`. H2 responds to `10`. The network discovered these two useful patterns from the examples. That’s **representation learning**. It even assigned the neurons the opposite roles from our hand-written solution.

At **1:05**, compare a second run with the same initial numbers, data and learning rate. Removing ReLU leaves a single affine function. Its scores settle near 0.5 and its MSE approaches 0.25. This is a useful example of **convergence**. Training can settle down even when the model cannot express the rule.

### 4. Reproduce the experiment

Run the `class Value` cell in the [backpropagation notebook](notebooks/week03_backprop.ipynb), then paste the code below into a new cell. **Initialization** sets the starting weights and biases. Seed 14 reproduces this run. Try a different seed to see how sensitive two hidden neurons can be to their starting values.

<details>
<summary><strong>Python · Train both networks and inspect the hidden values</strong></summary>

```python
import random

data = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]

def train(use_relu=True, seed=14):
    rng = random.Random(seed)
    params = [Value(rng.uniform(-1, 1)) for _ in range(9)]
    w1, w2, b1, w3, w4, b2, v1, v2, b3 = params

    def activate(z):
        return z if not use_relu or z.data > 0 else Value(0)

    for step in range(201):
        loss = Value(0)
        rows = []
        for a, b, target in data:
            h1 = activate(w1*a + w2*b + b1)
            h2 = activate(w3*a + w4*b + b2)
            prediction = v1*h1 + v2*h2 + b3
            error = prediction + (-target)
            loss = loss + error*error
            rows.append((h1.data, h2.data, prediction.data))
        loss = loss * 0.25

        # Record the scores before the next update.
        yield step, loss.data, rows, [p.data for p in params]
        if step == 200:
            break

        # Clear old gradients, backpropagate, then update all nine parameters.
        for p in params:
            p.grad = 0
        loss.backward()
        for p in params:
            p.data -= 0.1 * p.grad

for step, mse, rows, weights in train():
    if step in (0, 1, 10, 11, 50, 100, 200):
        print(step, f"{mse:.8f}", [round(r[2], 3) for r in rows])

for active in (True, False):
    _, mse, rows, _ = list(train(use_relu=active))[-1]
    print("ReLU", active, "MSE", f"{mse:.8f}")
    for (a, b, target), (h1, h2, score) in zip(data, rows):
        print(a, b, "hidden", round(h1, 3), round(h2, 3),
              "score", round(score, 3), "label", int(score >= 0.5))
```

</details>

**Try it yourself.** For a fully connected `3 → 4 → 2 → 1` network, count the weights and biases separately. Each neuron after the input layer adds one bias.

<details>
<summary>Check your count</summary>

There are `3 × 4 + 4 × 2 + 2 × 1 = 22` weights and `4 + 2 + 1 = 7` biases, giving **29 trainable parameters**.

</details>

---

## Why gradients add up

In the XOR training loop above, `error * error` uses the same value twice. How does `backward()` account for both uses? Let's follow one number through a square and an addition.

```mermaid
flowchart TD
    Z["loss = z = 20 · gradient 1"] -->|"through y + x"| Y["y = x × x = 16 · gradient 1"]
    Z -->|"directly to x"| D["Addition contributes 1"]
    Y --> A["Left input contributes 1 × 4"]
    Y --> B["Right input contributes 1 × 4"]
    A --> X["One shared x · gradient 4 + 4 + 1 = 9"]
    B --> X
    D --> X
```

### 1. Where does the loss come from?

```python
x = 4
y = x * x    # 16
z = y + x    # 20
loss = z
```

For this exercise, we choose `z` as the quantity to differentiate. Writing `loss = z` gives the same number a second name. If `z` increases by 1, the loss increases by 1. That's why the backward pass starts with `dLoss/dz = 1`.

### 2. Follow all three contributions

**Addition** passes the incoming gradient to both inputs. In `z = y + x`, that gives `y` a gradient of 1 and sends 1 directly to `x`.

**Multiplication** sends each input the incoming gradient times the other input. In `y = x * x`, both inputs are the same `x`. Each contributes `1 × 4 = 4`.

| Variable | Forward value | Gradient of the loss |
| --- | ---: | ---: |
| `z` | 20 | 1 |
| `y` | 16 | 1 |
| `x` | 4 | **4 + 4 + 1 = 9** |

This is **gradient accumulation**. The `Value` class uses `+=` so each contribution adds to the ones already there. Using `=` would overwrite earlier contributions.

**Check with calculus.** Since `loss = x² + x`, its derivative is `2x + 1`. At `x = 4`, that's `2 × 4 + 1 = 9`. So a small increase of 0.001 in `x` should increase the loss by about 0.009.

### 3. Check it in the notebook

Run the `class Value` cell in the [backpropagation notebook](notebooks/week03_backprop.ipynb), then try this in a fresh cell.

```python
x = Value(4)
y = x * x
z = y + x
loss = z
loss.backward()

print(x.grad, y.grad, z.grad)  # 9.0 1.0 1.0
assert (x.grad, y.grad, z.grad) == (9, 1, 1)
```

**Try it yourself.** What would `x.grad` be if you changed the last addition to `z = y + x + x`? Predict it first, then rerun the cell with a fresh `x` and update the assertion.

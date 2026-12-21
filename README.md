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

## Hands-on notebooks

Hands-on notebooks for the [AI Roadmap](https://airoadmap-taupe.vercel.app/#roadmap). Start with a dot product in NumPy, then use the same idea in PyTorch to turn an app session into four scores.

| Lab | What you’ll do |
| --- | --- |
| [Week 1 · NumPy and training math](notebooks/week01_numpy.ipynb) | Compare Python and NumPy matrix multiplication, summarize app launch times, and see how the learning rate changes a gradient descent step. |
| [Week 2 · Your first forward pass](notebooks/week02_tensors.ipynb) | Pass two sessions through the same weights and biases. Predict the second row of output, then run the cell to check it. |
| [Week 2 · Train a classifier](notebooks/week02_classifier.ipynb) | Train a model on simulated app sessions, compare it with a baseline, and plot loss curves for three learning rates. |

## Run the notebooks

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run the following commands. The lab uses Python 3.12.

```bash
git clone --branch branchx https://github.com/ytubeprakash-cyber/AiRoadMap.git
cd AiRoadMap
uv sync --locked
uv run --locked pytest
uv run --locked --with torch --with matplotlib jupyter lab
```

The last command includes PyTorch and Matplotlib for Week 2. In JupyterLab, open a notebook from the table above, select the project’s Python kernel, and choose **Kernel → Restart Kernel and Run All Cells**.

## Week 2 · From session data to four scores

Each row of `X` holds three measurements in order: minutes in the app, screens visited, and clicks. Each column of `W` supplies the weights for one score. With two sessions and four scores, `X @ W` has shape `(2, 4)`. Adding `bias` adds the same four values to each row.

| Session input | Weighted sums (`X @ W`) | After adding `[10, 20, 30, 40]` |
| --- | --- | --- |
| `[1, 2, 3]` | `[1, 2, 3, 6]` | `[11, 22, 33, 46]` |
| `[4, 5, 6]` | `[4, 5, 6, 15]` | `[14, 25, 36, 55]` |

Follow the fourth column in the infographic. All three weights are 1, so the second session’s fourth score is `4 + 5 + 6 + 40 = 55`.

![Forward pass walkthrough showing the weight matrix, the bias added to each score, and where the calculation fits in a training loop.](docs/images/first-forward-pass.png)

## Week 2 Task 2 — Let PyTorch compute the gradient

Think of `w` as a slider starting at 1. To estimate the slope of `loss = (w - 3) ** 2`, try two nearby settings while keeping the original weight at 1. With `epsilon = 0.001`, those settings are 0.999 and 1.001. They are **two tiny steps apart**, so the denominator is `2 * epsilon`.

Going from left to right, the loss falls by 0.008 while the weight increases by 0.002. Their ratio is −4, the same gradient PyTorch puts in `w.grad` after `loss.backward()`. With a learning rate of 0.1, the next weight is 1.4 and the loss falls from 4.00 to 2.56.

![Number line showing the two epsilon steps around 1, the slope calculation, and the weight update using PyTorch’s gradient.](docs/images/week02-task02-gradient.png)

## Week 2 Task 3 — Train your first classifier

Will a user return tomorrow? Follow one session through the infographic. The green card shows how the synthetic dataset gets its answer. The orange card shows the model’s guess using example starting weights. The model sees the session and its label during training. It has to learn its own weights.

![Worked classifier example. For the session [1, 0, −1], the hidden rule gives label 1, while the model scores it −0.2 and predicts 0. The training loop uses the average loss across 210 sessions to update three weights and a bias.](docs/images/week02-task03-classifier.png)

**What changes on the next pass?** The session and its correct label stay the same. Task 1’s forward pass gives a score. Task 2’s gradients tell the optimizer how to adjust each weight and the bias. Next time the model sees that session, the updated weights can give it a different score.

**How do you check progress?** Compare training loss at epochs 1 and 100. Then check whether the model predicts the 45 validation labels more accurately than always guessing the most common training label. Save the 45 test sessions for the final evaluation.

### Did my classifier learn?

Validation loss fell from 0.543 to 0.306. On the same 45 validation sessions, the classifier made 41 correct predictions and the majority-label baseline made 20.

![Training and validation loss across four epochs, followed by validation accuracy of 91.1% versus 44.4% for the baseline.](docs/images/week02-task03-results.png)

## Week 2 Task 4 — Compare learning rates

Train fresh models with learning rates of 0.01, 0.1, and 1.0. Give every run the same data split, starting weights, and 100 epochs. Record training and validation losses after each update, then select the rate with the lowest validation loss at epoch 100.

**Training loss** is the average prediction error on the 210 sessions the model learns from. The optimizer updates its weights using gradients computed from these sessions. A falling training loss shows that the model is fitting its practice examples better.

**Validation loss** is the average prediction error on 45 separate sessions that the optimizer does not use for weight updates. Check it after each epoch to see how the model handles unseen examples. Compare the final validation losses to select a learning rate. If training loss falls while validation loss rises, the model may be overfitting.

The infographic uses illustrative curves to explain the axes, colors, and endpoint comparison. Use the notebook’s measured curves to choose your rate.

![Learning rate comparison with illustrated training and validation loss curves, a guide to the graph axes, and the final validation loss selection rule.](docs/images/week02-task04-learning-rates.png)

[Open the learning rate curve reference]<img width="640" height="360" alt="How learning rate shapes the loss curves" src="https://github.com/user-attachments/assets/327d743a-ec08-44f5-ada4-1a63dec37e79" />


## Week 2 Task 5 — Save and reload a checkpoint

Task 4 selected a learning rate from validation loss. Train again with the chosen rate, then save the learned weights and bias alongside the optimizer settings and completed epoch. Load those saved values into fresh model and optimizer objects. Score the same validation sessions with both models to check that the predictions match.

![Four steps in saving and restoring a trained classifier, from retraining with the chosen learning rate through checking that original and reloaded scores match.](docs/images/week02-task05-checkpoint.png)

## Week 3 · Backpropagation by hand

The [Week 3 notebook](notebooks/week03_backprop.ipynb) starts with `a = 2`, `b = 3`, `c = a × b = 6`, and `loss = c² = 36`. In the backward pass, the local slopes are `2c = 12`, `dc/da = b = 3`, and `dc/db = a = 2`. The chain rule gives gradients `36` for `a` and `24` for `b`. The next exercise builds a small `Value` class to produce those gradients automatically.

![Forward calculation and backward chain rule for two inputs.](docs/images/week03-backprop-by-hand.png)

## Week 1 · Check your results

- **Matrix multiplication.** Compare the Python loop and NumPy outputs before comparing their timings. Benchmark times vary by machine.
- **Launch times.** The sample has a mean of 200 ms and a population variance of 5,000 ms². Of the observed launches, 40% took longer than 200 ms.
- **Gradient descent.** Starting from a loss of 4.00, one update at a learning rate of 0.1 brings it down to 2.56. Try 1.1 and watch the step overshoot, raising the loss to 5.76.

The [linear algebra helpers](src/modelcraft_lab/linalg.py) and [JSONL utilities](src/modelcraft_lab/jsonl.py) have [tests](tests/). Use the [sample JSONL file](data/sample.jsonl) to practice reading one record at a time.

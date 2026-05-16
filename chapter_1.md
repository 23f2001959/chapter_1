## What is PyTorch?

[PyTorch Official Website](https://pytorch.org?utm_source=chatgpt.com)

PyTorch is a deep learning framework used for:

* neural networks
* computer vision
* NLP
* transformers
* LLMs

Core concepts:

1. Tensors
2. Autograd
3. Neural Networks
4. Optimizers

PyTorch’s autograd system automatically computes gradients for backpropagation. ([PyTorch Docs][1])

---

# 1. Tensor Basics

A tensor is just a multidimensional array.

| Type   | Example         | Dimension |
| ------ | --------------- | --------- |
| Scalar | `5`             | 0D        |
| Vector | `[1,2,3]`       | 1D        |
| Matrix | `[[1,2],[3,4]]` | 2D        |

---

# 2. Creating Tensors

```python
import torch
```

## Scalar

```python
x = torch.tensor(5)
```

---

## Vector

```python
x = torch.tensor([1,2,3])
```

---

## Matrix

```python
x = torch.tensor([
    [1,2],
    [3,4]
])
```

---

# 3. Important Tensor Properties

```python
x.shape
x.ndim
x.dtype
x.device
x.numel()
```

Example:

```python
x = torch.tensor([[1,2],[3,4]])

print(x.shape)   # (2,2)
print(x.ndim)    # 2
print(x.numel()) # 4
```

---

# 4. Tensor Creation Utilities

## Zeros

```python
torch.zeros((2,3))
```

---

## Ones

```python
torch.ones((2,2))
```

---

## Random Tensor

```python
torch.rand((2,2))
```

---

## Range Tensor

```python
torch.arange(10)
```

---

# 5. Indexing and Slicing

```python
x = torch.tensor([
    [1,2,3],
    [4,5,6]
])
```

## Single element

```python
x[0][1]
```

Output:

```python
2
```

---

## Entire row

```python
x[0]
```

---

## Entire column

```python
x[:,1]
```

Output:

```python
tensor([2,5])
```

---

# 6. Tensor Operations

## Addition

```python
a + b
```

---

## Element-wise multiplication

```python
a * b
```

---

# 7. Matrix Multiplication

Very important in deep learning.

```python
torch.matmul(a,b)
```

Mathematically:

\begin{bmatrix}1&2\3&4\end{bmatrix}\begin{bmatrix}5&6\7&8\end{bmatrix}

---

# 8. Reshape

```python
x = torch.arange(12)

x = x.reshape(3,4)
```

---

# 9. Flatten

Converts multidimensional tensor into 1D.

```python
torch.flatten(x)
```

---

# 10. Broadcasting 🔥

Allows tensors of different shapes to work together.

Example:

```python
a = torch.tensor([
    [1,2,3],
    [4,5,6]
])

b = torch.tensor([10,20,30])

print(a + b)
```

PyTorch internally expands:

```python
[10,20,30]
```

to:

```python
[[10,20,30],
 [10,20,30]]
```

---

# Broadcasting Rule

Compare dimensions from RIGHT → LEFT.

Compatible if:

1. equal
   OR
2. one dimension is 1

Example:

```python
(2,3)
(1,3)
```

Valid ✅

---

# Invalid Broadcasting

```python
(2,3)
(2,2)
```

Invalid ❌

---

# 11. Unsqueeze and Squeeze

## Unsqueeze

Adds dimension of size 1.

```python
x = torch.tensor([1,2,3])

x = x.unsqueeze(0)
```

Shape:

```python
(1,3)
```

---

## Squeeze

Removes dimension of size 1.

```python
x.squeeze()
```

---

# 12. GPU Tensors

Check GPU:

```python
torch.cuda.is_available()
```

Move tensor to GPU:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"

x = x.to(device)
```

Important:

* all tensors must be on same device

---

# AUTOGRAD 🔥

Autograd = automatic differentiation.

PyTorch automatically computes gradients using the chain rule. ([PyTorch Docs][1])

---

# 13. requires_grad=True

This tells PyTorch:

> Track operations for gradient computation.

Example:

```python
x = torch.tensor(3.0, requires_grad=True)
```

---

# 14. Simple Gradient Example

Suppose:

genui{"math_block_widget_always_prefetch_v2":{"content":"y=x^2"}}

Derivative:

\frac{dy}{dx}=2x

Code:

```python
x = torch.tensor(3.0, requires_grad=True)

y = x**2

y.backward()

print(x.grad)
```

Output:

```python
tensor(6.)
```

---

# 15. Computation Graph

PyTorch stores operation history automatically.

```python
print(y.grad_fn)
```

Example output:

```python
<PowBackward0>
```

This is the computation graph.

---

# 16. More Complex Example

Function:

genui{"math_block_widget_always_prefetch_v2":{"content":"y=3x^2+2x+1"}}

Derivative:

\frac{dy}{dx}=6x+2

Code:

```python
x = torch.tensor(2.0, requires_grad=True)

y = 3*x**2 + 2*x + 1

y.backward()

print(x.grad)
```

Output:

```python
tensor(14.)
```

---

# 17. Chain Rule

Deep learning is mostly huge chain-rule computation.

PyTorch handles this automatically. ([PyTorch Docs][1])

---

# 18. Gradient Accumulation ⚠️

Gradients accumulate by default.

```python
y.backward()
y.backward()
```

Gradients add together.

Reset gradients:

```python
x.grad.zero_()
```

Neural networks use:

```python
optimizer.zero_grad()
```

---

# 19. Vector Backward Problem

This fails:

```python
x = torch.tensor([1.,2.,3.], requires_grad=True)

y = x**2

y.backward()
```

Because:

* output is vector
* backward expects scalar

---

# Solution

```python
y = (x**2).sum()

y.backward()
```

---

# 20. torch.no_grad()

Disables gradient tracking.

```python
with torch.no_grad():
    y = x * 2
```

Used during:

* inference
* testing
* evaluation

Saves memory and computation. ([PyTorch Docs][2])

---

# 21. Detach Tensor

```python
y = x.detach()
```

Removes tensor from computation graph.

---

# 22. Training Loop Concept

Neural network training:

1. forward pass
2. compute loss
3. backward pass
4. update weights

Example model:

genui{"math_block_widget_always_prefetch_v2":{"content":"y=wx+b"}}

Loss example:

\text{MSE}=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2

---

# 23. Mini Training Loop

```python
import torch
import torch.nn as nn

model = nn.Linear(1,1)

loss_fn = nn.MSELoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)

x = torch.tensor([[1.0]])
y = torch.tensor([[2.0]])

for epoch in range(100):

    pred = model(x)

    loss = loss_fn(pred, y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

print(model.weight)
```

---

# Most Important Beginner Concepts

Focus heavily on:

* tensor shapes
* broadcasting
* reshape
* matrix multiplication
* gradients
* backward pass

Most PyTorch bugs are:

* dimension mismatch
* wrong reshape
* device mismatch

---

# Recommended Official Resources

* [PyTorch Tutorials](https://docs.pytorch.org/tutorials/?utm_source=chatgpt.com)
* [Autograd Mechanics Docs](https://docs.pytorch.org/docs/stable/notes/autograd.html?utm_source=chatgpt.com)
* [PyTorch Autograd Tutorial](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html?utm_source=chatgpt.com)

## Video:

[The Fundamentals of Autograd](https://www.youtube.com/watch?v=M0fX15_-xrY&utm_source=chatgpt.com)

[1]: https://docs.pytorch.org/docs/stable/notes/autograd.html?utm_source=chatgpt.com "Autograd mechanics — PyTorch 2.11 documentation"
[2]: https://docs.pytorch.org/docs/main/notes/autograd.html?utm_source=chatgpt.com "Autograd mechanics — PyTorch main documentation"

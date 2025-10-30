# Task: Implement Gradient Accumulation with Mixed Precision Training

## Objective
You are working on training a large neural network, but your GPU memory is limited. Your task is to implement a training loop that uses **gradient accumulation** combined with **mixed precision training** to effectively train with larger batch sizes than would normally fit in memory.

## Context
You are provided with:
- A simple PyTorch model (a small CNN for image classification)
- A synthetic dataset
- A basic training setup

## Requirements
Your implementation must:

1. **Implement gradient accumulation** that accumulates gradients over `accumulation_steps` micro-batches before performing a single optimizer step.

2. **Use mixed precision training** (FP16) with PyTorch's `torch.cuda.amp` or equivalent functionality.

3. **Correctly scale the loss** by dividing by the number of accumulation steps to ensure the effective batch size matches the desired batch size.

4. **Only call optimizer.step() and optimizer.zero_grad()** after accumulating the specified number of micro-batches.

5. **Use a GradScaler** for mixed precision training to handle gradient scaling and unscaling properly.

6. **Train for exactly 5 steps** (5 optimizer updates), where each step involves accumulating gradients over multiple micro-batches.

7. **Return a training log** as a list of dictionaries, where each dictionary contains:
   - `"step"`: the optimizer step number (1-5)
   - `"loss"`: the average loss for that accumulated batch (as a Python float)
   - `"lr"`: the current learning rate

8. **Save the final model state** to a file named `final_model.pth` using `torch.save()`.

## Implementation Details
- The micro-batch size is 8
- The number of accumulation steps is 4
- The effective batch size is therefore 32 (8 × 4)
- Use a learning rate of 0.001
- Use the Adam optimizer
- Use CrossEntropyLoss as the loss function

## Output Format
Your function should be named `train_with_gradient_accumulation()` and should return a list of 5 dictionaries with the training log.

## Example Output Structure
```python
[
    {"step": 1, "loss": 2.3045, "lr": 0.001},
    {"step": 2, "loss": 2.2891, "lr": 0.001},
    {"step": 3, "loss": 2.2654, "lr": 0.001},
    {"step": 4, "loss": 2.2398, "lr": 0.001},
    {"step": 5, "loss": 2.2103, "lr": 0.001}
]
```

## Important Notes
- Make sure gradients are properly accumulated and not cleared until after optimizer.step()
- Ensure the GradScaler is used correctly with mixed precision training
- The loss logging should reflect the average loss over the accumulated micro-batches
- Do not use device="cuda" if CUDA is not available; the code should work on CPU as well (though mixed precision is primarily for GPU)


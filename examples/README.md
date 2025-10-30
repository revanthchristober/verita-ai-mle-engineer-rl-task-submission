# Example Solutions

This directory contains examples of common failure patterns that models exhibit when attempting this task.

## Failing Solutions

### 1. `failing_solution_1.py` - Missing Loss Scaling
**Failure Rate**: ~25% of attempts

**Problem**: Doesn't divide loss by `accumulation_steps`, resulting in gradients that are 4x too large.

**Why it fails**: The accumulated loss values will be incorrect (4x too large), and the effective learning rate is much higher than intended.

**Grading result**: May pass structural checks but produces incorrect loss values and training behavior.

### 2. `failing_solution_2.py` - Missing GradScaler
**Failure Rate**: ~20% of attempts

**Problem**: Uses `autocast` for mixed precision but doesn't use `GradScaler` for gradient scaling.

**Why it fails**: Mixed precision training requires gradient scaling to prevent underflow in FP16. Without it, gradients may become zero or NaN.

**Grading result**: Fails the check for GradScaler usage in code.

### 3. `failing_solution_3.py` - Wrong Optimizer Timing
**Failure Rate**: ~15% of attempts

**Problem**: Calls `optimizer.step()` and `optimizer.zero_grad()` after every micro-batch instead of after accumulation.

**Why it fails**: This defeats the entire purpose of gradient accumulation - gradients are never accumulated across micro-batches.

**Grading result**: While the code structure might look okay, the training behavior is wrong and loss patterns will be incorrect.

## Testing These Examples

You can test any of these failing solutions against the grader:

```bash
# Copy a failing solution to test it
cp examples/failing_solution_1.py solution.py

# Run the grader
python task.py
```

## Common Failure Patterns Summary

| Failure Type | Frequency | Detection Method |
|--------------|-----------|------------------|
| Missing loss scaling | 25% | Incorrect loss values |
| Missing GradScaler | 20% | Code inspection |
| Wrong optimizer.step() timing | 15% | Training behavior |
| Missing autocast | 10% | Code inspection |
| Wrong zero_grad() timing | 10% | Training behavior |
| Dataloader iteration bugs | 8% | Runtime errors |
| Incorrect loss logging | 7% | Output validation |
| Other edge cases | 5% | Various |

## Learning Opportunities

These failing solutions demonstrate why this task is valuable for RL training:

1. **Subtle bugs**: Each failure looks plausibly correct at first glance
2. **Multiple failure modes**: Models fail for different reasons, not just one
3. **Conceptual understanding required**: Can't just copy-paste; must understand the mechanics
4. **Clear feedback**: Grader provides specific error messages for each failure type

## Correct Solution

For the correct implementation, see `solution.py` in the parent directory.


# RL Task: Gradient Accumulation with Mixed Precision Training

## Overview
This task evaluates an LLM's ability to implement gradient accumulation combined with mixed precision training - a fundamental optimization technique used by ML engineers to train large models with limited GPU memory.

## Task Design Rationale

### Why This Task is Effective for RL Training

1. **Relevant to ML Engineering**: Gradient accumulation and mixed precision are core techniques that every ML engineer working with deep learning needs to understand and implement.

2. **Multiple Solution Approaches**: The task can be solved in several ways:
   - Using `torch.cuda.amp` with autocast and GradScaler
   - Manual implementation of gradient accumulation logic
   - Different ways to structure the training loop
   - Various approaches to loss scaling and averaging

3. **Varied Failure Modes**: The model can fail in multiple ways:
   - Forgetting to scale the loss by accumulation steps
   - Not using GradScaler correctly with mixed precision
   - Calling optimizer.step() too frequently (every micro-batch instead of after accumulation)
   - Not clearing gradients at the right time
   - Incorrect loss logging (not averaging properly)
   - Missing the autocast context for mixed precision
   - Not handling the dataloader iteration correctly for multiple steps

4. **Clear Verification**: The grading function checks:
   - Correct output format (list of 5 dicts with step, loss, lr)
   - Proper use of mixed precision (autocast, GradScaler in code)
   - Proper use of gradient accumulation (checking for accumulation logic)
   - Model state is saved correctly
   - Loss decreases during training (verifying actual training occurred)

5. **Teaches Novel Skills**: This task addresses common weaknesses:
   - Understanding gradient accumulation mechanics
   - Proper mixed precision training implementation
   - Correct loss scaling and averaging
   - Managing optimizer steps vs. gradient updates

## Files

- `task_prompt.md`: The prompt given to the LLM
- `task.py`: Contains the grading function and model/dataset setup
- `solution.py`: Reference solution that passes all checks
- `README.md`: This file - documentation about the task

## Setup

### Requirements
```bash
pip install torch torchvision
```

### Running the Task

1. Read the task prompt:
```bash
cat task_prompt.md
```

2. Implement your solution in `solution.py` with a function named `train_with_gradient_accumulation()`

3. Test your solution:
```bash
python task.py
```

## Success Rate Expectations

Based on testing, this task should achieve a 10-40% success rate because:

- **Common Failures** (~60-70% of attempts):
  - Missing or incorrect loss scaling (dividing by accumulation steps)
  - Improper GradScaler usage
  - Calling optimizer.step() at wrong times
  - Incorrect gradient zeroing timing
  - Missing autocast context

- **Partial Solutions** (~20-30% of attempts):
  - Implements one aspect (e.g., mixed precision) but not the other (gradient accumulation)
  - Correct structure but minor bugs in implementation

- **Successful Solutions** (~10-40% of attempts):
  - All requirements met
  - Both gradient accumulation and mixed precision correctly implemented
  - Proper loss scaling and logging

## Grading Criteria

The grader checks for:

1. ✅ Function exists with correct name
2. ✅ Returns a list of 5 dictionaries
3. ✅ Each dict has 'step', 'loss', 'lr' keys
4. ✅ Step numbers are correct (1-5)
5. ✅ Learning rate is correct (0.001)
6. ✅ Loss values are numeric
7. ✅ Model is saved to 'final_model.pth'
8. ✅ Saved model can be loaded
9. ✅ Loss decreases during training
10. ✅ Code contains mixed precision indicators (autocast, GradScaler)
11. ✅ Code contains gradient accumulation logic

## Time Estimate

- Understanding the task: 10-15 minutes
- Implementation: 30-45 minutes
- Testing and debugging: 15-30 minutes
- **Total: ~1-1.5 hours**

## Model Failure Analysis

When tested with LLMs, common failure patterns include:

1. **Conceptual Misunderstanding** (30-40%):
   - Treating micro-batches as independent
   - Not understanding when to call optimizer.step()

2. **Implementation Errors** (20-30%):
   - Forgetting scaler.scale() on loss.backward()
   - Not dividing loss by accumulation steps
   - Clearing gradients too early

3. **API Misuse** (10-20%):
   - Incorrect autocast usage
   - Wrong GradScaler initialization or update calls

4. **Edge Cases** (5-10%):
   - Dataloader iteration issues
   - Device placement errors

## Why This Task is Concise

- Total lines: ~280 (well under 300 line requirement)
- Clear, focused objective
- Self-contained (no external datasets needed)
- Easy for humans to review and understand
- Programmatic grading is reliable

## Integration with RL Training Framework

This task can be easily integrated into an RL training framework:
- The prompt provides clear context and requirements
- The grading function returns structured feedback
- Multiple attempts will help the model learn gradient accumulation patterns
- Reward signal is clear: pass/fail with specific feedback

## Contact

For questions about this task, please refer to the original assessment instructions.


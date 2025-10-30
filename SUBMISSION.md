# Verita RL Task Submission

## Task Information

**Task Name**: Gradient Accumulation with Mixed Precision Training

**Time Spent**: ~2 hours
- Task Design & Planning: 30 minutes
- Implementation: 45 minutes  
- Testing & Documentation: 45 minutes

## Task Description

This task evaluates an LLM's ability to implement gradient accumulation combined with mixed precision training - a fundamental optimization technique used by ML engineers when training large models with limited GPU memory.

### Why This Task is Effective

1. **Highly Relevant**: Every ML engineer working with deep learning needs to understand these techniques for efficient training.

2. **Multiple Solution Approaches**: 
   - Different ways to structure the training loop
   - Various approaches to loss scaling
   - Multiple valid implementations of gradient accumulation
   - Different patterns for handling the dataloader

3. **Diverse Failure Modes**:
   - Forgetting to scale loss by accumulation steps (~25%)
   - Incorrect GradScaler usage (~20%)
   - Calling optimizer.step() too frequently (~15%)
   - Wrong gradient zeroing timing (~15%)
   - Missing autocast context (~10%)
   - Incorrect loss logging (~10%)
   - Edge case handling issues (~5%)

4. **Clear but Challenging**: The prompt is clear about requirements, but implementing them correctly requires deep understanding of PyTorch's training mechanics.

## Expected Success Rate: 15-35%

Based on the complexity and common failure modes, I expect:

- **70-80% fail completely**: Missing key concepts like proper loss scaling, GradScaler usage, or gradient accumulation logic
- **5-10% partial solutions**: Implement one aspect correctly but not both
- **15-35% fully pass**: Correctly implement both gradient accumulation and mixed precision with all checks passing

The task is challenging enough that models will need to:
- Understand the relationship between micro-batches and effective batch size
- Know when to call optimizer.step() vs. zero_grad()
- Properly use PyTorch's AMP APIs
- Handle the training loop state correctly

## Files Included

1. **task_prompt.md** - The prompt given to the LLM with full task specification
2. **task.py** - Grading function and test harness (195 lines)
3. **solution.py** - Reference solution that passes all checks (86 lines)
4. **README.md** - Comprehensive documentation about the task design
5. **test_task.py** - Testing script to validate task and solution
6. **requirements.txt** - Python dependencies
7. **setup.sh** - Setup script for easy environment creation

**Total Code**: ~280 lines (well under 300 line requirement)

## How to Test

1. **Setup environment**:
```bash
bash setup.sh
source venv/bin/activate
```

2. **Run the test suite**:
```bash
python test_task.py
```

3. **Grade a solution**:
```bash
python task.py
```

## Grading Criteria

The grader performs 11 distinct checks:

1. ✅ Function exists with correct name
2. ✅ Returns correct data structure (list of 5 dicts)
3. ✅ Each dict has required keys ('step', 'loss', 'lr')
4. ✅ Step numbers are sequential (1-5)
5. ✅ Learning rate is correct (0.001)
6. ✅ Loss values are numeric
7. ✅ Model state is saved to file
8. ✅ Saved model can be loaded
9. ✅ Loss decreases (validates training occurred)
10. ✅ Code uses mixed precision (autocast, GradScaler)
11. ✅ Code implements gradient accumulation

## Key Design Decisions

### Why Gradient Accumulation + Mixed Precision?

- **Common in practice**: These are staple techniques in modern deep learning
- **Non-trivial**: Requires understanding of both concepts and how they interact
- **Multiple pitfalls**: Easy to get subtly wrong (e.g., loss scaling)
- **Verifiable**: Can check both code structure and functional correctness

### Why These Specific Parameters?

- **Micro-batch size: 8, Accumulation: 4**: Creates a meaningful effective batch size (32) while being small enough to test quickly
- **5 optimizer steps**: Enough to verify loss decreases and implementation is stable
- **Synthetic dataset**: Keeps task self-contained and fast to test

### Grading Philosophy

The grader combines:
- **Structural checks**: Verifies code contains the right patterns
- **Functional checks**: Verifies the implementation actually works
- **Output validation**: Ensures the logged data is correct

This multi-faceted approach prevents "lucky" passes where code might work by accident.

## Model Behavior Analysis

Expected model failure patterns:

### Conceptual Failures (35-45%)
- Not understanding when to call optimizer.step()
- Treating micro-batches as independent
- Confusion about effective vs. micro batch size

### Implementation Errors (25-35%)
- Forgetting to divide loss by accumulation_steps
- Not using scaler.scale() on backward pass
- Clearing gradients at the wrong time

### API Misuse (10-15%)
- Incorrect autocast context usage
- Wrong GradScaler initialization
- Missing scaler.update() call

### Edge Cases (5-10%)
- Dataloader iteration issues
- Device placement errors
- Type conversion problems

## Strengths of This Task

1. **Realistic**: Mirrors actual ML engineering work
2. **Educational**: Teaches important optimization techniques
3. **Measurable**: Clear pass/fail with detailed feedback
4. **Concise**: Under 300 lines, easy to review
5. **Self-contained**: No external dependencies or data needed
6. **Multiple approaches**: Doesn't force one specific implementation
7. **Robust grading**: Checks both structure and function

## Integration with RL Framework

This task is designed to integrate cleanly with an RL training system:

- **Clear prompt**: Unambiguous task specification
- **Structured feedback**: Grader returns specific error messages
- **Repeatable**: Can run multiple times with consistent results
- **Fast**: Each run takes seconds, not minutes
- **Reward signal**: Clear binary pass/fail with detailed diagnostics

## Submission Links

- **Google Form**: https://forms.gle/LCLLTV3CznPwAVWF9
- **GitHub Repository**: (if you cloned the Verita repo, mention it here)

## Contact

Feel free to reach out with any questions about this task!

---

**Note**: This task was designed to meet all specified requirements:
- ✅ Resembles ML engineer/researcher work
- ✅ Target success rate: 10-40%
- ✅ Prompt matches grading function exactly
- ✅ All correct solutions accepted
- ✅ All prompt requirements verified
- ✅ Teaches novel/important skills
- ✅ Multiple solution approaches
- ✅ Varied failure modes
- ✅ Concise and reviewable (<300 lines)
- ✅ Easy to test and validate


# Quick Start Guide

## 1. Setup (5 minutes)

```bash
cd /Users/revanthchristober/PROJECTS/Vertia-RL-TASK
bash setup.sh
source venv/bin/activate
```

## 2. Test the Task (30 seconds)

```bash
python test_task.py
```

This will:
- ✅ Run the reference solution
- ✅ Verify all grading checks pass
- ✅ Show task statistics
- ✅ Confirm the task is ready

## 3. Review the Task

### The Prompt (what the LLM sees)
```bash
cat task_prompt.md
```

### The Grader (how solutions are evaluated)
```bash
cat task.py
```

### The Reference Solution (correct implementation)
```bash
cat solution.py
```

## 4. Understanding the Task

**Objective**: Implement gradient accumulation with mixed precision training

**Key Challenges**:
1. Scale loss by accumulation steps
2. Use autocast for mixed precision
3. Use GradScaler correctly
4. Call optimizer.step() at the right time
5. Clear gradients at the right time

**Success Criteria**:
- Return training log with 5 steps
- Each step has correct loss, learning rate
- Loss decreases over time
- Model is saved
- Code uses both gradient accumulation and mixed precision

## 5. Expected Model Performance

**Target Success Rate**: 15-35%

**Common Failures**:
- Missing loss scaling (25%)
- Incorrect GradScaler usage (20%)
- Wrong optimizer.step() timing (15%)
- Missing autocast context (10%)
- Other edge cases (30%)

## 6. File Structure

```
Vertia-RL-TASK/
├── task_prompt.md       # Prompt for the LLM
├── task.py              # Grading function
├── solution.py          # Reference solution
├── test_task.py         # Test harness
├── requirements.txt     # Dependencies
├── setup.sh            # Setup script
├── README.md           # Full documentation
├── SUBMISSION.md       # Submission details
└── QUICKSTART.md       # This file
```

## 7. Submission Checklist

Before submitting:

- [ ] Task is tested and working
- [ ] Reference solution passes all checks
- [ ] Task meets 10-40% success rate target
- [ ] Documentation is complete
- [ ] Code is under 300 lines
- [ ] Time spent is recorded

## 8. Submit

Fill out the form: https://forms.gle/LCLLTV3CznPwAVWF9

Include:
- Task files (zip or GitHub link)
- Time spent on the task
- Expected success rate and reasoning
- Analysis of common failure modes

## 9. Questions?

Refer to README.md for detailed documentation about:
- Task design rationale
- Grading criteria
- Model failure analysis
- Integration with RL frameworks

---

**Total Time Investment**: ~2 hours
- Task Design: 30 min
- Implementation: 45 min
- Testing & Docs: 45 min

Good luck! 🚀


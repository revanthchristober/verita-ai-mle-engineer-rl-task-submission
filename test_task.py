"""
Test script to validate the task and solution.

This script:
1. Runs the reference solution
2. Grades it
3. Provides statistics on the task
"""

import os
import sys
import time
from task import grade_solution, get_task_prompt


def test_reference_solution():
    """Test that the reference solution passes all checks."""
    print("=" * 60)
    print("Testing Reference Solution")
    print("=" * 60)
    
    start_time = time.time()
    
    # Grade the solution
    result = grade_solution('solution.py')
    
    elapsed_time = time.time() - start_time
    
    print(f"\n✓ Passed: {result['passed']}")
    print(f"✓ Feedback: {result['feedback']}")
    print(f"✓ Execution time: {elapsed_time:.2f} seconds")
    
    if result['passed']:
        print("\n✅ Reference solution passed all checks!")
    else:
        print("\n❌ Reference solution failed!")
        sys.exit(1)
    
    return result


def print_task_statistics():
    """Print statistics about the task."""
    print("\n" + "=" * 60)
    print("Task Statistics")
    print("=" * 60)
    
    # Count lines in each file
    files_to_count = ['task_prompt.md', 'task.py', 'solution.py']
    total_lines = 0
    
    for filename in files_to_count:
        if os.path.exists(filename):
            with open(filename, 'r') as f:
                lines = len(f.readlines())
                total_lines += lines
                print(f"✓ {filename}: {lines} lines")
    
    print(f"\n✓ Total lines of code: {total_lines}")
    print(f"✓ Under 300 line requirement: {'✅ Yes' if total_lines < 300 else '❌ No'}")
    
    # Print task complexity metrics
    print("\n" + "=" * 60)
    print("Task Complexity Metrics")
    print("=" * 60)
    print("✓ Requires understanding of:")
    print("  - Gradient accumulation mechanics")
    print("  - Mixed precision training (AMP)")
    print("  - PyTorch training loops")
    print("  - Loss scaling and averaging")
    print("  - Optimizer step timing")
    print("\n✓ Multiple solution approaches possible")
    print("✓ Multiple failure modes for the model")
    print("✓ Clear verification criteria")


def print_task_prompt():
    """Print the task prompt."""
    print("\n" + "=" * 60)
    print("Task Prompt")
    print("=" * 60)
    
    try:
        prompt = get_task_prompt()
        print(prompt)
    except Exception as e:
        print(f"Error loading task prompt: {e}")


if __name__ == '__main__':
    print("🚀 Testing RL Task: Gradient Accumulation with Mixed Precision\n")
    
    # Run tests
    test_reference_solution()
    print_task_statistics()
    
    print("\n" + "=" * 60)
    print("All Tests Passed! ✅")
    print("=" * 60)
    print("\nThis task is ready for evaluation.")
    print("\nTo view the task prompt that would be given to the LLM:")
    print("  cat task_prompt.md")
    print("\nTo test a solution:")
    print("  python task.py")


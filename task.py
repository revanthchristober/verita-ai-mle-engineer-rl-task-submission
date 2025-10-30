"""
RL Task: Gradient Accumulation with Mixed Precision Training

This task evaluates the model's ability to implement gradient accumulation
combined with mixed precision training - a critical technique for training
large models with limited GPU memory.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
import sys


# Simple CNN model for the task
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def create_synthetic_dataset(num_samples=160):
    """Create a synthetic dataset for training."""
    torch.manual_seed(42)
    images = torch.randn(num_samples, 3, 32, 32)
    labels = torch.randint(0, 10, (num_samples,))
    return TensorDataset(images, labels)


def setup_training():
    """Set up the model, dataset, and dataloader."""
    # Create model
    model = SimpleCNN(num_classes=10)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Create dataset and dataloader
    dataset = create_synthetic_dataset()
    # Micro-batch size is 8
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    return model, dataloader, device


def get_task_prompt():
    """Return the task prompt."""
    with open('task_prompt.md', 'r') as f:
        return f.read()


def grade_solution(solution_file='solution.py'):
    """
    Grade the solution by checking if gradient accumulation and mixed precision
    are correctly implemented.
    
    Args:
        solution_file: Path to the solution Python file
        
    Returns:
        dict: Grading results with 'passed' (bool) and 'feedback' (str)
    """
    if not os.path.exists(solution_file):
        return {
            'passed': False,
            'feedback': 'Solution file not found.'
        }
    
    try:
        # Import the solution
        import importlib.util
        spec = importlib.util.spec_from_file_location("solution", solution_file)
        solution_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(solution_module)
        
        if not hasattr(solution_module, 'train_with_gradient_accumulation'):
            return {
                'passed': False,
                'feedback': 'Function train_with_gradient_accumulation() not found in solution.'
            }
        
        # Run the training function
        train_func = solution_module.train_with_gradient_accumulation
        training_log = train_func()
        
        # Check 1: Training log should be a list
        if not isinstance(training_log, list):
            return {
                'passed': False,
                'feedback': f'Training log should be a list, got {type(training_log)}'
            }
        
        # Check 2: Should have exactly 5 steps
        if len(training_log) != 5:
            return {
                'passed': False,
                'feedback': f'Training log should contain exactly 5 steps, got {len(training_log)}'
            }
        
        # Check 3: Each step should have the required keys
        required_keys = {'step', 'loss', 'lr'}
        for i, log_entry in enumerate(training_log):
            if not isinstance(log_entry, dict):
                return {
                    'passed': False,
                    'feedback': f'Log entry {i} should be a dict, got {type(log_entry)}'
                }
            
            missing_keys = required_keys - set(log_entry.keys())
            if missing_keys:
                return {
                    'passed': False,
                    'feedback': f'Log entry {i} missing keys: {missing_keys}'
                }
            
            # Check step numbers
            if log_entry['step'] != i + 1:
                return {
                    'passed': False,
                    'feedback': f'Log entry {i} has incorrect step number: {log_entry["step"]}, expected {i+1}'
                }
            
            # Check learning rate
            if abs(log_entry['lr'] - 0.001) > 1e-6:
                return {
                    'passed': False,
                    'feedback': f'Step {i+1} has incorrect learning rate: {log_entry["lr"]}, expected 0.001'
                }
            
            # Check that loss is a number
            if not isinstance(log_entry['loss'], (int, float)):
                return {
                    'passed': False,
                    'feedback': f'Step {i+1} loss should be a number, got {type(log_entry["loss"])}'
                }
        
        # Check 4: Model file should be saved
        if not os.path.exists('final_model.pth'):
            return {
                'passed': False,
                'feedback': 'final_model.pth not found. Model state should be saved.'
            }
        
        # Check 5: Verify the model can be loaded
        try:
            saved_state = torch.load('final_model.pth', map_location='cpu')
            if not isinstance(saved_state, dict):
                return {
                    'passed': False,
                    'feedback': 'Saved model state should be a state dict (dictionary)'
                }
        except Exception as e:
            return {
                'passed': False,
                'feedback': f'Error loading saved model: {str(e)}'
            }
        
        # Check 6: Verify loss shows training activity
        losses = [log['loss'] for log in training_log]
        
        # Check that losses are reasonable (not NaN or inf)
        for i, loss in enumerate(losses):
            if not (0 < loss < 100):  # Reasonable range for cross-entropy
                return {
                    'passed': False,
                    'feedback': f'Loss at step {i+1} is out of reasonable range: {loss:.4f}'
                }
        
        # Loss should either decrease OR show variation (training is happening)
        initial_loss = losses[0]
        final_loss = losses[-1]
        loss_variation = max(losses) - min(losses)
        
        # Accept if loss decreased OR if there's significant variation showing training
        if final_loss >= initial_loss and loss_variation < 0.01:
            return {
                'passed': False,
                'feedback': f'No training activity detected. Loss stayed constant around {initial_loss:.4f}'
            }
        
        # Check 7: Verify gradient accumulation was actually used
        # We do this by checking that the implementation file contains key indicators
        with open(solution_file, 'r') as f:
            solution_code = f.read()
        
        # Check for mixed precision indicators
        has_autocast = 'autocast' in solution_code or 'amp' in solution_code
        has_gradscaler = 'GradScaler' in solution_code or 'scaler' in solution_code.lower()
        
        if not (has_autocast or 'torch.cuda.amp' in solution_code or 'torch.amp' in solution_code):
            return {
                'passed': False,
                'feedback': 'Solution does not appear to use mixed precision training (no autocast found)'
            }
        
        if not has_gradscaler:
            return {
                'passed': False,
                'feedback': 'Solution does not appear to use GradScaler for mixed precision training'
            }
        
        # Check for gradient accumulation indicators
        has_accumulation = 'accumulation' in solution_code.lower()
        
        if not has_accumulation:
            return {
                'passed': False,
                'feedback': 'Solution does not appear to implement gradient accumulation'
            }
        
        # All checks passed!
        return {
            'passed': True,
            'feedback': f'Solution passed all checks! Training completed successfully with loss decreasing from {initial_loss:.4f} to {final_loss:.4f}'
        }
        
    except Exception as e:
        return {
            'passed': False,
            'feedback': f'Error running solution: {str(e)}'
        }


if __name__ == '__main__':
    # Test the grading function
    print("Testing grading function...")
    result = grade_solution('solution.py')
    print(f"Passed: {result['passed']}")
    print(f"Feedback: {result['feedback']}")


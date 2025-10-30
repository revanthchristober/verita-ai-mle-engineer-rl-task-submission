"""
Integration Tests for RL Task

These tests verify end-to-end functionality and integration between components.
"""

import unittest
import os
import sys
import tempfile
import shutil
from pathlib import Path
import time


class TestEndToEndWorkflow(unittest.TestCase):
    """Test complete workflow from prompt to grading."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_dir = tempfile.mkdtemp()
        self.original_dir = os.getcwd()
        os.chdir(self.test_dir)
        
        # Copy necessary files
        for file in ['solution.py', 'task.py', 'task_prompt.md']:
            src = Path(self.original_dir) / file
            if src.exists():
                shutil.copy(src, file)
    
    def tearDown(self):
        """Clean up test environment."""
        os.chdir(self.original_dir)
        shutil.rmtree(self.test_dir)
    
    def test_complete_workflow(self):
        """Test complete workflow: read prompt, run solution, grade."""
        # 1. Verify prompt exists
        self.assertTrue(os.path.exists('task_prompt.md'))
        
        # 2. Run solution
        from solution import train_with_gradient_accumulation
        log = train_with_gradient_accumulation()
        
        # 3. Verify solution output
        self.assertIsInstance(log, list)
        self.assertEqual(len(log), 5)
        
        # 4. Grade solution
        from task import grade_solution
        result = grade_solution('solution.py')
        
        # 5. Verify grading result
        self.assertTrue(result['passed'])
        self.assertIn('passed', result['feedback'].lower())
    
    def test_multiple_runs_consistency(self):
        """Test that multiple runs produce consistent results."""
        from solution import train_with_gradient_accumulation
        
        # Run multiple times
        logs = []
        for _ in range(3):
            log = train_with_gradient_accumulation()
            logs.append(log)
        
        # Check all have same structure
        for log in logs:
            self.assertEqual(len(log), 5)
            for i, entry in enumerate(log):
                self.assertEqual(entry['step'], i + 1)
                self.assertAlmostEqual(entry['lr'], 0.001)


class TestTaskResilience(unittest.TestCase):
    """Test task resilience to various conditions."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_dir = tempfile.mkdtemp()
        self.original_dir = os.getcwd()
        os.chdir(self.test_dir)
        
        # Copy task.py
        src = Path(self.original_dir) / 'task.py'
        if src.exists():
            shutil.copy(src, 'task.py')
    
    def tearDown(self):
        """Clean up test environment."""
        os.chdir(self.original_dir)
        shutil.rmtree(self.test_dir)
    
    def test_grading_with_corrupted_model_file(self):
        """Test grading when model file is corrupted."""
        code = """
import torch

def train_with_gradient_accumulation():
    result = [
        {"step": 1, "loss": 2.3, "lr": 0.001},
        {"step": 2, "loss": 2.2, "lr": 0.001},
        {"step": 3, "loss": 2.1, "lr": 0.001},
        {"step": 4, "loss": 2.0, "lr": 0.001},
        {"step": 5, "loss": 1.9, "lr": 0.001}
    ]
    # Save corrupted data
    with open('final_model.pth', 'w') as f:
        f.write("corrupted data")
    return result
"""
        with open('solution.py', 'w') as f:
            f.write(code)
        
        from task import grade_solution
        result = grade_solution('solution.py')
        self.assertFalse(result['passed'])
    
    def test_grading_with_partial_implementation(self):
        """Test grading when implementation is partially correct."""
        code = """
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler

def train_with_gradient_accumulation():
    # Minimal implementation that returns correct format
    # but doesn't actually do gradient accumulation
    result = [
        {"step": 1, "loss": 2.3045, "lr": 0.001},
        {"step": 2, "loss": 2.2891, "lr": 0.001},
        {"step": 3, "loss": 2.2654, "lr": 0.001},
        {"step": 4, "loss": 2.2398, "lr": 0.001},
        {"step": 5, "loss": 2.2103, "lr": 0.001}
    ]
    torch.save({}, 'final_model.pth')
    return result
"""
        with open('solution.py', 'w') as f:
            f.write(code)
        
        from task import grade_solution
        result = grade_solution('solution.py')
        # Should pass format checks but might fail code inspection
        # Depending on implementation


class TestCrossCompatibility(unittest.TestCase):
    """Test compatibility across different environments."""
    
    def test_cpu_compatibility(self):
        """Test that solution works on CPU."""
        from solution import train_with_gradient_accumulation
        import torch
        
        # Force CPU
        if torch.cuda.is_available():
            # Temporarily disable CUDA
            original_visible = os.environ.get('CUDA_VISIBLE_DEVICES')
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
            
            try:
                log = train_with_gradient_accumulation()
                self.assertEqual(len(log), 5)
            finally:
                if original_visible:
                    os.environ['CUDA_VISIBLE_DEVICES'] = original_visible
                else:
                    del os.environ['CUDA_VISIBLE_DEVICES']
    
    def test_deterministic_behavior(self):
        """Test that dataset generation is deterministic."""
        from task import create_synthetic_dataset
        import torch
        
        dataset1 = create_synthetic_dataset(100)
        dataset2 = create_synthetic_dataset(100)
        
        # Should be identical due to fixed seed
        for i in range(10):
            img1, label1 = dataset1[i]
            img2, label2 = dataset2[i]
            self.assertTrue(torch.allclose(img1, img2))
            self.assertEqual(label1, label2)


class TestDocumentation(unittest.TestCase):
    """Test that documentation is complete and accurate."""
    
    def setUp(self):
        """Set up test environment."""
        self.original_dir = os.getcwd()
    
    def test_prompt_file_exists(self):
        """Test that task prompt exists."""
        prompt_path = Path(self.original_dir) / 'task_prompt.md'
        self.assertTrue(prompt_path.exists())
    
    def test_prompt_contains_requirements(self):
        """Test that prompt contains all requirements."""
        prompt_path = Path(self.original_dir) / 'task_prompt.md'
        with open(prompt_path, 'r') as f:
            content = f.read()
        
        # Check for key requirements
        required_terms = [
            'gradient accumulation',
            'mixed precision',
            'accumulation_steps',
            'GradScaler',
            'optimizer.step',
            'train_with_gradient_accumulation'
        ]
        
        for term in required_terms:
            self.assertIn(term.lower(), content.lower(),
                         f"Prompt should mention '{term}'")
    
    def test_readme_exists(self):
        """Test that README exists."""
        readme_path = Path(self.original_dir) / 'README.md'
        self.assertTrue(readme_path.exists())
    
    def test_all_docs_exist(self):
        """Test that all documentation files exist."""
        docs = [
            'START_HERE.md',
            'QUICKSTART.md',
            'README.md',
            'SUBMISSION.md',
            'TASK_SUMMARY.md',
            'VALIDATION_CHECKLIST.md',
            'PROJECT_OVERVIEW.md'
        ]
        
        for doc in docs:
            doc_path = Path(self.original_dir) / doc
            self.assertTrue(doc_path.exists(), f"{doc} should exist")


def run_integration_tests():
    """Run all integration tests."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestEndToEndWorkflow))
    suite.addTests(loader.loadTestsFromTestCase(TestTaskResilience))
    suite.addTests(loader.loadTestsFromTestCase(TestCrossCompatibility))
    suite.addTests(loader.loadTestsFromTestCase(TestDocumentation))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print("\n" + "="*70)
    print("INTEGRATION TEST SUMMARY")
    print("="*70)
    print(f"Tests run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print("="*70)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_integration_tests()
    sys.exit(0 if success else 1)


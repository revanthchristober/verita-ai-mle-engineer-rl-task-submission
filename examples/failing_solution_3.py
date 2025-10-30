"""
Example of a FAILING solution: Wrong optimizer.step() timing

This solution calls optimizer.step() on every micro-batch instead of
after accumulating gradients, defeating the purpose of gradient accumulation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.cuda.amp import autocast, GradScaler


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


def train_with_gradient_accumulation():
    """
    FAILING IMPLEMENTATION: Calls optimizer.step() too frequently
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN(num_classes=10).to(device)
    
    micro_batch_size = 8
    accumulation_steps = 4
    learning_rate = 0.001
    num_optimizer_steps = 5
    
    dataset = create_synthetic_dataset(num_samples=160)
    dataloader = DataLoader(dataset, batch_size=micro_batch_size, shuffle=True)
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    scaler = GradScaler()
    
    model.train()
    training_log = []
    
    data_iter = iter(dataloader)
    total_steps = 0
    
    # BUG: This loop structure is wrong
    for step in range(num_optimizer_steps):
        step_losses = []
        
        for accumulation_idx in range(accumulation_steps):
            try:
                images, labels = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                images, labels = next(data_iter)
            
            images, labels = images.to(device), labels.to(device)
            
            # BUG: zero_grad() before EACH micro-batch clears accumulated gradients!
            optimizer.zero_grad()
            
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss = loss / accumulation_steps
            
            scaler.scale(loss).backward()
            
            # BUG: step() after EACH micro-batch defeats gradient accumulation!
            scaler.step(optimizer)
            scaler.update()
            
            step_losses.append(loss.item())
        
        training_log.append({
            'step': step + 1,
            'loss': sum(step_losses),
            'lr': learning_rate
        })
    
    torch.save(model.state_dict(), 'final_model.pth')
    
    return training_log


if __name__ == '__main__':
    log = train_with_gradient_accumulation()
    print("Training Log (INCORRECT - no gradient accumulation happening):")
    for entry in log:
        print(f"Step {entry['step']}: Loss = {entry['loss']:.4f}, LR = {entry['lr']}")


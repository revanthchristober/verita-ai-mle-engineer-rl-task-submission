"""
Example of a FAILING solution: Missing loss scaling

This solution implements gradient accumulation and mixed precision,
but FAILS because it doesn't scale the loss by accumulation_steps.
This is one of the most common mistakes.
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
    FAILING IMPLEMENTATION: Doesn't scale loss by accumulation_steps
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
    optimizer_step_count = 0
    
    while optimizer_step_count < num_optimizer_steps:
        accumulated_loss = 0.0
        optimizer.zero_grad()
        
        for accumulation_idx in range(accumulation_steps):
            try:
                images, labels = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                images, labels = next(data_iter)
            
            images, labels = images.to(device), labels.to(device)
            
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
                # BUG: Should divide by accumulation_steps here!
                # loss = loss / accumulation_steps
            
            scaler.scale(loss).backward()
            accumulated_loss += loss.item()
        
        scaler.step(optimizer)
        scaler.update()
        
        optimizer_step_count += 1
        
        training_log.append({
            'step': optimizer_step_count,
            'loss': accumulated_loss,
            'lr': learning_rate
        })
    
    torch.save(model.state_dict(), 'final_model.pth')
    
    return training_log


if __name__ == '__main__':
    # This will produce incorrect loss values (4x too large)
    log = train_with_gradient_accumulation()
    print("Training Log (INCORRECT - loss values are 4x too large):")
    for entry in log:
        print(f"Step {entry['step']}: Loss = {entry['loss']:.4f}, LR = {entry['lr']}")


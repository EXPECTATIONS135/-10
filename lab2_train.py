
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time

batch_size = 64

from lab1_data import train_dataset, test_dataset

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False
)


class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)     # трохи красивіше
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


model = SimpleNet()

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.015)

num_epochs = 5

for epoch in range(num_epochs):
    print(f"\nЕпоха {epoch + 1}/{num_epochs}")

    model.train()
    start_time = time.time()

    total = 0
    correct = 0
    running_loss = 0.0

    for batch_idx, (images, labels) in enumerate(train_loader):
        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, dim=1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        if (batch_idx + 1) % 100 == 0:
            print(f"  Batch {batch_idx+1}: Loss: {running_loss/100:.4f}, "
                  f"Accuracy: {100*correct/total:.2f}%")
            running_loss = 0.0

    print(f"Епоха завершена за {time.time() - start_time:.2f} сек. "
          f"Точність: {100*correct/total:.2f}%")


model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs, dim=1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"\nТочність на тестових даних: {100*correct/total:.2f}%")

torch.save(model.state_dict(), "mnist_model.pth")
print("Модель збережена у mnist_model.pth")
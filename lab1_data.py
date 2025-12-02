import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# -----------------------------
# Трансформації для MNIST
# -----------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# -----------------------------
# Завантаження даних
# -----------------------------
train_dataset = torchvision.datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_dataset = torchvision.datasets.MNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

# -----------------------------
# Відображення перших 9 зображень
# -----------------------------
plt.figure(figsize=(6, 6))

for i in range(9):
    image, label = train_dataset[i]
    plt.subplot(3, 3, i+1)
    plt.imshow(image.squeeze(), cmap='gray')
    plt.title(label)
    plt.axis('off')

plt.tight_layout()
plt.show()
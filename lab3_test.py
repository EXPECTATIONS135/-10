import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageOps
import matplotlib.pyplot as plt


class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)   # трохи акуратніше
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


model = SimpleNet()
model.load_state_dict(torch.load("mnist_model.pth"))
model.eval()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


def load_image(image_path):
    img = Image.open(image_path).convert("L")
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    img = ImageOps.invert(img)

    tensor = transform(img).unsqueeze(0)
    return tensor, img


def predict(image_path):
    img_tensor, original_img = load_image(image_path)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1)

        pred = torch.argmax(probs, dim=1).item()
        conf = probs[0, pred].item() * 100

    print(f"Predicted digit: {pred}, Confidence: {conf:.2f}%")

    plt.figure(figsize=(6, 3))

    plt.subplot(1, 2, 1)
    plt.title("Original")
    plt.imshow(original_img, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Transformed")
    shown = img_tensor.squeeze() * 0.5 + 0.5
    plt.imshow(shown.numpy(), cmap="gray")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    predict("Chislo1.png")
    predict("Chislo2.png")
    predict("Chislo3.png")
    predict("Chislo4.png")
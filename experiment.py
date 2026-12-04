import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

train_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

# lets see the first image and its label

image, label = train_data[0]
print(image.shape)
print(label)
print(train_data.classes)
plt.imshow(image.squeeze(), cmap="gray")
plt.show()

# Trying some other stuff below..
# Display the tenth image instead of the first.
# Print the number of images in each dataset.
# Print the clothing category name rather than its numerical label.
# Work out how many input neurons our neural network will need.

image, label = train_data[9]
print(len(train_data))
print(len(test_data))
print(train_data.classes[label])
plt.imshow(image.squeeze(), cmap="gray")
plt.title(train_data.classes[label])
plt.show()
print(image.numel())

# create a DataLoader for the training and test datasets

train_loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    test_data,
    batch_size=256,
    shuffle=False
)

# construct the neural network - i use seed 42 for reproducibility

torch.manual_seed(42)

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 10)
)

print(model)

# test the untrained model

image, label = test_data[0]

prediction = model(image.unsqueeze(0))

print("Output:", prediction)

print("Predicted class:",
      test_data.classes[prediction.argmax(dim=1).item()])

print("Actual class:",
      test_data.classes[label])
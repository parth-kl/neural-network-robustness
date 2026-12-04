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
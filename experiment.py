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

with torch.no_grad():
    prediction = model(image.unsqueeze(0))
    probabilities = torch.softmax(prediction, dim=1)

print("Output:", prediction)
print("Predicted class:",
      test_data.classes[prediction.argmax(dim=1).item()])
print("Actual class:", test_data.classes[label])
print(f"Confidence: {probabilities.max().item():.2%}")

# define the loss function and optimiser

loss_function = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# training loop

epochs = 5

for epoch in range(epochs):

    model.train()
    total_loss = 0

    for images, labels in train_loader:

        optimizer.zero_grad()

        predictions = model(images)

        loss = loss_function(predictions, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(f"Epoch {epoch+1}, Loss: {average_loss:.4f}")

# calculate test accuracy

def evaluate(model, noise_level=0):

    model.eval()

    correct = 0
    total = 0

    generator = torch.Generator().manual_seed(123)

    with torch.no_grad():

        for images, labels in test_loader:

            if noise_level > 0:
                noise = torch.randn(
                    images.shape, generator=generator
                )
                images = torch.clamp(
                    images + noise_level * noise, 0, 1
                )

            predictions = model(images)

            predicted_labels = predictions.argmax(dim=1)

            correct += (
                predicted_labels == labels
            ).sum().item()

            total += labels.size(0)

    return 100 * correct / total

# repeat original prediction

accuracy = evaluate(model)

print(f"Test accuracy: {accuracy:.2f}%")

image, label = test_data[0]

with torch.no_grad():

    prediction = model(image.unsqueeze(0))

    probabilities = torch.softmax(prediction, dim=1)

    predicted_label = prediction.argmax(dim=1).item()

print("Predicted:", test_data.classes[predicted_label])
print("Actual:", test_data.classes[label])
print("Confidence:", probabilities.max().item())

# investigating the confidence

for i in range(100):

    image, label = test_data[i]

    with torch.no_grad():

        prediction = model(image.unsqueeze(0))
        probabilities = torch.softmax(prediction, dim=1)

        predicted_label = probabilities.argmax(dim=1).item()
        confidence = probabilities.max().item()

    if predicted_label != label:
        print(
            f"Image {i}: "
            f"Predicted: {test_data.classes[predicted_label]}, "
            f"Actual: {test_data.classes[label]}, "
            f"Confidence: {confidence:.2%}"
        )

# inspecting the confidently misclassified image

image, label = test_data[68]

with torch.no_grad():
    prediction = model(image.unsqueeze(0))
    probabilities = torch.softmax(prediction, dim=1)
    confidence, predicted_label = probabilities.max(dim=1)

plt.figure()
plt.imshow(image.squeeze(), cmap="gray")

plt.title(
    f"Actual: {test_data.classes[label]}\n"
    f"Predicted: {test_data.classes[predicted_label.item()]}"
    f" ({confidence.item():.2%} confidence)"
)

plt.axis("off")
plt.savefig("confident_misclassification.png", dpi=200)
plt.close()

for name, probability in zip(
    test_data.classes, probabilities.squeeze()
):
    print(f"{name}: {probability.item():.4%}")

# visualise images under Gaussian noise

image, label = test_data[0]

noise_levels = [0, 0.1, 0.3, 0.5, 1.0]

noise = torch.randn_like(image)

fig, axes = plt.subplots(1, 5, figsize=(12, 3))

for ax, sigma in zip(axes, noise_levels):

    noisy_image = torch.clamp(
        image + sigma * noise, 0, 1
    )

    ax.imshow(noisy_image.squeeze(), cmap="gray",
              vmin=0, vmax=1)

    ax.set_title(f"Noise = {sigma}")
    ax.axis("off")

plt.tight_layout()
plt.savefig("noise_examples.png", dpi=200)
plt.close()

# evaluate accuracy and confidence under noise

def evaluate_metrics(model, noise_level=0):

    model.eval()

    correct = 0
    total = 0
    total_confidence = 0

    generator = torch.Generator().manual_seed(123)

    with torch.no_grad():

        for images, labels in test_loader:

            noise = torch.randn(
                images.shape, generator=generator
            )

            noisy_images = torch.clamp(
                images + noise_level * noise, 0, 1
            )

            predictions = model(noisy_images)

            probabilities = torch.softmax(
                predictions, dim=1
            )

            confidences, predicted_labels = (
                probabilities.max(dim=1)
            )

            correct += (
                predicted_labels == labels
            ).sum().item()

            total_confidence += confidences.sum().item()

            total += labels.size(0)

    accuracy = 100 * correct / total

    mean_confidence = 100 * total_confidence / total

    return accuracy, mean_confidence

# test baseline model at different noise levels

noise_levels = [
    0, 0.05, 0.1, 0.2, 0.3, 0.35,
    0.4, 0.5, 0.75, 1.0
]

baseline_accuracies = []
baseline_confidences = []

for sigma in noise_levels:

    accuracy, confidence = evaluate_metrics(
        model, noise_level=sigma
    )

    baseline_accuracies.append(accuracy)
    baseline_confidences.append(confidence)

    print(
        f"Noise: {sigma:.2f}, "
        f"Accuracy: {accuracy:.2f}%, "
        f"Confidence: {confidence:.2f}%"
    )

# plot the results

plt.figure(figsize=(8, 5))

plt.plot(
    noise_levels, baseline_accuracies,
    marker="o", label="Accuracy"
)

plt.plot(
    noise_levels, baseline_confidences,
    marker="s", label="Mean confidence"
)

plt.xlabel("Gaussian noise intensity")
plt.ylabel("Percentage (%)")
plt.title("Model Accuracy and Confidence Under Noise")
plt.ylim(0, 100)
plt.legend()
plt.grid()

plt.savefig("robustness.png", dpi=200,
            bbox_inches="tight")
plt.close()

# test model on completely random input

random_image = torch.rand(1, 28, 28)

with torch.no_grad():

    prediction = model(random_image.unsqueeze(0))

    probabilities = torch.softmax(prediction, dim=1)

    confidence, predicted_label = probabilities.max(dim=1)

class_name = test_data.classes[predicted_label.item()]

print("Random image prediction:", class_name)
print(f"Confidence: {confidence.item():.2%}")

plt.figure()
plt.imshow(random_image.squeeze(), cmap="gray")

plt.title(
    f"Predicted: {class_name}\n"
    f"Confidence: {confidence.item():.2%}"
)

plt.axis("off")
plt.savefig("random_input.png", dpi=200)
plt.close()

# investigate predictions on 1000 random images

random_images = torch.rand(1000, 1, 28, 28)

with torch.no_grad():

    predictions = model(random_images)
    probabilities = torch.softmax(predictions, dim=1)

    confidences, predicted_labels = probabilities.max(dim=1)

print(f"Mean confidence: {confidences.mean().item():.2%}")

print("Predictions above 90% confidence:",
      (confidences > 0.9).sum().item())

for i, name in enumerate(test_data.classes):

    count = (predicted_labels == i).sum().item()

    print(f"{name}: {count}")

# create second model for noise-augmented training

torch.manual_seed(42)

robust_model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 10)
)

robust_optimizer = torch.optim.Adam(
    robust_model.parameters(),
    lr=0.001
)

# train using noise augmentation

for epoch in range(epochs):

    robust_model.train()
    total_loss = 0

    for images, labels in train_loader:

        sigma = torch.rand(1).item() * 0.5

        noisy_images = torch.clamp(
            images + sigma * torch.randn_like(images),
            0, 1
        )

        robust_optimizer.zero_grad()

        predictions = robust_model(noisy_images)

        loss = loss_function(predictions, labels)

        loss.backward()

        robust_optimizer.step()

        total_loss += loss.item()

    print(
        f"Robust model epoch {epoch+1}, "
        f"Loss: {total_loss / len(train_loader):.4f}"
    )

# evaluate the second model

robust_accuracies = []
robust_confidences = []

for sigma in noise_levels:

    accuracy, confidence = evaluate_metrics(
        robust_model, noise_level=sigma
    )

    robust_accuracies.append(accuracy)
    robust_confidences.append(confidence)

    print(
        f"Noise: {sigma:.2f}, "
        f"Robust accuracy: {accuracy:.2f}%, "
        f"Confidence: {confidence:.2f}%"
    )

# compare the two models

plt.figure(figsize=(8, 5))

plt.plot(
    noise_levels, baseline_accuracies,
    marker="o", label="Baseline accuracy"
)

plt.plot(
    noise_levels, robust_accuracies,
    marker="s", label="Noise-trained accuracy"
)

plt.xlabel("Gaussian noise intensity")
plt.ylabel("Test accuracy (%)")
plt.title("Effect of Noise Augmentation on Robustness")
plt.ylim(0, 100)
plt.legend()
plt.grid()

plt.savefig("model_comparison.png", dpi=200,
            bbox_inches="tight")

plt.close()

# also compare the second model's confidence agaisnt its accuracy

plt.figure(figsize=(8, 5))

plt.plot(
    noise_levels, robust_accuracies,
    marker="o", label="Accuracy"
)

plt.plot(
    noise_levels, robust_confidences,
    marker="s", label="Mean confidence"
)

plt.xlabel("Gaussian noise intensity")
plt.ylabel("Percentage (%)")
plt.title("Noise-Trained Model: Accuracy vs Confidence")
plt.ylim(0, 100)
plt.legend()
plt.grid()

plt.savefig("robust_model_confidence.png", dpi=200)
plt.close()

# Evaluate noise-trained model on random inputs

robust_model.eval()

with torch.no_grad():

    predictions = robust_model(random_images)

    probabilities = torch.softmax(
        predictions, dim=1
    )

    confidences, predicted_labels = (
        probabilities.max(dim=1)
    )

print("Noise-trained model on random inputs")

print(
    f"Mean confidence: "
    f"{confidences.mean().item():.2%}"
)

print(
    "Predictions above 90% confidence:",
    (confidences > 0.9).sum().item()
)

for i, name in enumerate(test_data.classes):

    count = (predicted_labels == i).sum().item()

    print(f"{name}: {count}")
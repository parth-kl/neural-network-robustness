# Neural Network Robustness Under Distribution Shift

## Motivation

As an Aerospace Engineering student interested in technical AI safety, I wanted to gain practical experience with neural networks and investigate how reliably they behave outside their training distribution.

After learning the fundamentals of neural networks and gradient descent through 3Blue1Brown's Neural Networks series, I conducted this introductory experiment to explore model robustness, confidence, and the effectiveness of a potential mitigation.

## Research Questions

- How does increasing input corruption affect classification accuracy?
- Does model confidence accurately reflect deteriorating performance?
- How does a neural network behave when presented with completely meaningless inputs?
- Can noise augmentation during training mitigate these failure modes?

## Methodology

A fully connected neural network was implemented using PyTorch and trained on the Fashion-MNIST dataset, consisting of 60,000 training images and 10,000 test images across ten clothing categories.

### Model Configuration

| Parameter | Value |
|---|---|
| Architecture | 784 → 128 → 64 → 10 |
| Trainable parameters | 109,386 |
| Activation function | ReLU |
| Loss function | Cross-entropy |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Training batch size | 64 |
| Testing batch size | 256 |
| Epochs | 5 |
| Initialisation seed | 42 |
| Evaluation noise seed | 123 |

Two models were trained using the same architecture and hyperparameters:

- **Baseline model:** Trained exclusively on clean images.
- **Noise-trained model:** Trained on images corrupted by Gaussian noise, with a noise intensity randomly selected between 0 and 0.5 for each batch.

Both models were evaluated on the same corrupted test inputs and the same set of 1,000 uniformly random images.

## Experiment 1: Baseline Performance

The baseline model achieved 87.21% accuracy on the test dataset after five epochs.

Although it performed well overall, inspecting individual predictions revealed that the model could make incorrect predictions with high confidence.

One example was an image labelled as an ankle boot in the dataset, which the model classified as a sneaker with 95.98% confidence.

![Confident misclassification](confident_misclassification.png)

Interestingly, the image also resembles a high-top sneaker to me, highlighting the ambiguity of certain classifications at such a low resolution. Although the prediction differs from the dataset label, it is not necessarily unreasonable. This example highlights the importance of considering dataset labels and input ambiguity when evaluating model behaviour.

## Experiment 2: Robustness Under Gaussian Noise

Gaussian noise of increasing intensity was added to the test images, with pixel values clipped to the valid range of 0 to 1. The noise intensity (σ) represents the standard deviation of the added noise before clipping.

![Examples of Gaussian noise](noise_examples.png)

### Initial Hypotheses

Before conducting the experiment, I predicted that:

1. Classification accuracy would fall below 50% at a noise intensity of approximately 0.35–0.40.
2. Model confidence would decrease alongside accuracy.
3. The model could still produce highly confident predictions on unrecognisable inputs.

### Results

![Baseline robustness](robustness.png)

My first hypothesis was supported, with accuracy falling to 49.38% at a noise intensity of 0.35.

However, my second hypothesis was only partially correct. Although confidence initially decreased, it began increasing again under heavier noise while accuracy continued to deteriorate.

At a noise intensity of 1.0, classification accuracy fell to 12.82%, while mean confidence increased to 88.99%.

This was particularly surprising, as the model became slightly more confident than it was on clean images despite performing close to random guessing.

## Experiment 3: Completely Random Inputs

To investigate out-of-distribution behaviour further, I evaluated the baseline model on images consisting entirely of uniformly random pixel values.

![Random input classification](random_input.png)

Across 1,000 randomly generated images:

- All 1,000 were classified as Bag.
- Mean prediction confidence was 99.63%.
- 998 predictions exceeded 90% confidence.

Although the inputs contained no meaningful clothing items, the model consistently assigned them to the same category with extremely high confidence.

This supported my third hypothesis and demonstrated a limitation of relying on softmax confidence as a measure of input familiarity or prediction reliability.

## Experiment 4: Noise Augmentation as a Mitigation

A second neural network was trained using Gaussian noise augmentation to investigate whether exposure to corrupted images during training could improve robustness.

### Mitigation Hypotheses

I predicted that:

1. Accuracy on noisy images would improve slightly.
2. Accuracy on clean images would remain approximately unchanged.
3. The confidence–accuracy gap would decrease.
4. Random inputs would still receive confident predictions, but potentially across a greater variety of classes.

### Accuracy Comparison

![Model comparison](model_comparison.png)

| Noise intensity | Baseline accuracy | Noise-trained accuracy |
|---:|---:|---:|
| 0.00 | 87.21% | 86.42% |
| 0.05 | 86.34% | 86.12% |
| 0.10 | 83.98% | 85.93% |
| 0.20 | 73.14% | 84.76% |
| 0.30 | 57.15% | 82.93% |
| 0.35 | 49.38% | 81.97% |
| 0.40 | 42.51% | 81.00% |
| 0.50 | 32.21% | 77.68% |
| 0.75 | 17.69% | 67.66% |
| 1.00 | 12.82% | 56.05% |

Noise augmentation was considerably more effective than I initially expected.

At the highest tested noise intensity, accuracy improved by 43.23 percentage points, while clean-image accuracy decreased by only 0.79 percentage points.

The model also demonstrated improved robustness at noise intensities beyond those encountered during training.

### Confidence Under Distribution Shift

![Noise-trained model confidence](robust_model_confidence.png)

The noise-trained model's confidence decreased progressively as the noise intensity increased, unlike the baseline model.

At a noise intensity of 1.0:

| Metric | Baseline | Noise-trained |
|---|---:|---:|
| Accuracy | 12.82% | 56.05% |
| Mean confidence | 88.99% | 68.50% |
| Confidence–accuracy gap | 76.17 pp | 12.45 pp |

The aggregate confidence–accuracy gap decreased substantially, although this alone does not establish that the model is well calibrated.

### Random-Input Comparison

Both models were evaluated on the same 1,000 random images.

| Metric | Baseline | Noise-trained |
|---|---:|---:|
| Mean confidence | 99.63% | 77.32% |
| Predictions above 90% confidence | 998 | 351 |
| Images classified as Bag | 1,000 | 839 |
| Distinct predicted categories | 1 | 7 |

Although noise augmentation reduced unjustified confidence, it did not eliminate the underlying failure mode.

The model was still required to classify every input into one of ten categories and had not been explicitly trained to reject meaningless inputs.

## Conclusions and Personal Reflections

This was my first practical experience implementing and training a neural network.

One of the most surprising observations was how disconnected model confidence could become from actual performance. I initially expected confidence to decrease as inputs became more difficult to recognise, but the experimental results showed that this assumption was not always correct.

I was also surprised by the effectiveness of noise augmentation. A relatively simple modification to the training data substantially improved robustness while having little effect on clean-image accuracy.

However, the remaining overconfidence on random inputs demonstrated that improving one aspect of model reliability does not necessarily resolve other failure modes.

From an engineering and AI safety perspective, this experiment helped me understand why conventional performance metrics alone may be insufficient to establish reliability. It also highlighted the importance of experimentally investigating model behaviour, testing assumptions, and evaluating the limitations of proposed mitigations.

## Limitations

- Only one dataset and neural network architecture were investigated.
- Only one training run per model was conducted.
- Gaussian noise represents a limited form of distribution shift.
- The augmentation intensity was selected heuristically rather than through validation.
- Training batch ordering was not independently controlled between the two models.
- The aggregate confidence–accuracy gap is not a comprehensive calibration metric.
- Uniformly random images represent only one type of out-of-distribution input.
- The experiment does not directly address the alignment or safety of advanced AI systems.

## Potential Future Work

- Investigate the internal features responsible for confident predictions on random inputs.
- Evaluate calibration using reliability diagrams and expected calibration error.
- Investigate out-of-distribution detection and prediction rejection mechanisms.
- Evaluate robustness across additional types of input corruption.
- Repeat experiments using multiple random seeds.

## Running the Experiment

Clone the repository, install the dependencies listed in `requirements.txt` in a Python virtual environment, and run `experiment.py`.

```bash
git clone https://github.com/parth-kl/neural-network-robustness.git
cd neural-network-robustness
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python experiment.py
```

The Fashion-MNIST dataset is downloaded automatically. The script trains both models, evaluates their performance and saves the experimental plots. The results above are from a single experimental run; exact numerical results may vary across software versions and hardware.

## Resources and Acknowledgements

- [3Blue1Brown — Neural Networks series](https://www.3blue1brown.com/topics/neural-networks)
- [PyTorch — Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html)
- [Fashion-MNIST dataset by Zalando Research](https://github.com/zalandoresearch/fashion-mnist)

AI assistance was used to guide the implementation, explain unfamiliar PyTorch syntax, and support the experimental analysis and documentation. I conducted the experiments, formulated hypotheses, and examined the resulting model behaviour.

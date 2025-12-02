# Lab 2.2: Pre-Trained Power-Up

## Introduction

In Lab 2.1, you built a neural network from scratch that achieved 95-97% accuracy on MNIST after 10 epochs of training. In this lab, you'll discover the power of transfer learning by using a pre-trained model (ResNet from torchvision) that was trained on ImageNet's 1.2 million images. You'll see how leveraging pre-trained models can achieve excellent results with minimal training time—a cornerstone technique in modern deep learning.

Note: GPU is highly recommended. Consider using Google Colab if you do not have access to a GPU machine.

---

## Learning Objectives

By the end of this lab, you'll be able to:

- Understand transfer learning and why it's powerful
- Load pre-trained models from torchvision
- Adapt pre-trained models to new classification tasks
- Implement feature extraction (frozen backbone) approach
- Implement fine-tuning (unfrozen layers) approach
- Compare transfer learning with training from scratch
- Handle input dimension mismatches (grayscale to RGB, image resizing)
- Apply appropriate preprocessing for pre-trained models

---

## Getting Started 

### Prerequisites

Before beginning this lab, ensure you have:
- Completed Lab 2.1 (From Linear to Neural)
- Understanding of PyTorch basics (tensors, nn.Module, training loops)
- Familiarity with neural network architectures
- Python 3.9 or higher installed
- A code editor or Jupyter environment (local installation or Google Colab)

### Setup Instructions 

**Option 1: Local Setup**

1. Navigate to the lab directory: `cd lab2_2_pretrained_powerup`
2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch Jupyter notebook:
   ```bash
   jupyter notebook lab2_2_pretrained_powerup.ipynb
   ```

**Option 2: Google Colab**

1. Upload the `lab2_2_pretrained_powerup.ipynb` file to your Google Drive
2. Open the notebook with Google Colab
3. Run the first cell to install any additional dependencies
4. Pre-trained models and MNIST will be automatically downloaded

### Lab Structure

This lab contains the following files:
- `README.md` - This file with lab instructions and overview
- `lab2_2_pretrained_powerup.ipynb` - Main Jupyter notebook with exercises
- `requirements.txt` - Python package dependencies
- `instructor_guide.md` - Theory content for instructors (45 min module)

---

## Exercise Overview

In this lab, you will leverage transfer learning to classify MNIST digits using a pre-trained ResNet model. Starting from a model trained on ImageNet (1000 classes, color images), you'll adapt it to MNIST (10 classes, grayscale images). You'll implement both feature extraction (freezing pre-trained layers) and fine-tuning (unfreezing layers), comparing these approaches with your Lab 2.1 baseline. Your goal is to achieve >97% accuracy with minimal training epochs, demonstrating the efficiency of transfer learning.

### How to Work Through the Lab

1. **Load and preprocess MNIST** - Similar to previous labs, but with additional preprocessing for pre-trained models
2. **Load pre-trained ResNet** - Use torchvision to load a model pre-trained on ImageNet
3. **Adapt the model** - Handle grayscale-to-RGB conversion and replace the final classifier layer
4. **Feature extraction approach** - Freeze all pre-trained layers, train only the new classifier
5. **Evaluate and compare** - See how feature extraction performs vs Lab 2.1
6. **Fine-tuning approach** - Unfreeze layers and fine-tune the entire model
7. **Compare all approaches** - Feature extraction vs fine-tuning vs training from scratch
8. **Experiment** - Try different models, freezing strategies, and hyperparameters

### Tips for Success 

- **Understand the mismatch:** Pre-trained models expect RGB (3 channels) and specific sizes (224x224), but MNIST is grayscale (1 channel) and 28x28
- **Check tensor shapes:** Print shapes frequently to ensure dimensions match expectations
- **Use appropriate preprocessing:** Pre-trained models need ImageNet normalization
- **Start with feature extraction:** It's faster and often works well enough
- **Be patient with downloads:** First time loading pre-trained models will download ~50MB
- **Monitor training closely:** Transfer learning often converges very quickly (1-2 epochs)
- **Lower learning rates for fine-tuning:** Pre-trained weights are already good; don't destroy them with large updates
- **Save your models:** Transfer learning models are valuable - save them for reuse

---

## Additional Resources

- [PyTorch Transfer Learning Tutorial](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
- [torchvision Models Documentation](https://pytorch.org/vision/stable/models.html)
- [Understanding Transfer Learning](https://cs231n.github.io/transfer-learning/)
- [ImageNet Dataset](https://www.image-net.org/)
- [ResNet Paper](https://arxiv.org/abs/1512.03385) - "Deep Residual Learning for Image Recognition"
- [Fine-tuning vs Feature Extraction](https://pytorch.org/tutorials/beginner/finetuning_torchvision_models_tutorial.html)
- [Hugging Face Model Hub](https://huggingface.co/models) - Alternative source of pre-trained models

---

## What to Expect

**Expected Performance:**
- **Lab 2.1 (from scratch):** 95-97% accuracy after 10 epochs
- **Feature Extraction:** 97-98% accuracy after 2-3 epochs
- **Fine-tuning:** 98-99% accuracy after 3-5 epochs
- **Training Time:** Transfer learning is typically 2-3x faster per epoch

**Key Observations:**
- Transfer learning reaches high accuracy much faster
- Feature extraction works surprisingly well even though we freeze most parameters
- Fine-tuning squeezes out extra performance at the cost of more training time
- Even though ImageNet and MNIST are very different, transfer still helps

**Model Sizes:**
- ResNet18: ~11 million parameters
- Training only final layer (feature extraction): ~5,000 parameters
- Fine-tuning all layers: all 11 million parameters update

---

## Common Issues and Troubleshooting

**Issue: "RuntimeError: Expected 3 channels but got 1"**
- Solution: You need to convert grayscale MNIST images to 3-channel RGB
- Use: `image.repeat(1, 3, 1, 1)` or similar technique

**Issue: "Size mismatch" errors in final layer**
- Solution: Ensure you replaced the final layer with correct dimensions
- Check: `model.fc = nn.Linear(in_features, 10)` where 10 is number of MNIST classes

**Issue: Model not improving during fine-tuning**
- Solution: Check that you unfroze the layers (`param.requires_grad = True`)
- Also check learning rate - may be too low or too high

**Issue: "Downloading model weights" takes forever**
- Solution: Be patient on first run - pre-trained models are ~50MB
- Future runs will use cached models

**Issue: Out of memory errors**
- Solution: Reduce batch size, use smaller model (ResNet18 instead of ResNet50), or run on CPU

**Issue: Training is very slow**
- Solution: Ensure you're using GPU if available (`model.to(device)`)
- Feature extraction should be fast; fine-tuning will be slower

---

## Lab Workflow Summary

```
1. Load MNIST and create transforms (resize to 224x224, normalize with ImageNet stats)
   ↓
2. Convert grayscale images to RGB (repeat channels)
   ↓
3. Load pre-trained ResNet from torchvision
   ↓
4. APPROACH 1: Feature Extraction
   - Freeze all layers except final
   - Replace final layer for 10 classes
   - Train only the new layer (fast!)
   - Evaluate performance
   ↓
5. APPROACH 2: Fine-Tuning
   - Unfreeze some or all layers
   - Use lower learning rate
   - Train entire model (slower but better)
   - Evaluate performance
   ↓
6. Compare all three approaches:
   - Lab 2.1 (from scratch): ~95-97%
   - Feature extraction: ~97-98%
   - Fine-tuning: ~98-99%
   ↓
7. Experiment with different models and strategies
```

---

## Key Concepts

### Transfer Learning
Reusing a model trained on one task to help solve a different but related task. Like a pianist learning violin - they transfer musical knowledge.

### Feature Extraction
Using pre-trained layers as fixed feature extractors. Freeze all layers, train only the new final layer.

### Fine-Tuning
Updating pre-trained weights during training. Unfreeze layers and continue training with a lower learning rate.

### Pre-trained Models
Models trained on large datasets (like ImageNet) that have learned useful features. Available through torchvision, Hugging Face, etc.

### Freezing Layers
Setting `requires_grad=False` on parameters prevents them from updating during backpropagation.

### Domain Adaptation
Adapting a model from one domain (ImageNet objects) to another (MNIST digits) through architecture modifications and training.

---

## Comparison with Previous Labs

| Aspect | Lab 2.1 (From Scratch) | Lab 2.2 (Transfer Learning) |
|--------|------------------------|----------------------------|
| **Accuracy** | 95-97% | 97-99% |
| **Training Time** | 10 epochs | 2-5 epochs |
| **Parameters Trained** | All (~100K) | Feature extraction: ~5K, Fine-tuning: ~11M |
| **Initial Weights** | Random | Pre-trained on ImageNet |
| **Convergence Speed** | Moderate | Very fast |
| **Data Efficiency** | Needs more data | Works with less data |
| **Approach** | Train everything | Reuse + adapt |

---

Good luck, and enjoy experiencing the power of transfer learning! 🚀

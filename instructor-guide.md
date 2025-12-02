# **Module Name: Transfer Learning and Pre-Trained Models**

**Module Time:** 45 minutes

---

**What This Module is About:**  
This module introduces transfer learning and pre-trained models, showing students how to leverage models trained on large datasets to achieve better performance with less training time and data, a cornerstone technique in modern deep learning practice.

**Core Objectives:**  
- Understand the concept of transfer learning and why it's powerful
- Learn about pre-trained models from torchvision and Hugging Face
- Distinguish between feature extraction and fine-tuning approaches
- Apply transfer learning to MNIST using pre-trained models
- Compare transfer learning results with training from scratch

**Must-Hit Topics:**  
- What is transfer learning and why it matters
- Pre-trained models as feature extractors vs fine-tuning
- torchvision model zoo (ResNet, VGG, etc.)
- Hugging Face transformers and model hub
- How to adapt pre-trained models to new tasks
- When to use transfer learning vs training from scratch
- Freezing vs unfreezing layers

---

## 1. **What is Transfer Learning?**
**(Time: ~8 minutes)**

-   **Purpose:** Establish the fundamental concept of transfer learning and motivate why it's one of the most important techniques in modern deep learning.

-   **Talking Points:**
    -   **The core idea:** Transfer learning means using knowledge learned from one task to help solve a different but related task. Like a pianist learning violin - they don't start from zero; they transfer knowledge about music, reading notes, rhythm, etc.
    -   **In deep learning:** Take a model trained on a large dataset (e.g., ImageNet with 1.2M images, 1000 classes) and reuse it for your specific task (e.g., MNIST digits). The model has already learned useful features like edges, shapes, textures.
    -   **Why it's powerful:**
        -   **Less data needed:** Pre-trained models work well even with small datasets because they've already learned general features
        -   **Faster training:** Start from good initial weights instead of random initialization
        -   **Better performance:** Often achieves higher accuracy than training from scratch, especially with limited data
        -   **Industry standard:** Most real-world applications use transfer learning, not training from scratch
    -   **The paradigm shift:** In the past (pre-2012), everyone trained from scratch. Now, the default is to start with a pre-trained model. Training from scratch is only for very specialized domains or when you have massive custom datasets.
    -   **Analogy:** "It's like building a house - you don't make bricks from clay; you buy pre-made bricks and focus on assembling them effectively."

-   **Teaching Tips:**
    -   Use relatable analogies: learning to drive a car helps you learn to drive a truck (transfer across similar domains)
    -   Show a timeline: "ImageNet competition 2012 → AlexNet → explosion of pre-trained models → now everyone uses them"
    -   Address common misconception: "But ImageNet is color images of objects, and MNIST is grayscale digits!" - Even cross-domain transfer often works because low-level features (edges, shapes) are universal
    -   Preview the lab: "You'll take a model trained on ImageNet and adapt it to recognize MNIST digits, comparing it to your Lab 2.1 model trained from scratch"

---

## 2. **Pre-Trained Model Sources: torchvision and Hugging Face**
**(Time: ~10 minutes)**

-   **Purpose:** Introduce students to the two main sources of pre-trained models they'll use: torchvision for computer vision and Hugging Face for transformers and more.

-   **Talking Points:**
    -   **torchvision model zoo:**
        -   Built into PyTorch ecosystem: `from torchvision import models`
        -   Classic CNN architectures: ResNet, VGG, AlexNet, DenseNet, MobileNet, etc.
        -   All pre-trained on ImageNet (1.2M images, 1000 classes)
        -   Easy to use: `model = models.resnet18(pretrained=True)` or `model = models.resnet18(weights='IMAGENET1K_V1')`
        -   Best for: Computer vision tasks (image classification, object detection, segmentation)
        -   In the lab: Students will use a ResNet or similar model for MNIST
    -   **Hugging Face Hub:**
        -   Massive repository: 100,000+ pre-trained models
        -   Originally focused on NLP (BERT, GPT, T5) but now includes vision models (ViT - Vision Transformer)
        -   Easy API: `from transformers import AutoModel, AutoImageProcessor`
        -   Community-driven: Anyone can upload models
        -   Best for: Both NLP and vision, especially transformers
        -   In the lab: Students will see how to use Hugging Face models as an alternative
    -   **Choosing between them:**
        -   torchvision: Simpler, integrated with PyTorch, good for standard CNNs
        -   Hugging Face: More variety, cutting-edge models, great for transformers
        -   Both are valid; pick based on task and preference
    -   **Model cards:** Both platforms provide documentation about how models were trained, their performance, and intended use cases

-   **Teaching Tips:**
    -   Show the torchvision models page: https://pytorch.org/vision/stable/models.html
    -   Show Hugging Face model hub: https://huggingface.co/models
    -   Live demo: Pull up both websites and show how to browse models
    -   Emphasize ease: "In just 2-3 lines of code, you can load a model that took weeks to train on expensive GPUs"
    -   Address versions: "Always check which version/weights you're using - models get updated with better training"
    -   Preview: "In the lab, you'll use torchvision's ResNet, which is a classic architecture that works really well"

---

## 3. **Two Approaches: Feature Extraction vs Fine-Tuning**
**(Time: ~10 minutes)**

-   **Purpose:** Teach students the two main strategies for using pre-trained models and when to use each.

-   **Talking Points:**
    -   **Approach 1: Feature Extraction (Frozen backbone)**
        -   **What:** Freeze all pre-trained layers, only train a new final layer (classifier head)
        -   **How:** Set `requires_grad=False` for all pre-trained parameters, replace final layer with new one
        -   **When to use:** Small dataset, task similar to pre-training task, limited compute
        -   **Pros:** Very fast to train, less risk of overfitting, works with small data
        -   **Cons:** Can't adapt the features to your specific task
        -   **Example:** Use ResNet features as-is, just train a new classifier on top
    -   **Approach 2: Fine-Tuning (Unfrozen or partially frozen)**
        -   **What:** Allow some or all pre-trained layers to update during training
        -   **How:** Set `requires_grad=True`, usually with lower learning rate for pre-trained layers
        -   **When to use:** More data available, task differs from pre-training, need best performance
        -   **Pros:** Can adapt features to your specific task, often achieves best performance
        -   **Cons:** Slower, needs more data, risk of overfitting or "catastrophic forgetting"
        -   **Example:** Update all ResNet layers (or just the last few) while training on your data
    -   **Hybrid approach:** Common practice is to freeze early layers (low-level features like edges) and fine-tune later layers (high-level features)
    -   **Learning rates:** When fine-tuning, use a smaller learning rate for pre-trained layers than for new layers (discriminative learning rates)
    -   **The decision tree:**
        -   Small data (<1000 images) → Feature extraction
        -   Medium data (1000-10000) → Fine-tune last few layers
        -   Large data (>10000) → Fine-tune entire model
        -   Very different task → More aggressive fine-tuning

-   **Teaching Tips:**
    -   Draw a diagram: Show a neural network with early layers frozen (in blue) and later layers unfrozen (in red)
    -   Use the analogy: "Feature extraction is like using a calculator - you don't modify how it works, just use its functions. Fine-tuning is like adjusting the calculator's settings to better suit your needs"
    -   Code snippet on board: Show `for param in model.parameters(): param.requires_grad = False`
    -   Address common confusion: "Freezing means the weights won't update during backpropagation"
    -   Real-world insight: "In industry, we often start with feature extraction for quick iteration, then fine-tune if we need more performance"
    -   Preview lab: "You'll try both approaches and compare the results - you'll see fine-tuning usually wins if you have enough data"

---

## 4. **Adapting Pre-Trained Models to New Tasks**
**(Time: ~10 minutes)**

-   **Purpose:** Show students the practical mechanics of modifying pre-trained models for their specific classification task.

-   **Talking Points:**
    -   **The mismatch problem:** Pre-trained models expect certain input dimensions and output certain number of classes. ResNet expects 3-channel (RGB) images and outputs 1000 classes (ImageNet). MNIST is 1-channel (grayscale) and 10 classes.
    -   **Step 1: Handling input dimensions**
        -   **Option A:** Convert grayscale to RGB by repeating channels: `image.repeat(1, 3, 1, 1)`
        -   **Option B:** Modify the first convolutional layer to accept 1 channel (more complex)
        -   For MNIST: We'll use Option A (simple and works well)
    -   **Step 2: Replacing the classifier head**
        -   Identify the final layer: In ResNet, it's `model.fc` (fully connected layer)
        -   Check its input features: `in_features = model.fc.in_features` (usually 512 or 2048)
        -   Replace with new layer: `model.fc = nn.Linear(in_features, num_classes)` where `num_classes=10` for MNIST
        -   This new layer is randomly initialized and will be trained
    -   **Step 3: Image preprocessing**
        -   Pre-trained models expect specific preprocessing (normalization with ImageNet mean/std)
        -   Use transforms from torchvision: `transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`
        -   Also need to resize MNIST (28x28) to model's expected size (224x224 for most models)
    -   **Step 4: Training strategy**
        -   Decide: feature extraction or fine-tuning
        -   Set up optimizer accordingly (only new layers if freezing, all layers if fine-tuning)
        -   Use appropriate learning rates
    -   **Complete pipeline:**
        1. Load pre-trained model
        2. Modify input handling (repeat channels)
        3. Replace final layer
        4. Freeze/unfreeze layers as needed
        5. Set up data preprocessing
        6. Train!

-   **Teaching Tips:**
    -   Show the code structure on board:
        ```python
        model = models.resnet18(pretrained=True)
        # Freeze layers
        for param in model.parameters():
            param.requires_grad = False
        # Replace final layer
        model.fc = nn.Linear(model.fc.in_features, 10)
        ```
    -   Walk through a model architecture: "Let's look at what's inside ResNet - many conv layers, then a final `fc` layer"
    -   Address why resize: "Models learn spatial relationships at specific scales; training on 224x224 means they expect that size"
    -   Common mistake: "Forgetting to replace the final layer means you're classifying into 1000 ImageNet classes, not your 10 classes!"
    -   Interactive: "What happens if you forget to freeze layers but only provide gradients for new layer?" (Ans: Pre-trained layers won't update, wasting the pre-trained knowledge)
    -   Preview: "In the lab, you'll do all these steps yourself - it might seem complex but you'll see it's just a few lines of code"

---

## 5. **When to Use Transfer Learning vs Training From Scratch**
**(Time: ~5 minutes)**

-   **Purpose:** Help students develop intuition for when transfer learning is appropriate and when it might not be the best choice.

-   **Talking Points:**
    -   **Use transfer learning when:**
        -   You have limited data (almost always the case in real projects)
        -   Your task is similar to the pre-training task (e.g., classifying objects after ImageNet pre-training)
        -   You want faster results (start with good weights, not random)
        -   You're constrained on compute resources
        -   Industry standard: "When in doubt, use transfer learning"
    -   **Consider training from scratch when:**
        -   You have a massive dataset (millions of examples)
        -   Your task is very different from any available pre-trained model (e.g., medical imaging, satellite images, specialized domains)
        -   You have specific constraints (tiny model for mobile, custom architecture)
        -   You're doing research and need to understand the full training process
    -   **For MNIST specifically:**
        -   MNIST is actually "too easy" - even training from scratch works well
        -   But it's perfect for learning transfer learning concepts
        -   In the lab, you'll see transfer learning works but may not dramatically outperform training from scratch (because MNIST is simple)
        -   Real-world advantage is clearer with harder datasets (CIFAR-10, custom datasets)
    -   **The modern workflow:**
        1. Start with pre-trained model (transfer learning)
        2. Try feature extraction first (fast baseline)
        3. If not satisfied, try fine-tuning
        4. Only train from scratch if none of the above work
    -   **Cost consideration:** Training ResNet on ImageNet costs thousands of dollars in GPU time. Using a pre-trained version is free. This democratizes deep learning!

-   **Teaching Tips:**
    -   Show a decision flowchart: Dataset size and task similarity → recommendation
    -   Real example: "Google's medical imaging models are fine-tuned from ImageNet even though medical images look very different - transfer still helps!"
    -   Honesty about MNIST: "MNIST is so simple that training from scratch achieves 99%+ accuracy anyway. Transfer learning's real power shows on harder problems"
    -   Industry insight: "Almost every company I've worked with uses transfer learning. Training from scratch is rare and expensive"
    -   Preview results: "In the lab, you might see transfer learning reach high accuracy in just 1-2 epochs, while Lab 2.1 needed 10 epochs"

---

## **Wrap-Up Reflection**
**(Time: ~2 minutes)**

-   **Key Takeaways:**

    -   Transfer learning leverages models pre-trained on large datasets to achieve better performance with less data and training time, making it the default approach in modern deep learning rather than training from scratch.
    -   There are two main approaches—feature extraction (freezing pre-trained layers and only training a new classifier) for small datasets or quick experiments, and fine-tuning (updating pre-trained layers) for better performance when you have sufficient data.
    -   Adapting pre-trained models to new tasks requires handling input/output dimension mismatches (converting grayscale to RGB, resizing images, replacing the final classification layer) and applying appropriate preprocessing transforms (ImageNet normalization).

-   **Next Steps:** You'll now move to the lab where you'll apply transfer learning to MNIST using a pre-trained ResNet model from torchvision, experiencing firsthand how to load a pre-trained model, adapt it to your task, and compare both feature extraction and fine-tuning approaches against your Lab 2.1 model trained from scratch.

---

## **Additional Instructor Notes**

### Common Student Questions & Answers:

**Q: "If pre-trained models are so good, why do we ever train from scratch?"**  
A: Transfer learning is powerful but not magic. For highly specialized domains (medical imaging, satellite data) or when you need state-of-the-art performance and have massive data, training from scratch can work better. Also, research requires understanding the full process.

**Q: "Why does ImageNet pre-training help with MNIST? They look so different!"**  
A: Early layers learn universal features (edges, corners, shapes) that transfer across domains. Even though ImageNet has color photos and MNIST has grayscale digits, basic visual features are shared.

**Q: "What if I freeze layers and fine-tune later - do I lose the frozen training?"**  
A: No! You can freeze, train, then unfreeze and continue training. This is common: get a quick baseline with feature extraction, then fine-tune if needed.

**Q: "How do I know which layers to freeze and which to fine-tune?"**  
A: Rule of thumb: early layers (close to input) learn generic features, freeze them. Later layers learn task-specific features, fine-tune them. With small data, freeze more. With large data, fine-tune more.

### Demo Ideas:

1. **Live model loading:** Show loading a ResNet model and printing its architecture: `print(model)`
2. **Parameter counting:** Show the difference: "This model has 11 million parameters, but we're only training 5,130 (the final layer)!"
3. **Feature visualization:** If time, show what early vs late layers "see" using techniques like Grad-CAM

### Accessibility Notes:

- Provide code templates for students who need more scaffolding
- Offer visual diagrams of frozen vs unfrozen layers
- Consider creating a cheat sheet: "Transfer Learning Decision Guide"

### Timing Flexibility:

- If short on time: Condense Section 5 to 3 minutes
- If extra time: Add a brief discussion of other pre-training datasets beyond ImageNet (COCO, OpenImages, etc.)
- The lab provides hands-on practice, so conceptual understanding is the priority

### Pre-Lab Checklist:

Before students start Lab 2.2, ensure they:
- [ ] Completed Lab 2.1 (neural networks with PyTorch)
- [ ] Understand basic PyTorch (tensors, models, training loops)
- [ ] Have torchvision installed (`pip install torchvision`)
- [ ] Understand that transfer learning reuses pre-trained models
- [ ] Know the difference between freezing and fine-tuning

### Key Transitions to Lab:

"In Lab 2.1, you trained a simple neural network from scratch and achieved 95-97% accuracy. Today, you'll use a model that was trained on 1.2 million images—ResNet from torchvision. You'll see how to adapt it to MNIST and compare feature extraction vs fine-tuning. The exciting part? You'll likely see excellent results in just 1-2 epochs instead of 10. Let's experience the power of transfer learning!"

### Important Reminders:

- **torchvision versions:** Model loading syntax changed in recent versions. Use `weights='IMAGENET1K_V1'` (new) instead of `pretrained=True` (deprecated but still works)
- **MNIST adaptations:** Converting 1-channel to 3-channel is a common technique, not a hack
- **Learning rates:** Emphasize using lower learning rates for fine-tuning to avoid destroying pre-trained weights
- **Expectations:** Set realistic expectations—MNIST is so easy that transfer learning may not show dramatic improvements, but the techniques apply powerfully to harder problems

### Extension Topics (if students finish early):

- Try different pre-trained models (VGG, DenseNet, MobileNet)
- Experiment with different numbers of frozen layers
- Implement discriminative learning rates (different LR for different layers)
- Use data augmentation to further improve performance
- Try other datasets (Fashion-MNIST, CIFAR-10)

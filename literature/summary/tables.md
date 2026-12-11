# Frequency tables (image-domain papers only; counts = number of papers)
Automatic detection (keyword rules) on the experiment sections plus hand annotations. Treat counts as indicative, not exact.

## A_attack_on_explanation (33 papers with full text)
**models**: ResNet (15), VGG (13), Inception (5), DenseNet (5), VGG-16 (3), ViT (3), MobileNet (3), SqueezeNet (2), VGG19-BN (2), transfer to ResNet, DenseNet (2), DeiT (2), AlexNet (2), Swin (2), small CNN (1)
**datasets**: ImageNet (22), CIFAR-10 (17), MNIST (6), GTSRB (3), CIFAR-100 (3), Pascal VOC (2), CUB-200 (2), COMPAS (2), 200 rose images (1), chest X-ray (1), ImageNet-derived OOD images (1), ISIC (1), Tiny ImageNet (1), COCO 2017 (1)
**xai_methods**: Grad-CAM (17), LRP (10), CAM (6), Gradient/Saliency (6), DeepLIFT (5), Integrated Gradients (5), gradient (5), SHAP (5), LIME (4), Gradient (3), Guided Backprop (3), SmoothGrad (3), Gradient x Input (2), TCAV (2)
**metrics**: SSIM (5), Fidelity/AOPC (5), MSE (4), IoU (4), IoU/Jaccard (3), Spearman rank correlation (2), classification accuracy / success rate (2), Grad-CAM-based checks (2), MSE/L2/L1 dist (2), Spearman (2), EMD/Wasserstein (2), top-k intersection (1), centre-of-mass shift (1), Pearson correlation coefficient (1)
**attacks_used**: Model manipulation (8), PGD (7), Data poisoning (7), FGSM (7), C&W (6), Backdoor (6), UAP (3), DeepFool (3), Boundary/black-box (3), PGD-style optimisation (2), adversarial patch (Brown et al.) vs. their interpretation-fooling patch (2), Adversarial patch (2), Genetic/evolution (2), random sign perturbation (1)
**defence_studied**: Adversarial training (12), Regularization (11), Input preprocessing (4), Detection (4), SmoothGrad/smoothing (3), Random resize/pad (3), smoothing of the geometry suggested (1), beta-smoothing (softplus) of ReLU networks (1), detection/ adversarial training discussed (1), denoising / purification checks (1), detection / hardening (1), softplus / smoothing based defence (1), input preprocessing (1), adversarial training (1)

## B_defence_of_explanation (45 papers with full text)
**models**: ResNet (29), VGG (14), CNN (7), ViT (5), EfficientNet (4), DenseNet (3), DeiT (3), LeNet (3), Swin (2), ResNet-50 (2), AlexNet (2), VGG-16 (1), MLP (1), Inception (1)
**datasets**: CIFAR-10 (25), ImageNet (24), MNIST (21), Fashion-MNIST (11), GTSRB (4), COMPAS (3), COCO (3), CIFAR-100 (3), Tiny ImageNet (3), SVHN (2), Flower (2), MedMNIST (2), ImageNette (2), ChestX-ray (2)
**xai_methods**: SmoothGrad (25), gradient (18), Integrated Gradients (17), Grad-CAM (15), LRP (12), Gradient/Saliency (12), LIME (9), SHAP (8), IG (7), DeepLIFT (7), Guided Backprop (6), Grad-CAM++ (6), RISE (6), Occlusion (3)
**metrics**: Spearman (10), Stability/Lipschitz (10), Kendall (8), top-k (7), SSIM (7), top-k intersection (6), Randomization test (5), Fidelity/AOPC (5), Top-k intersection/overlap (5), deletion/insertion (4), cosine (4), MSE/L2/L1 dist (3), Pearson (3), KL/JS divergence (2)
**attacks_used**: PGD (23), FGSM (11), Noise (11), Model manipulation (8), C&W (4), Data poisoning (3), Boundary/black-box (3), AutoAttack (2), Top-k/mass-center (2), MI-FGSM (2), JSMA (1), top-k attack (Ghorbani) via PGD (1), UAP (1), DI/TI/SI (1)
**defence_studied**: Regularization (11), SmoothGrad/smoothing (11), Certified (8), Adversarial training (8), Softplus/β-smoothing (3), Purification/denoising (2), input-gradient regularisation (1), adversarial training makes explanations concise (1), beta-smoothing / curvature regularisation (1), adversarial training with interpretation discrepancy regulariser (1), verified perturbation analysis (1), smoothed geometry (1), SmoothGrad (1), certified robust interpretation (1)

## C_evaluation_robustness_metrics (50 papers with full text)
**models**: ResNet (30), VGG (16), DenseNet (6), AlexNet (5), MobileNet (5), Inception/GoogLeNet (3), BERT (3), ViT (3), Inception v3 (2), ResNet-50 (2), CNNs (2), CNN (2), Inception (2), Swin (2)
**datasets**: ImageNet (35), MNIST (18), CIFAR-10 (18), COCO (7), Pascal VOC (6), Fashion-MNIST (5), IMDB (3), CIFAR-100 (3), PASCAL VOC (2), Food-101 (2), SVHN (2), CelebA (2), CUB-200 (2), COMPAS (2)
**xai_methods**: Grad-CAM (24), Gradient/Saliency (20), SmoothGrad (18), LIME (18), Integrated Gradients (14), DeepLIFT (14), SHAP (13), LRP (12), Guided Backprop (11), RISE (9), Occlusion (9), IG (9), gradient (9), Deconvnet (6)
**metrics**: Randomization test (16), Spearman (10), Pearson (9), Fidelity/AOPC (8), SSIM (4), IoU (4), Kendall (4), Deletion/Insertion (4), pointing game (3), ROAR/ROAD (3), Pointing game (3), IoU/Jaccard (3), Sensitivity-n (2), ROAR (2)
**attacks_used**: Noise (12), PGD (11), FGSM (6), Boundary/black-box (4), One-pixel (4), C&W (4), BIM (3), Model manipulation (2), Data poisoning (2), Backdoor (2), patch (2), label randomisation (1), cascading parameter randomisation (1), black-box (1)
**defence_studied**: SmoothGrad/smoothing (25), Regularization (12), Adversarial training (8), Input preprocessing (7), Purification/denoising (4), Softplus/β-smoothing (4), Detection (4), Certified (3), robust training (1), adversarial training (1), adversarially trained models compared (1), adversarially trained models (1), robust training compared (1)

## Image counts stated by papers (hand-verified rows)

| paper | year | n_images |
|---|---|---|
| Adversarial Patch | 2017 | 400 randomly chosen test images per point |
| Square Attack: A Query-Efficient Black-Box Adversarial Attack via Rand | 2020 | 1,000 ImageNet validation images |
| Interpretation of Neural Networks Is Fragile | 2019 | 512 correctly classified ImageNet images (attack comparison); 200 images (other experiment |
| Mitigating Adversarial Effects Through Randomization | 2017 | 5,000 ImageNet validation images (500 for ensemble-pattern attack) |
| Towards better understanding of gradient-based attribution methods for | 2018 | 1,000 ImageNet-compatible test images |
| Explanations can be manipulated and geometry is to blame | 2019 | not verified |
| LaVAN: Localized and Visible Adversarial Noise | 2018 | 100-image test set |
| Fooling Neural Network Interpretations via Adversarial Model Manipulat | 2019 | 10,000 randomly selected ImageNet validation images (FSR) |
| Patch-Wise Attack for Fooling Deep Neural Network | 2020 | 1,000 |
| Concise Explanations of Neural Networks using Adversarial Training | 2020 | 50,000 train / 10,000 test |
| Fooling Network Interpretation in Image Classification | 2019 | 50,000 ImageNet validation images |
| Transferable Adversarial Attack based on Integrated Gradients | 2022 | 1,000 |
| Don't Lie to Me! Robust and Efficient Explainability with Verified Per | 2023 | 500 per score |
| Smoothed Geometry for Robust Attribution | 2020 | 500 (CIFAR-10, Flower); 1,000 (ImageNet) |
| Evaluating feature attribution methods in the image domain | 2024 | 256 correctly classified samples per dataset |
| Robust Models Are More Interpretable Because Attributions Look Normal | 2022 | 1,500 correctly classified ImageNet images; 5,000 CIFAR-10 |
| How to Manipulate CNNs to Make Them Lie: the GradCAM Case | 2019 | 50,000 ImageNet validation images |
| Aggregating explanation methods for stable and robust explainability | 2019 | 1,000 test samples |
| Debiased-CAM to mitigate image perturbations with faithful visual expl | 2022 | 13,395 images (ImageNette) |
| Making Corgis Important for Honeycomb Classification: Adversarial Atta | 2023 | random sets of 40 concept images |
| Foiling Explanations in Deep Neural Networks | 2023 | 100 random image pairs |
| Building Reliable Explanations of Unreliable Neural Networks: Locally  | 2021 | 4,000 ImageNet images; 400 images per class set |
| Towards More Robust Interpretation via Local Gradient Alignment | 2023 | 1.3K train / 50 per strength (as read) |
| Attribution-driven Causal Analysis for Detection of Adversarial Exampl | 2019 | 1,000 ImageNet images |
| How explainable are adversarially-robust CNNs? | 2022 | 2,000 ImageNet images x 9 methods per CNN |
| Pixel-level Certified Explanations via Randomized Smoothing | 2025 | 100 randomly selected validation images |
| Birds look like cars: adversarial analysis of intrinsically interpreta | 2025 | 2,044 OOD images (as read) |
| Unveiling the Anatomy of Adversarial Attacks: Concept-Based XAI Dissec | 2024 | 50 images per selected class |
| Interpretation of Neural Networks is Susceptible to Universal Adversar | 2023 | 1,000 images from 200 ImageNet classes (500 per class as read) |
| Feature Attribution Stability Suite: How Stable Are Post-Hoc Attributi | 2026 | up to 70,000 images across 3 benchmarks; 240 evaluation settings |
| Towards Hiding Adversarial Examples from Network Interpretation | 2018 | 50,000 ImageNet validation images |
| Microbial Genetic Algorithm-based Black-box Attack against Interpretab | 2023 | 1,000 images per dataset |
| Improving Adversarial Robustness of Attribution via Implicit Regulariz | 2026 | 500 samples (Imagenette) |
| SpaNN: Detecting Multiple Adversarial Patches on CNNs by Spanning Sali | 2025 | 250 images (VOC, CIFAR-10); 100 (INRIA) |
| Interpretable Deep Learning under Fire | 2020 | 1,000 correctly classified ImageNet images |
| From Flexibility to Manipulation: The Slippery Slope of XAI Evaluation | 2024 | 100 ImageNet samples; 500 PneumoniaMNIST |
| Attribution for Enhanced Explanation with Transferable Adversarial eXp | 2024 | 1,000 samples |

## Design flags (hand-annotated rows)
- compares_attacks: {'yes': 15, 'partial': 9, 'no': 5}
- compares_xai: {'yes': 36, 'no': 4, 'partial': 1}
- benchmark_style: {'yes': 11, 'partial': 11, 'no': 8}
- empirical: {'yes': 93, 'partial': 1}
- theory: {'partial': 4, 'yes': 21, 'no': 7}

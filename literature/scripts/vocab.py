"""Controlled vocabularies (regex -> canonical name) used to detect what each paper actually uses."""
import re
V = {
"models": {
 "VGG": r"\bvgg[- ]?(?:11|13|16|19)?\b", "ResNet": r"\bres-?net[- ]?(?:18|34|50|101|152|v2)?\b|\bwide ?res-?net\b|\bresnext\b", "DenseNet": r"\bdense-?net[- ]?(?:121|169|201)?\b",
 "Inception/GoogLeNet": r"\binception(?:[- ]?v[1-4]|net)?\b|\bgooglenet\b", "SqueezeNet": r"\bsqueeze-?net\b", "AlexNet": r"\balex-?net\b", "MobileNet": r"\bmobile-?net(?:[- ]?v[1-3])?\b",
 "EfficientNet": r"\befficient-?net(?:[- ]?b[0-7])?\b", "ViT": r"\bvit(?:-[bls]/?\d+)?\b|\bvision transformers?\b", "DeiT": r"\bdeit\b", "Swin": r"\bswin\b", "ConvNeXt": r"\bconvnext\b",
 "LeNet": r"\blenet\b", "BERT": r"\bbert\b|\broberta\b|\bdistilbert\b",
},
"datasets": {
 "ImageNet": r"\bimagenet(?:-1k|-100)?\b|\bilsvrc\b", "CIFAR-10": r"\bcifar-?10\b", "CIFAR-100": r"\bcifar-?100\b", "MNIST": r"(?<!fashion-)(?<!fashion )\bmnist\b", "Fashion-MNIST": r"\bfashion-?mnist\b",
 "SVHN": r"\bsvhn\b", "COCO": r"\bms-?coco\b|\bcoco\b", "Pascal VOC": r"\bpascal voc\b|\bvoc ?20(?:07|12)\b", "CUB-200": r"\bcub-?200\b|\bcub\b", "GTSRB": r"\bgtsrb\b", "CelebA": r"\bceleb-?a\b",
 "Tiny ImageNet": r"\btiny[- ]?imagenet\b", "Flower-17/102": r"\bflowers?-?(?:17|102)\b|oxford flowers?", "Cityscapes": r"\bcityscapes\b", "ChestX-ray": r"\bchest ?x-?ray\b", "MedMNIST": r"\bmedmnist\b", "ISIC": r"\bisic\b",
 "IMDB": r"\bimdb\b", "COMPAS": r"\bcompas\b", "Adult": r"\badult (?:income|census)\b|\badult dataset\b",
},
"attacks": {
 "FGSM": r"\bfgsm\b|fast gradient sign", "BIM/I-FGSM": r"\bbim\b|\bi-fgsm\b|iterative fgsm|basic iterative", "PGD": r"\bpgd\b|projected gradient descent", "C&W": r"\bc&w\b|carlini[- ]?(?:and|&)?[- ]?wagner|\bcw attack",
 "DeepFool": r"\bdeepfool\b", "JSMA": r"\bjsma\b|jacobian-based saliency", "AutoAttack": r"\bauto-?attack\b|\bapgd\b", "Square": r"\bsquare attack\b", "FAB": r"\bfab attack\b|fast adaptive boundary",
 "MI-FGSM": r"\bmi-?fgsm\b|momentum iterative", "DI/TI/SI": r"\bdi-?fgsm\b|\bti-?fgsm\b|\bsi-?nes\b|diverse input", "PI-FGSM/patch-wise": r"\bpi-?fgsm\b|patch-?wise attack", "Adversarial patch": r"adversarial patch|\bpatch attack",
 "UAP": r"universal adversarial perturbation|\buap\b", "One-pixel": r"one[- ]pixel", "Boundary/black-box": r"boundary attack|\bzoo\b|\bspsa\b|hopskipjump|query-?efficient", "Genetic/evolution": r"genetic algorithm|evolution strateg",
 "Top-k/mass-center (Ghorbani)": r"top-?k attack|mass-?center attack|targeted attack on interpretation|center of mass", "Model manipulation": r"model manipulation|fine-?tun\w+ (?:to|the) (?:fool|manipulat)",
 "Backdoor": r"\bbackdoor", "Data poisoning": r"\bpoison", "Noise (random)": r"random noise|gaussian noise",
},
"xai_methods": {
 "Grad-CAM": r"\bgrad-?cam\b(?!\+)", "Grad-CAM++": r"grad-?cam\+\+", "CAM": r"\bclass activation map", "Score-CAM": r"\bscore-?cam\b", "LayerCAM/EigenCAM": r"\blayer-?cam\b|\beigen-?cam\b",
 "Gradient/Saliency (generic)": r"simple gradient|vanilla gradient|saliency map|\bsaliency\b", "Gradient×Input": r"gradient ?[×x*] ?input|\bgrad ?[×x*] ?input", "Integrated Gradients": r"integrated gradients|\big\b", "SmoothGrad": r"\bsmooth-?grad\b",
 "DeepLIFT": r"\bdeeplift\b", "LRP": r"\blrp\b|layer-?wise relevance", "Guided Backprop": r"guided back-?prop|\bgbp\b", "Deconvnet": r"deconv", "Occlusion": r"\bocclusion\b", "RISE": r"\brise\b",
 "LIME": r"\blime\b", "SHAP": r"\bshap\b|shapley", "Anchors": r"\banchors\b", "TCAV": r"\btcav\b", "Attention rollout/Chefer": r"attention rollout|attention flow|chefer|transformer attribution", "XRAI": r"\bxrai\b",
 "Counterfactual": r"counterfactual explanation",
},
"metrics": {
 "SSIM": r"\bssim\b|structural similarity", "Pearson": r"pearson", "Spearman": r"spearman", "Kendall": r"kendall", "Top-k intersection/overlap": r"top-?k (?:intersection|overlap|pixels)|k-?intersection",
 "IoU/Jaccard": r"\biou\b|intersection[- ]over[- ]union|jaccard", "MSE/L2/L1 dist": r"\bmse\b|mean squared error|\bl1 (?:distance|norm)\b", "Cosine similarity": r"cosine (?:similarity|distance)", "Center of mass": r"center[- ]of[- ]mass|centre[- ]of[- ]mass|mass[- ]center",
 "Pointing game": r"pointing game", "Deletion/Insertion": r"deletion (?:auc|score|metric|curve)|insertion (?:auc|score|metric|curve)|\bdeletion\b.*\binsertion\b", "Infidelity": r"infidelity", "Sensitivity (max)": r"max-?sensitivity|avg-?sensitivity|explanation sensitivity",
 "Faithfulness correlation": r"faithfulness (?:correlation|estimate)", "Sensitivity-n": r"sensitivity-?n", "ROAR/ROAD": r"\broar\b|\broad\b|remove and retrain", "Localisation (mass/rank/bbox)": r"relevance (?:mass|rank) accuracy|localisation|localization (?:error|accuracy|metric)|energy[- ]based pointing",
 "EMD/Wasserstein": r"earth mover|wasserstein|\bemd\b", "KL/JS divergence": r"kl[- ]divergence|kullback|jensen", "Entropy/Gini/complexity": r"\bgini\b|explanation complexity|sparseness", "Randomization test": r"randomi[sz]ation test|parameter randomi[sz]ation|sanity check",
 "Fidelity/AOPC": r"\baopc\b|area over the (?:morf|perturbation)|\bfidelity\b", "Stability/Lipschitz": r"lipschitz|local stability|explanation stability",
},
"defences": {
 "Adversarial training": r"adversarial(?:ly)? train", "Regularization": r"regulari[sz]", "Softplus/β-smoothing": r"softplus|β-?smoothing|beta smoothing", "Aggregation/ensemble": r"aggregat\w+ (?:of )?(?:multiple |different )?explanation|ensemble of explanation",
 "SmoothGrad/smoothing": r"\bsmooth-?grad\b|randomi[sz]ed smoothing", "Certified": r"certif", "Detection": r"detect\w* adversarial|adversarial detection", "Input preprocessing (JPEG/blur/etc.)": r"\bjpeg\b|bit[- ]depth|median filter|gaussian (?:blur|filter)|input transformation|total variance",
 "Purification/denoising": r"purif|denois", "Random resize/pad": r"random resiz",
},
"thresholds": {"nimg": r"(\d[\d,\.]*\s?[kK]?)\s+(?:randomly\s+|test\s+|validation\s+|val\s+|sampled\s+|selected\s+|chosen\s+|correctly[- ]classified\s+|different\s+|random\s+)*(?:images?|samples?|examples?|inputs?)"},
}
def compile_all():
    return {cat: {k: re.compile(p, re.I) for k, p in d.items()} for cat, d in V.items()}

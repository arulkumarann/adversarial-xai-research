"""Speaker script for deck/Adversarial_XAI_Phase1_deck.pptx: one entry per slide (title, what to say, numbers to remember).
Used to fill the speaker notes and to write deck/Phase1_deck_script.md (+ .pdf)."""
SCRIPT = [
("Title: Do explanations survive adversarial attacks?",
 "Today I will show what we ran in Phase 1 of the project, what the literature around it looks like, and a new metric we want to introduce. "
 "The question behind everything is simple: when an attack changes a picture a little, does the heat-map that explains the model's decision change too, and by how much?",
 "5 models, 2 datasets, 27 attack settings, 8 explainers."),
("Agenda",
 "Six parts. First the project and its phases. Second the literature survey and the gap. Third what we actually ran. Fourth the results. Fifth the new metrics. Sixth what is novel and what comes next.",
 ""),
("Goal and phases",
 "The research question is how much attacks distort explanations, whether that depends on the model, the attack and the explainer, and whether a defence can bring the explanation back. "
 "The work is split into four phases. Phase 0, the literature survey, is done. Phase 1, running all attacks on all models and datasets and recording every number, is done. "
 "Phase 2 is metric exploration, and Phase 3 is defences and the Recovery Score. Because we store every result, new metrics can be computed later without re-running attacks.",
 "Phase 0 and 1 done; Phase 2 next; Phase 3 planned."),
("Phase 1 at a glance",
 "These are the size of Phase 1: five models, two datasets, 27 attack settings counting the epsilon sweeps, eight explanation variants including LIME and SHAP, "
 "100 images per dataset shared by every run, and 2,980 stored result files. All of it took about nine GPU-hours on Modal. Data is on Hugging Face, code and tables on GitHub.",
 "5 / 2 / 27 / 8 / 100 / 2,980; about 9 GPU-hours."),
("Literature survey: method",
 "We collected 354 papers. 288 were read in full text and 165 were annotated by hand; the rest were classified by keyword rules or from abstracts. "
 "The biggest groups are defences of explanations, attacks on explanations, and evaluation metrics. One paper from the meeting notes, the MDPI one, could not be downloaded and is not covered yet.",
 "354 papers; 288 full text; 165 hand-annotated."),
("What others use",
 "Across the image papers we read, the typical setup is ResNet or VGG, ImageNet or CIFAR-10, Grad-CAM or gradient methods, and between 100 and 1,000 images for explanation experiments. "
 "ViT appears in only three or four attack papers and EfficientNet almost only in defence work. LIME and SHAP are rare for images.",
 "Typical sample size 100 to 1,000 images."),
("Key papers: attacks on explanations",
 "Eight representative attack papers. Ghorbani and colleagues in 2019 started the area with top-k and centre-of-mass attacks on 512 images. Dombrowski showed explanations can be steered towards a chosen target. "
 "Heo manipulated the model itself, Viering and Subramanya focused on Grad-CAM and patches. The pattern to notice: each paper introduces one attack, uses ResNet or VGG style models, and compares to noise at best.",
 "Images used range from 100 to 50,000."),
("Key papers: defences",
 "Defences fall into a few families: smoothing of the model geometry such as Wang et al., aggregation of several explainers such as Rieger and Hansen, adversarial-training style regularisers, "
 "and certification such as Fel and Anani. Input-side defences followed by a measurement of how much explanation they restore are rare. Heat and Blur is the closest.",
 ""),
("Key papers: evaluation studies and toolkits",
 "These are closest to our setting. Nur and colleagues test FGSM and BIM with IoU. The 2026 stability suite covers ViT, ResNet, ConvNeXt and DenseNet but with perturbations that are not standard adversarial attacks. "
 "Quantus offers 27 metrics, but its robustness metrics assume the prediction does not change. OpenXAI is tabular only. None of them combines many standard attacks, many architectures and many explainers.",
 "Quantus 27 metrics; OpenXAI 22 metrics (tabular)."),
("The gap",
 "This table is the summary of the survey. Papers typically use one attack against noise, on ResNet or VGG, with raw similarity values, and rarely look at recovery. "
 "We cover eleven attack settings on identical images, five architectures including ViT, eight explainers, a noise-calibrated metric, and a Recovery Score. "
 "This is a statement about the 288 papers we read, not proof that nothing similar exists.",
 ""),
("Models, datasets and images",
 "Five models: DenseNet-121, ResNet-50, EfficientNet-B0, ViT-B/16 and VGG-16. ResNet and VGG are the common anchors in the literature; DenseNet, EfficientNet and especially ViT are under-studied. "
 "For ImageNet we used pretrained weights; 776 of 1,000 sample images are classified correctly by all five models and we use 100 of them. "
 "For CIFAR-10 we fine-tuned each model for two epochs on 20,000 images at 224 by 224 and again use 100 images correct for all five. Using the same images for every model keeps the comparison fair.",
 "776 common-correct ImageNet images; 100 used."),
("The attacks",
 "An attack adds a small change to the image. Epsilon is the largest change allowed per pixel; 8/255 is about three percent of the range and nearly invisible. "
 "Random noise is the control. FGSM takes one gradient step. BIM repeats small steps and stays inside the allowed range; PGD is BIM with a random start. "
 "JSMA changes only a few values by a lot. Latent-feature PGD attacks the model's internal features. AutoAttack is a fixed bundle of four strong attacks. "
 "Patch attacks paint a visible square covering five or ten percent of the image. The explanation-targeted attack is different: it tries to change the heat-map while keeping the label. "
 "We also ran epsilon sweeps from 1 to 16 over 255.",
 "11 main settings; 27 in total with sweeps."),
("The explainers and how maps are compared",
 "Eight explanation variants: Grad-CAM at two layers, CAM, saliency, Integrated Gradients, LRP for ResNet and VGG, and LIME and SHAP. "
 "To compare a clean and an attacked map we resize to 224, scale to 0 to 1, and compute SSIM, Spearman rank correlation, and the overlap of the top 20 percent of pixels. "
 "One note: on ResNet, DenseNet and EfficientNet, Grad-CAM and CAM are identical at the last layer, so CAM adds nothing there.",
 "SSIM 1 = identical maps."),
("Pipeline and stored data",
 "Each run selects images, attacks, explains the clean and the attacked image, and stores one file per attack with the perturbation, the logits, a per-step trace and all heat-maps. "
 "There are 596 files per model and 2,980 in total, backed up to Hugging Face, GitHub and Modal. "
 "The practical point is that any new metric can now be computed from these files without attacking again.",
 "2,980 files; 596 per model; about 9 GPU-hours."),
("Results: attack success on ImageNet",
 "Each cell is the share of images whose label was flipped; darker is higher. Noise is harmless, zero to eleven percent, so the control is clean. "
 "BIM, PGD and AutoAttack flip essentially all labels, patches 95 to 100 percent. FGSM is weaker, 59 percent on ViT. "
 "The explanation-targeted attack flips only about 21 percent on average, because it is designed to keep the label.",
 "BIM/PGD/AA ≈ 99–100%; noise ≤ 11%."),
("Results: attack success on CIFAR-10",
 "The ordering is the same, but our fine-tuned CIFAR-10 models are brittle: even random noise flips 16 to 38 percent of labels on DenseNet, ResNet and VGG. "
 "The EfficientNet column behaves very differently, with 86 percent flips from noise alone, so we are checking its fine-tune and treat that column carefully.",
 "Noise flips 16–38% (DenseNet/ResNet/VGG), 86% EfficientNet."),
("Results: Grad-CAM similarity on ImageNet",
 "Now the main question. Each cell is the SSIM between the clean and the attacked Grad-CAM, so lower and darker means more distortion. "
 "Noise barely matters on the CNNs, 0.93 to 0.95, but ViT already drops to 0.66. BIM, PGD, AutoAttack and latent PGD cut it to between 0.13 and 0.42. "
 "JSMA and patches flip labels yet leave Grad-CAM fairly intact. The explanation-targeted attack reaches 0.09 to 0.15.",
 "Noise 0.93–0.95; strong attacks 0.13–0.42; explanation-targeted 0.09–0.15."),
("Results: Grad-CAM similarity on CIFAR-10",
 "On CIFAR-10 the iterative attacks essentially delete the heat-map: SSIM 0.04 to 0.08 for DenseNet, ResNet and VGG. Noise already lowers it to 0.44 to 0.85. "
 "ViT holds up a little better. As before, treat the EfficientNet column with care.",
 "PGD/BIM/AA: 0.04–0.08 on DenseNet, ResNet, VGG."),
("Examples",
 "Three ImageNet images on ResNet-50, five conditions. Under noise the heat stays on the object. Under PGD the heat moves to the background and the label flips. "
 "With the patch, in these examples the object stays highlighted although the label flips. With the explanation-targeted attack the heat is pushed to a corner. "
 "The numbers on the images are the Grad-CAM SSIM to the clean map.",
 ""),
("Results: effect of epsilon",
 "Top row is the label-flip rate and bottom row the Grad-CAM similarity, against the attack budget. On ImageNet, BIM and PGD go from 0.59 at 1/255 to 0.22 at 16/255. "
 "Success is already above 90 percent at 2/255, yet the explanation keeps degrading as epsilon grows, so the damage is not just a side-effect of flipping the label. "
 "On CIFAR-10 the similarity is already about 0.12 at 1/255.",
 "ImageNet BIM/PGD: 0.59 → 0.22."),
("Results: which explainers react how",
 "Same attacks, different explainers. Grad-CAM is the most stable under noise, 0.85, and falls to 0.26 under PGD and 0.11 under the explanation-targeted attack. "
 "Integrated Gradients, saliency and LRP drop less in absolute terms, but IG and saliency already move under noise. LRP is the most noise-stable, 0.90, and still falls to 0.49 under PGD. "
 "LIME and SHAP end around 0.28 to 0.34 under PGD.",
 "Grad-CAM: noise 0.85, PGD 0.26, expl.-targeted 0.11."),
("Results: LIME and SHAP",
 "LIME is random, so two runs on the same clean image agree only at 0.70 on ImageNet and 0.55 on CIFAR-10. That is the floor. "
 "If LIME re-segments the attacked image, segmentation change is mixed with attack effect, so we also use fixed superpixels from the clean image. "
 "With those, noise gives 0.66 to 0.79 and PGD 0.24 to 0.31. SHAP behaves the same way.",
 "LIME re-run floor 0.70 (ImageNet), 0.55 (CIFAR-10)."),
("Results: per model",
 "Averaged over BIM, PGD, AutoAttack and latent PGD on ImageNet, ViT 0.19 and EfficientNet 0.20 are the most fragile, then VGG 0.29, DenseNet 0.32 and ResNet 0.39. "
 "The black ticks are noise for comparison: ViT is fragile even to noise. On CIFAR-10 DenseNet and ResNet fall to 0.06.",
 "ImageNet: ViT 0.19, EffNet 0.20, VGG 0.29, DenseNet 0.32, ResNet 0.39."),
("Results: attack traces",
 "We stored the loss, margin, probability and perturbation size at every step. BIM and PGD push the true-class margin below zero after one recorded step; latent PGD after about two. "
 "The explanation-targeted attack keeps the margin positive, about plus two, with a perturbation of similar size, which is exactly what it is designed to do.",
 "Margin < 0 means the label has flipped."),
("Findings in words",
 "Six findings. One: attacks distort explanations far beyond noise. Two: a flipped label does not mean a broken explanation. Three: the reverse also happens, the label can stay while the explanation breaks. "
 "Four: architectures differ, ViT and EfficientNet are the most fragile in raw terms. Five: calibration changes the story, which we will see in the metric section. "
 "Six: LIME needs a floor.",
 ""),
("Why raw similarity is hard to read",
 "This is the bridge to the metrics. Take PGD on ImageNet. Integrated Gradients scores 0.46, which looks robust, and saliency 0.33. But noise alone already gives IG 0.60 and saliency 0.41, "
 "so PGD is only about 1.3 and 1.1 times worse than noise. Grad-CAM scores 0.26 and LRP 0.49, and both are about five times worse than noise. "
 "So raw numbers have no common scale, no noise reference, and they hide whether the label also flipped.",
 "Damage vs noise: IG 1.3×, saliency 1.1×, Grad-CAM 5.1×, LRP 5.0×."),
("Candidate metrics",
 "Twelve candidates. The first block can be computed from data we already have: Calibrated Explanation Damage, break rate, the Quadrant Score, displacement, affected versus non-affected region, "
 "the fragility curve, consensus decay, the parameter-sensitivity check. Deletion and Insertion drop needs a small amount of new model computation. "
 "The Recovery Score needs Phase 3, and presets need Phase 2.",
 "9 original ideas + 3 additions."),
("Headline metric: Calibrated Explanation Damage",
 "Damage D is one minus the similarity between the clean and the attacked map. We take the damage that random noise causes to the same explainer as a reference, R, at a chosen quantile q. "
 "CED is the attack's mean damage divided by R. A value of 1 means as damaging as noise, 10 means ten times worse. "
 "It has four parameters you can tune: q, how strict the noise reference is; s, the similarity measure; rho, how much of the heat-map is scored, small for sparse pixel maps, larger for coarse ones; "
 "and beta, which divides by perturbation size so a patch and a small dense attack can be compared per unit of change.",
 "CED = mean damage ÷ noise damage."),
("Preview of CED on our data",
 "This is a preview with default parameters. Explanation-targeted reaches 22.6 times noise on DenseNet, and BIM, PGD, AutoAttack and latent attacks reach 11 to 19 times on DenseNet, ResNet and EfficientNet. "
 "JSMA, FGSM and the 5 percent patch are lower, between 1.8 and 7.5 times. The surprise is ViT: only 2.2 to 2.8 times for every attack, "
 "because ViT's Grad-CAM is already moved a lot by noise. Raw SSIM overstated how fragile ViT is.",
 "Up to 23× noise; ViT 2.2–2.8×."),
("Quadrant Score",
 "For every image ask two questions: was the label flipped, and is the explanation damaged beyond what noise does, using the noise 95th percentile as the line. "
 "That gives four outcomes. PGD, BIM and AutoAttack are 94 to 96 percent 'both'. JSMA has 42 percent silent flips, meaning the label changed but the explanation looks normal, "
 "so an explanation-based detector would miss it. The explanation-targeted attack is 78 percent explanation-only.",
 "JSMA silent flips 42%; expl.-targeted explanation-only 78%."),
("Parameter sensitivity",
 "A fair question is whether the parameters just decide the ranking. We recomputed the attack ranking under twelve settings and compared it with the default using Kendall tau, where 1 means the same ranking. "
 "Changing q does not reorder the attacks, it only rescales. Changing the similarity measure does, and on CIFAR-10 the effect is large, tau between 0.20 and 0.47. "
 "That is why we report the metric together with its parameters.",
 "ImageNet tau 0.73–0.82; CIFAR-10 0.20–0.47 (IoU variants)."),
("Recovery Score",
 "This is for Phase 3. Take the similarity to the clean explanation of the attacked image and of the defended image. The gain is the difference. "
 "We divide it by the best the defence could possibly do, which is the defence applied to a clean image, because a defence also changes explanations on its own. "
 "Zero means nothing recovered, one means everything the defence can recover. We also plan a joint version with label recovery.",
 "Recovery = gain ÷ ceiling."),
("What will be new",
 "Six things. A benchmark with unusual breadth in attacks, architectures and explainers on identical images. A noise-calibrated, parameterised metric, CED. The Quadrant Score that separates silent flips from explanation-only attacks. "
 "A Recovery Score with a ceiling. A reliability check that shows how rankings change with parameters. And open data so others can add metrics without re-running attacks. "
 "Displacement and deletion and insertion are used as standard baselines, not claimed as new, and all novelty is judged against the 288 papers we read.",
 ""),
("Next steps",
 "First, a one-time redeploy so we can export the missing provenance files, including the CIFAR-10 models. Then check the CIFAR-10 EfficientNet fine-tune and re-run if needed. "
 "Phase 2 computes the metrics on the stored data and tunes the presets. A decision is needed on a larger sample. Then Phase 3 defences and the paper. "
 "About nine GPU-hours are used so far, an estimated 8 to 10 dollars of the 15 dollar credit.",
 ""),
("Key sources", "These are the papers behind the literature tables; the arXiv identifiers are listed so each can be found directly.", ""),
]
assert len(SCRIPT) == 35, len(SCRIPT)

if __name__ == "__main__":
    import html, subprocess, sys
    from pathlib import Path
    md = ["# Speaker script: Do explanations survive adversarial attacks? (Phase 1)", "",
          "Matches deck/Adversarial_XAI_Phase1_deck.pptx, 35 slides. About 1.5 minutes per slide for the full version (about 50 minutes).",
          "Short version (about 25 minutes): skip slides 5, 6, 8, 9, 11, 13, 14, 16, 18, 23, 24, 31 and 35.", ""]
    for i, (t, s, k) in enumerate(SCRIPT, 1):
        md += [f"## Slide {i}: {t}", "", s, ""] + ([f"Key numbers: {k}", ""] if k else [])
    Path("deck/Phase1_deck_script.md").write_text("\n".join(md), encoding="utf8")
    h = ["<html><head><meta charset='utf-8'><style>body{font-family:'Times New Roman',serif;font-size:12pt;line-height:1.35;margin:0}h1{font-size:20pt}h2{font-size:14pt;margin:16pt 0 4pt}p{margin:0 0 6pt}.k{color:#555;font-style:italic}</style></head><body>"]
    h.append("<h1>Speaker script: Do explanations survive adversarial attacks? (Phase 1)</h1>")
    h.append("<p>Matches the 35-slide deck. About 1.5 minutes per slide for the full version (about 50 minutes). Short version (about 25 minutes): skip slides 5, 6, 8, 9, 11, 13, 14, 16, 18, 23, 24, 31 and 35.</p>")
    for i, (t, s, k) in enumerate(SCRIPT, 1):
        h.append(f"<h2>Slide {i}: {html.escape(t)}</h2><p>{html.escape(s)}</p>" + (f"<p class='k'>Key numbers: {html.escape(k)}</p>" if k else ""))
    h.append("</body></html>")
    Path("deck/Phase1_deck_script.html").write_text("".join(h), encoding="utf8")

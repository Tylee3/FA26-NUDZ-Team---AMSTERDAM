# Why the Scores Plateau, and What Better Data Would Look Like

Our results point to the training labels and the scans, more than the model design, as what limits the score: our best model is already within about 0.02 of the agreement between the two experts, which is the most any model can reliably show against them. Scores are 3D IoU / Dice. As of 24 November 2026.

## Conclusion

The evidence supports the claim that **the data and labels set the limit**, not the architecture. Four of our own results point the same way, and the published studies below are consistent with them:

1.  **Very different models land at about the same level.** Trained on atlas labels, the outline models (Mask R-CNN, edge- and context-focused heads, a 3D U-Net and Mesh R-CNN) all scored between about 0.53 and 0.62 IoU, and the learned-box models 0.45–0.48 scored as boxes; the best single model (zoom) reached 0.63 and a vote of 5 reached 0.66.
2.  **More of the same labels helped less and less.** Training the zoomed model on 13, 26, 40 and 53 atlas-labelled rats gave 0.53, 0.58, 0.62 and 0.63 IoU: gains of +0.05, +0.03 and +0.02.
3.  **Better labels gave the one big jump.** Fine-tuning on the experts’ hand traces took the same model from 0.55 / 0.71 to 0.68 / 0.81 on the 14 traced rats, more than every architecture change combined.
4.  **Everything since then sits just under expert agreement.** Seeds, warp augmentation, mirror passes, averaging and 2.5D all land at 0.67–0.68 / 0.80–0.81 against the expert the model did not learn from, within our noise rule. The two experts agree at 0.70 / 0.82.

Point 4 has a simple reason. A model trained on expert 1 that copied expert 1 perfectly would score exactly the experts’ agreement, 0.70 / 0.82, against expert 2. Our models are 0.01–0.02 below that line, so there is little room left to show a gain against either expert. Half of our weakest rats confirm it: on rats 1, 4 and 10 the low score comes from the experts tracing a different top edge, not from the model (see “Why Some Rats Score Low”).

**What this does not show.** The architecture is not ruled out entirely. We did not train nnU-Net (another group is testing it), our 3D U-Net only ever saw atlas labels, and 2.5D trained on expert 1 reached 0.72 / 0.84 against expert 2, above the experts’ agreement, so scores above the line are possible in one direction. The evidence says a new architecture is unlikely to move the score much with the current labels; it does not prove none could.

## What the published studies say

**Expert agreement is used as the practical ceiling.** A 2025 MRI segmentation dataset paper treats the agreement between two expert reviewers as “a pseudo-upper bound for model performance”. For a large, clear structure (lung) the experts agreed at 0.955 Dice and the best model (nnU-Net) reached 0.951; for a small, thin structure (trachea) the experts agreed at only 0.734 and the best model reached 0.674 ([BPD-Neo](https://arxiv.org/abs/2506.23305)). Our pattern matches the small-structure case: model just under a modest expert agreement.

**The hypothalamus is hard to trace even on good scans.** A 2024 hypothalamus segmentation paper says delineating it “is significantly affected by partial volume effects, even in high-resolution images” (around 0.8–1 mm). It reports inter-rater Dice “lower or equal to 0.66” between two raters following different tracing protocols, and notes that thick 5 mm scans leave the mammillary bodies on one slice or none ([H-SynEx](https://arxiv.org/abs/2401.17104)). That is human MRI, but the structure and the problem are the same: blurry edges and thick slices make the ends ambiguous.

**Noisy labels lower what a model can learn.** In a CT study where some training masks were rough clinical outlines and the rest were corrected by a physician, “fewer noisy labels led to better segmentation”; with 20% or fewer rough cases there was no significant difference ([Yu et al.](https://arxiv.org/abs/2003.06240)). A theoretical study shows that with noisy labels the best possible Dice outline can differ substantially in volume from the true structure ([Nordström et al.](https://arxiv.org/abs/2206.06484)). Neither gives a single “Dice cap” number; the cap that applies to us is the expert-agreement line above.

**Foundation models do not beat trained models out of the box on small, specific tasks.** MedSAM’s own paper reports beating modality-wise specialist models when trained on a very large collection of images ([MedSAM](https://arxiv.org/abs/2304.12306)). But on pelvic MRI, off-the-shelf MedSAM scored well below nnU-Net (bladder 0.81 vs 0.96 Dice, and under 0.6 on the hardest structures) until it was fine-tuned, after which it was on par ([Nguyen et al.](https://www.biorxiv.org/content/10.1101/2024.06.02.597036v1)). Another study finds SAM-based models competitive with nnU-Net in 2D but worse in 3D ([MedicoSAM](https://arxiv.org/abs/2501.11734)), and one finds SAM’s features help most when training sets are tiny (5–20 cases) when added to nnU-Net rather than used alone ([nnSAM](https://arxiv.org/abs/2309.16967)). Our MedSAM2 result fits: untrained, 0.36 / 0.54, far below our fine-tuned model.

## What better data would look like

Each point below is backed by our own results first, then by the studies above.

**1. A written tracing guide for the experts.** On rats 1, 4 and 10, expert 2 includes a band along the top of the hypothalamus that expert 1 leaves out, making expert 2’s outline 32–38% larger; both traced the same slices. A shared rule for the top edge, the first and last slice, and the midline would raise expert agreement, and with it the ceiling every model is measured against. The hypothalamus study above found raters following different protocols agreed at only 0.63–0.66 Dice. (An earlier note cited rat 4’s experts agreeing at 0.64; that number came from a duplicated file. With the corrected file they agree at 0.62 / 0.76, and the difference is the top edge.)

**2. Consensus traces from three or more experts.** We scored against the area both experts traced, and also computed STAPLE, a standard method for merging several experts’ traces into one best estimate. With only two experts, STAPLE gave exactly the same outline as “where both agree”, so it added nothing. With three or more experts per rat it becomes a real consensus and a less noisy target to train and score against; the MRI dataset paper above reports its models against a STAPLE consensus as well.

**3. More hand-traced rats, mainly for coverage.** Hand traces gave our one big jump, but with the score already near the expert line, more rats of the same kind would likely add little to the median. Their bigger value is covering the rats the model gets wrong: rat 125, the only Wistar rat among the 14 traced, has its hypothalamus a slice further back than any other and is the worst-scoring rat. We never ran a learning curve on hand traces, so how many more rats would help is untested.

**4. Thinner slices, with models trained on them.** At 1 mm, about 40% of traced slices are end slices, where the hypothalamus is small and the experts and models disagree most. On the 0.2 mm scans, neighbouring slices’ traces overlap at 0.64 / 0.78 against 0.33 / 0.49 for slices 1 mm apart, which is what 2.5D needs. But on the high-resolution rats even the best model trained on thick slices reached only about 0.42–0.51 IoU while the experts agree at 0.85–0.88, so thin-slice data helps only if the models are trained on it.

**5. One consistent scan protocol and head position.** Our failing rats include position effects: rat 125’s hypothalamus sits a slice further back in its scan, and rats 15 and 35 sit higher in the image than the first nine rats. Mixing protocols also costs: the high-resolution rats were stored as horizontal slices and had to be re-sliced before any model could read them.

## Sources

- BPD-Neo: An MRI Dataset for Lung-Trachea Segmentation with Clinical Data for Neonatal Bronchopulmonary Dysplasia (2025). https://arxiv.org/abs/2506.23305
- H-SynEx: Using synthetic images and ultra-high resolution ex vivo MRI for hypothalamus subregion segmentation (2024). https://arxiv.org/abs/2401.17104
- Yu et al., Robustness study of noisy annotation in deep learning based medical image segmentation (2020). https://arxiv.org/abs/2003.06240
- Nordström et al., On Image Segmentation With Noisy Labels: Characterization and Volume Properties of the Optimal Solutions to Accuracy and Dice (2022–2023). https://arxiv.org/abs/2206.06484
- Ma et al., Segment Anything in Medical Images (MedSAM), Nature Communications 2024. https://arxiv.org/abs/2304.12306
- Nguyen, Liu, Ruan, Necessity and Impact of Specialization of Large Foundation Model for Medical Segmentation Tasks (bioRxiv, 2024). https://www.biorxiv.org/content/10.1101/2024.06.02.597036v1
- Archit, Freckmann, Pape, MedicoSAM: Robust Improvement of SAM for Medical Imaging (2025). https://arxiv.org/abs/2501.11734
- Li et al., nnSAM: Plug-and-play Segment Anything Model Improves nnUNet Performance (2023). https://arxiv.org/abs/2309.16967

All our own numbers come from “Every Test We Ran”, “Round 9 Results” and “Why Some Rats Score Low” in this folder.

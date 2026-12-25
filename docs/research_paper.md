# Siamese-SpoofNet 2027
## An explainable, frequency-aware vision foundation model framework for handwritten signature verification and AI-generated signature spoofing detection

Research draft • CPU pilot • 2027 is the project name

## Abstract

We evaluated whether identity agreement can coexist with detectable image manipulation using fictional signatures. A small shared convolutional network separated all 160 clean synthetic pairs. The complete acceptance rule rejected all 40 periodic edits at native resolution, but accepted 38 after downsampling. One independently generated AI image elicited review and failed the requested category. These results support reporting identity and manipulation separately. The experiment cannot establish real forgery detection performance.

**Keywords** · offline signatures, metric learning, frequency analysis, graph attention, distribution shift

## Introduction and background

A signature image can resemble a reference after copying or synthesis. A verifier estimating geometric agreement can therefore answer a different question from an investigator evaluating image origin. The experimental goal is to identify failure modes when those answers disagree. Static images provide no direct measurements of stroke timing, speed, pressure or order.

## Literature review and existing system

[SigNet](https://arxiv.org/abs/1707.02131) studies writer-independent verification with a convolutional Siamese network. [Signature Forgery Detection: Improving Cross-Dataset Generalization](https://arxiv.org/abs/2510.17724) addresses transfer across collections. The supplied folder was empty, so we implemented a shared CNN baseline. Its matching loss alone supplies no supervision for generation provenance.

[Graph Attention Networks](https://arxiv.org/abs/1710.10903) motivate masked attention over stroke landmarks. [Frequency analysis for deep fake recognition](https://arxiv.org/abs/2003.08685) motivates spectral features. [Towards Universal Fake Image Detectors](https://arxiv.org/abs/2302.10174) raises the distinct challenge of generalization across generators. Evidence from broader image domains requires separate testing on sparse ink.

[ConvNeXt V2](https://arxiv.org/abs/2301.00808) informed the compact experimental encoder. [DINOv3](https://arxiv.org/abs/2508.10104) and [LoRA](https://arxiv.org/abs/2106.09685) motivate the optional representation-learning experiment. The [Mahalanobis detection framework](https://arxiv.org/abs/1807.03888) motivates outlier screening. [Grad-CAM](https://arxiv.org/abs/1610.02391) informs localization of features driving similarity. These linked publications form the references for this draft.

## Research gap and proposed architecture

The unresolved question for this pilot is whether features learned from a known artifact survive reacquisition or unseen synthesis. The proposed research extension adds a locally licensed transformer, patch embeddings and low-rank updates to the experimental program. The live system uses the smaller CNN, skeleton graph, texture classifier, outlier rule and replay warning shown in the [architecture diagrams](architecture.md). No combined novelty claim is made.

## Mathematical formulation

For unit embeddings z, similarity is z₁·z₂ and distance D is the Euclidean norm of their difference. For same-writer label y the contrastive penalty is yD² + (1−y)max(0,1−D)². Both visual and graph branches use this penalty. The spoof head applies binary cross entropy with logits to pooled visual features and standardized texture statistics. The joint loss is visual contrast + BCE + 0.2 graph contrast + 0.01 summed embedding variance. This last compactness penalty is auxiliary. The serving anomaly model is separately fitted using regularized covariance.

Let c and g be CNN and graph cosines. Graph weight w = 0.12 exp(−2|c−g|) reduces the effect of conflicting structural evidence. The fused score is (1−w)c + wg. This gate is hand-designed. Anomaly distance is the square root of (x−μ)ᵀ(Σ+0.0001I)⁻¹(x−μ) over ink fraction, skeleton length, exceptional landmark count, endpoint fraction and aspect ratio. We divide the larger pair distance by the validation 99th percentile.

## Dataset and training methodology

The [dataset card](dataset_card.md) records independent writer splits. CNN training used seed 27, 12 writers per batch, AdamW, initial learning rate 0.003 and a 20-epoch cosine schedule with five-epoch patience. Selection minimized validation loss. Thresholds maximize validation TPR minus FPR using adjacent cutoffs. The selected serving cutoffs were 0.89588 for fused identity, 0.47940 for spoof score and 4.21612 for anomaly distance. Uncertainty combines threshold proximity with anomaly distance. None of these scores are calibrated probabilities.

Quality failures and outliers return review. A spoof margin below 0.06 in magnitude also requires review. Elevated spoof evidence overrides identity. Otherwise an identity margin below 0.035 in magnitude triggers review. The two margin widths are engineering choices. Byte equality and perceptual Hamming distance at most four produce independent replay warnings. See the model card for scope.

## Experimental setup and metrics

We used CPU inference. The compact model trained for ten epochs with AdamW at 0.001. The robustness evaluation recalculated its cutoff on the common validation pair list and evaluated the same 80 matches and 80 mismatches as the baseline. Each negative uses a different fictional writer. We separately classified 40 edits versus 120 clean images. Reacquisition tests altered probes only, excluding 40 unchanged references from spoof metrics. We measured precision, recall, F1, accuracy, ROC area, nearest-point EER and false acceptance and rejection rates. Attack and bona fide classification errors are reported for the simulated attack task only. ACER averages those two rates. Shared writers within a partition mean trials are correlated.

## Results and ablation

[Full tables and confusion matrices](results.md) accompany the interactive ROC, error-rate and loss plots. The baseline and gated identity variants each classified 160/160 pairs correctly. Graph alone classified 109/160. The compact two-stage model classified 157/160. This pilot shows no identity gain from additional complexity.

For acceptance testing we added 40 edited probes matched to their writers. Review counted as rejection. Identity alone reached 79.5% accuracy, adding texture reached 99.5%, adding only the anomaly rule reached 78.5%, and all gates reached 98%. Four genuine trials required review or were rejected by the full rule. At JPEG quality 55 the full rule reached 97.5%. At half scale it fell to 77.5%. The artifact classifier missed every resized edit. The outlier rule blocked two of those attacks.

## Discussion and limitations

The simulator creates strong writer separation and a single high-frequency shortcut. Area downsampling averages neighboring pixels and suppresses that cue. The independent AI fixture had anomaly ratio 3.2376 and manipulation score 0.0481. It triggered review because of geometry. This failed AI classification illustrates the difference between rejecting an unfamiliar input and recognizing its source. Neither a gallery of eight probes nor a single generative source estimates unseen-family performance. No conclusions about particular commercial generators are justified.

## Ethics

Treat reference trust as a user assertion. Obtain consent for both images. Retain only what the investigation requires and protect fingerprints as sensitive data. False accusations and unequal performance on different writing systems remain material risks. Do not use this pilot for unattended banking or legal decisions.

## Conclusion and future work

The pilot demonstrates independent measurements and an explicit rejection path. Its sensitivity to resampling warrants testing on multiple acquisition devices before expansion. Priorities are consented skilled imitations, several verified generators, writer- and generator-disjoint splits, per-writer uncertainty estimates, real cross-dataset evaluation and calibrated decision costs. Foundation-model fusion, DINO adaptation, GPU execution, quantization and real unseen-family studies are NOT RUN.

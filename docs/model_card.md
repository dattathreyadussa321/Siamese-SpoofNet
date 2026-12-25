# SSN-1.0 model card

Use for local software demonstrations with fictional or consented images only. It compares static appearance. It cannot infer motion, pen pressure, authorship, AI source or intent. The displayed AI category means suspected manipulation. Training positives contain one procedurally added periodic pattern. A low response gives little assurance against other manipulation. Real AI coverage failed on the one generated fixture. The forgery score is an identity mismatch proxy. No skilled-forgery detector has been validated.

Storage contains ssn.pt (shared serving checkpoint) and compact_v2.pt (research experiment). The live model has three shared convolutional stages, graph attention, a joint visual and texture classifier, and a geometry outlier gate. The CPU training run used PyTorch 2.9.1+cpu. Docker pins PyTorch 2.8.0. Its runtime compatibility has not been verified here.

The experimental compact ConvNeXt V2 uses a custom two-stage architecture, global response normalization, channel and spatial attention, multiscale tokens and bidirectional cross-attention. It was trained from scratch. No pretrained DINO backbone is active. For authorized timm-compatible weights, the LocalViT adapter supports rank-four QKV LoRA and a pooled patch plus class-token classifier. Run python -m training.experiment with timm installed, VIT_NAME set to a compatible timm architecture and VIT_WEIGHTS set to a local headless state dictionary. This optional path has not been run. No proprietary weights are bundled.

See [measured results](results.md) and [methodology](research_paper.md) before interpreting any scores. Do not use this demo to approve transactions or accuse a person of fraud.

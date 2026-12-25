# Fictional fixtures

Use reference_original.png with each test image. Manifest ground truth specifies the intended demonstration response, not a measured result. Writer 901 and writer 902 are random curve seeds. The fraud case is an unrelated writer. The simulation is a periodic pixel edit. Only test_ai_generated.png came from an image generator, using OpenAI imagegen to create a meaningless looping mark on a white page without a real name. Its original bytes and SHA-256 digest are preserved. This single example cannot estimate generator generalization. The AI mark also differs in identity and resolution.

The initialization module reproduces the procedural PNGs and manifest, leaving the AI image untouched. The tests write actual responses to storage/reports/gallery.json. No gallery filename or label enters the classifier.

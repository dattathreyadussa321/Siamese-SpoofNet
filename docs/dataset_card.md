# Dataset card

The default corpus contains 672 grayscale procedural images. Seeds 1–96 train, 101–132 validate, and 201–240 test. Each seed controls a smooth interpolating spline. Three variations change coordinates, ink and width. A fourth has imposed checkerboard modulation. Generation checks exact pixel hashes for duplicates. Training adds Gaussian jitter. Different writers are unrelated negatives. The samples do not model skilled imitation. See test_samples/README.md for separate gallery provenance.

CEDAR, BHSig260 Bengali and Hindi, GPDS and third-party document-forensics material were excluded. We did not establish a permission chain for this deployment. No personal signatures were collected. The optional importer requires local data already cleared by its custodian.

## Controlled research imports

Run python -m training.authorized path/to/manifest.json with STORE set to a separate empty directory. The JSON array uses the following fields per row.

```json
{"writer":"p01","file":"p01/a.png","sha256":"<hex>","split":"training","source":"<collection>","authorization":"<permission record>","provenance":"<capture or generation record>","label":"genuine","family":"none"}
```

Provide three genuine images and one spoof per writer. Preassign writer-disjoint training, validation and testing groups with at least three writers each. Use batches of 12 training writers. Assign one spoof family exclusively to testing and set HOLD_OUT_FAMILY to its name for a held-out run. Repeat with a fresh STORE and a different partition for each family. The importer checks paths, declared hashes, quality, exact decoded duplicates, writer splits and family membership. Manual review must check permission, aliases, near duplicates and provenance. Archive the original manifests. Research stores are private and must stay out of version control. No human benchmark has been imported or evaluated.

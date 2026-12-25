# Execution and data flow

```mermaid
flowchart LR
  U[Browser] --> N[Loopback Nginx]
  N --> R[React static files]
  N --> A[FastAPI]
  I[Initialization job] --> C[Local checkpoint]
  C --> A
  A --> D[Validated pair]
  D --> E[Shared CNN]
  D --> F[Native grayscale forensics]
  D --> G[Skeleton graph]
  E --> H[Identity gate]
  G --> H
  E --> S[Spoof logit]
  F --> S
  D --> M[Mahalanobis]
  H --> J[Decision]
  M --> J
  S --> J
  D --> K[Replay check]
  K --> L[Local JSON history]
  J --> L
  L --> U
```

```mermaid
flowchart TD
  A[Load weights] --> B[Decode two images]
  B --> C{Quality sufficient?}
  C -->|No| D[Inconclusive]
  C -->|Yes| E{Outlier or ambiguous spoof?}
  E -->|Yes| D
  E -->|No| F{Elevated spoof?}
  F -->|Yes| G[Suspected manipulation]
  F -->|No| H{Identity margin}
  H -->|Small| D
  H -->|Negative| I[Suspected mismatch]
  H -->|Positive| J[Likely match]
```

One worker owns the inference lock and an eight-result volatile map cache. Image bytes are request-scoped. The history file is written under a file lock via atomic replacement. The API removes fingerprints from exports. Set HISTORY_LIMIT=0 on a fresh store for stateless use. Existing history requires explicit deletion. Deploy only on trusted single-user hosts. The native fallback serves the same static bundle directly from FastAPI.

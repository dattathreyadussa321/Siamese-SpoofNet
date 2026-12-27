1. How a Junior Can Download and Run It on Any New Computer
What they need to install first
Git (to download the project)
Python 3.10 to 3.12 (with pip)
Node.js (v18+ or v22/v24) (with npm, to build the React UI)

(Optional: If they have Docker Desktop installed, they only need git clone ... and docker compose up --build.)

Step-by-step commands (Windows PowerShell)
powershell
# 1. Download the project from GitHub
git clone https://github.com/dattathreyadussa321/Siamese-SpoofNet.git
cd Siamese-SpoofNet
# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# 3. Install Python libraries + PyTorch (CPU version)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
# 4. Build the React frontend
npm --prefix frontend ci
npm --prefix frontend run build
# 5. Create synthetic dataset, train the model (~1 minute on CPU), and save metrics
python -m training.initialize
# 6. Start the app server
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

(Note: They can use --port 8080 as in README.md, or --port 8000 if port 8080 is already busy on their PC.)

Open in browser: http://127.0.0.1:8000

If they are on macOS / Linux (Bash terminal)

Only steps 2 and 3 activation change:

bash
git clone https://github.com/dattathreyadussa321/Siamese-SpoofNet.git
cd Siamese-SpoofNet
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
npm --prefix frontend ci
npm --prefix frontend run build
python -m training.initialize
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
3. How to Explain This as a Final Year Project (Simple Speech)

You can explain your project in 4 easy points during your presentation:

The Problem: "Traditional signature verification software only asks: 'Do these two signatures look similar?' Today, someone can copy a person's signature, edit it digitally, or generate a fake signature image that looks visually similar. So checking shape similarity alone is no longer enough."

Our Solution: "We built Siamese-SpoofNet, a full-stack local CPU application that checks four things at the same time:

Does it match the person? (using a Siamese CNN + Skeleton Graph Attention)
Was the image digitally manipulated or spoofed? (using FFT, Haar wavelets, and SRM noise forensics)
Is the input weird or unfamiliar? (using a Mahalanobis outlier check that says Inconclusive instead of making a blind guess)
Was an old image simply re-uploaded? (using SHA-256 and perceptual hash replay checks)"

Why Explainability Matters: "Instead of giving just a black-box Yes/No answer, our UI shows 9 forensic views (Grad-CAM heatmaps, FFT spectrum, Wavelets, SRM residuals, and Stroke graph) so a human reviewer can see why the system flagged a signature."

Honest Scope (Crucial for academic credibility): "This is a working CPU pilot trained on 672 synthetic signatures across 168 fictional writers (96 train, 32 validation, 40 test) plus an 8-case test gallery. We clearly separate what was proven on synthetic data from real-world deployment."


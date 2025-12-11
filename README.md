Here is a fully polished, professional, and extensive README.md tailored exactly to your project.
It explains the motivation, the benchmark, the models you evaluated, how to reproduce your results, and includes diagrams, tables, and clear instructions.

You can paste this directly into your GitHub repository.

⸻

📘 Evaluating Text-Spotting Bias in CLIP Using the Parrot Debiased Model

This repository contains the full code and documentation for the course project:

Evaluating Text-Spotting Bias in CLIP: A Deep Analysis Using the Parrot Debiased Model
Author: Saptarshi Roy (Penn State University)

The goal of this project is to diagnose and measure text-spotting behaviors in CLIP models using a synthetic benchmark, and to compare these behaviors against the Parrot debiased model introduced at ECCV 2024.

⸻

⭐ Project Overview

Vision–language models such as CLIP are widely used for retrieval, captioning, classification, and multimodal reasoning.
However, recent studies show that CLIP relies heavily on detecting text inside images—a shortcut known as text spotting.

Why is this a problem?

Because CLIP was trained on internet images, many of which contain embedded text (e.g., logos, memes, watermarks), the model learns:
	•	“If I can read text in the image, I can match the caption easily.”

This leads to:
	•	Inflated benchmark results
	•	Shortcut learning instead of genuine visual understanding
	•	Performance collapse when textual cues are removed

Enter Parrot

The ECCV 2024 paper Parrot Captions Teach CLIP to Spot Text proposes a debiasing method that rewrites captions to break the correlation between embedded text and training supervision.
Their released model (the Parrot Debiased CLIP) shows significantly weaker text-spotting behavior.

⸻

🎯 What This Project Does

This project:

✔ Builds a synthetic text benchmark
	•	Loads LAION 1-gram tokens
	•	Renders each token as a clean Arial font image on white background
	•	Removes all other semantics—only text remains
	•	Allows a clean measurement of text-spotting alignment

✔ Evaluates 5 models on this benchmark:
	1.	ViT-B/32 (OpenAI)
	2.	ViT-B/32 (LAION-2B)
	3.	ViT-L/14 (OpenAI)
	4.	ViT-L/14 (LAION-2B)
	5.	Parrot-B/32 Debiased CLIP

✔ Computes cosine similarity:

s_i = \langle f_I(I_i),\, f_T(w_i) \rangle

Where:
	•	I_i is the synthetic rendered image
	•	w_i is the text token

✔ Reports mean + std across 5,000 rendered samples.

✔ Confirms the key finding:

CLIP strongly matches synthetic text images to text embeddings; Parrot does not.

⸻

📊 Key Results

Model	Pretrained	Mean Cosine	Std
ViT-B/32	OpenAI	0.3176	0.0249
ViT-B/32	LAION	0.3548	0.0323
ViT-L/14	OpenAI	0.2654	0.0243
ViT-L/14	LAION	0.3349	0.0381
Parrot-B/32	Debiased	–0.0291	0.0187

👉 CLIP models show strong text-spotting (0.26–0.35).
👉 Parrot suppresses text-spotting completely (~0).

⸻

📂 Repository Structure

├── compare_models.py          # Evaluates multiple CLIP models + Parrot
├── run_sys_benchmark.py       # Single-model evaluation script
├── parrot_sys_dataset.py      # Text rendering → synthetic images
│
├── data/
│   └── laion_1gram.csv        # 1-gram vocabulary (not included; add your own)
├── models/
│   └── debiased_openclip.pt   # Parrot model checkpoint (download instructions below)
│
├── results/
│   ├── summary.csv            # Saved metrics (optional)
│   └── figures/               # Plots (optional)
│
├── README.md                  # This file
└── environment.yml            # Conda environment (optional)


⸻

🛠️ Installation

1. Clone the repo

git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

2. Create environment

conda create -n parrotclip python=3.10 -y
conda activate parrotclip

3. Install dependencies

pip install torch torchvision
pip install open_clip_torch
pip install pandas pillow tqdm


⸻

📥 Download Required Data

1. LAION 1-gram CSV

Add it to data/laion_1gram.csv

2. Parrot checkpoint

Download:

wget https://huggingface.co/linyq17/Parrot/resolve/main/debiased_openclip.pt

Place here:

models/debiased_openclip.pt


⸻

🚀 Running the Evaluation

Evaluate all models (recommended)

python compare_models.py \
  --text_csv data/laion_1gram.csv \
  --font_path Arial.ttf \
  --device cuda \
  --max_items 5000 \
  --batch_size 256 \
  --num_workers 1

This prints a full performance table.

⸻

Evaluate a single model

python run_sys_benchmark.py \
  --model_name ViT-B-32 \
  --pretrained openai \
  --text_csv data/laion_1gram.csv \
  --font_path Arial.ttf


⸻

🧪 Synthetic Rendering Pipeline

The renderer creates a clean image:
	•	Resolution: 224 × 224
	•	Background: white
	•	Text: Arial, black, centered

Example:

+-------------------------+
|                         |
|         "apple"         |
|                         |
+-------------------------+

This ensures only text spotting is being measured—no semantics or context.

⸻

🤖 Why This Matters

CLIP was never meant to be an OCR model—but it became one due to patterns in internet data.

Understanding these shortcuts is essential for:
	•	Fair multimodal evaluations
	•	Robustness against adversarial text
	•	Avoiding misleading benchmark wins
	•	Building models that reason visually, not textually

Parrot provides a compelling intervention by removing text-spotting behavior without modifying the architecture.


⸻

Contact

If you have questions about the code or report:

Saptarshi Roy
Penn State University

# FeatureEnsemble at SemEval-2026 Task 5

**Interpretable Feature Engineering Beats Large Language Models for Word Sense Plausibility Prediction**

> Official system paper submission for [SemEval-2026 Task 5: Rating Plausibility of Word Senses in Ambiguous Sentences through Narrative Understanding](https://www.codabench.org/competitions/10877/)

---

## Authors

| Name | Email | Affiliation |
|---|---|---|
| Dhruv Goyal | dhruv621999goyal@gmail.com | TIET, Patiala |
| Ishita Gupta | igupta3_be23@thapar.edu | TIET, Patiala |
| Jatin Bedi | jatin.bedi@thapar.edu | TIET, Patiala |

Department of Computer Science and Engineering  
Thapar Institute of Engineering and Technology, Patiala, India

---

## Results

| Split | Spearman ρ |
|---|---|
| Development | 0.1243 |
| **Test (Official)** | **0.5400** |

**Submission ID:** 512864 | **Submission Date:** 2026-01-30

### Comparison with Baselines

| System | Spearman ρ |
|---|---|
| Random baseline | 0.000 |
| Mistral-7B-Instruct (0-shot) | 0.382 |
| Llama-3.1-8B-Instruct (0-shot) | 0.462 |
| **FeatureEnsemble (Ours)** | **0.540** |
| Mixtral-8x7B-Instruct (0-shot) | 0.606 |
| GPT-4o | 0.756 |
| Human upper bound | 0.834 |

Our system **outperforms Llama-3.1-8B and Mistral-7B using zero neural networks**.

---

## System Overview

**FeatureEnsemble** uses 13 hand-crafted features fed into a weighted ensemble of 5 regression models. No neural networks, no pre-trained embeddings. Trains in under 5 minutes on CPU.

### Features (13 total)

| Group | Features | Count |
|---|---|---|
| Text complexity — character counts | precontext, sentence, ending, judged_meaning | 4 |
| Text complexity — word counts | precontext, sentence, ending, judged_meaning | 4 |
| Semantic overlap (Jaccard) | precontext↔sentence, sentence↔ending, sentence↔definition | 3 |
| Annotation disagreement | human rating standard deviation | 1 |
| Binary indicator | ending presence | 1 |

The Jaccard similarity features are inspired by the **Lesk algorithm** for word sense disambiguation:

$$J(A,B) = \frac{|A \cap B|}{|A \cup B|}$$

The annotation standard deviation feature follows **perspectivist NLP** principles — treating human disagreement as a meaningful signal rather than noise.

### Ensemble Architecture

| Model | Weight | Dev Spearman ρ |
|---|---|---|
| Ridge Regression | 10% | 0.1916 |
| Elastic Net | 10% | 0.1498 |
| Random Forest | 20% | 0.0849 |
| Gradient Boosting | 25% | 0.0811 |
| XGBoost | **35%** | 0.1040 |
| **Ensemble** | — | **0.1243 → 0.5400** |

Final prediction:
$$\hat{y} = 0.10 \cdot \text{Ridge} + 0.10 \cdot \text{Elastic} + 0.20 \cdot \text{RF} + 0.25 \cdot \text{GB} + 0.35 \cdot \text{XGB}$$

Predictions clipped to [1, 5].

---

## Repository Structure

```
semeval2026-task5/
├── semeval2026_task5_FeatureEnsemble.ipynb   # Main notebook (4 cells)
├── predictions.jsonl                          # Official submission file
├── requirements.txt                           # Python dependencies
├── LICENSE                                    # MIT License
└── README.md                                  # This file
```

---

## Setup & Usage

### 1. Clone the repository

```bash
git clone https://github.com/DhruvGoyal404/semeval2026-task5.git
cd semeval2026-task5
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Get the data

Download the competition data from [Codabench](https://www.codabench.org/competitions/10877/) and place these files in the repo root:

```
train.json
dev.json
test.json
```

### 4. Run the notebook

Open `semeval2026_task5_FeatureEnsemble.ipynb` in Jupyter or Google Colab and run all cells in order:

| Cell | Description |
|---|---|
| Cell 1 | Data loading and exploration |
| Cell 2 | Feature engineering, model training, test predictions |
| Cell 3 | Submission verification checklist |
| Cell 4 | Convert to JSONL + ZIP for Codabench upload |

---

## Hyperparameters

All models use the following exact hyperparameters (as used in the official submission):

```python
Ridge(alpha=1.0)
ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000)
RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
GradientBoostingRegressor(n_estimators=50, learning_rate=0.1, max_depth=5, random_state=42)
XGBRegressor(n_estimators=50, learning_rate=0.1, max_depth=5, random_state=42)
```

All features normalized with `StandardScaler` fitted **only on training data**.

---

## Task Description

[SemEval-2026 Task 5](https://www.codabench.org/competitions/10877/) uses the **AmbiStory dataset** — 3,798 English-language samples from 1,899 five-sentence stories, each featuring a homonymous word with two distinct meanings.

**Input:** Story (precontext + ambiguous sentence + optional ending) + candidate word sense  
**Output:** Plausibility score in [1, 5]  
**Evaluation:** Spearman correlation (ρ)

Dataset split is **by homonym** — test/dev words never appear in training, making generalization challenging.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

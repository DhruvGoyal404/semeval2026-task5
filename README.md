# Paradise at SemEval-2026 Task 5

**On the Limitations of Surface-Level Features for Graded Word Sense Plausibility Prediction**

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

| Split | Spearman ρ | Acc@SD |
|---|---|---|
| Development | 0.1243 | — |
| **Test (Official)** | **-0.038** | **0.542** |

**Submission ID:** 512864 | **Submission Date:** 2026-01-30

### Comparison with Baselines

| System | Spearman ρ | Acc@SD |
|---|---|---|
| Random baseline | 0.000 | 0.454 |
| Mistral-7B-Instruct (0-shot) | 0.382 | 0.568 |
| Llama-3.1-8B-Instruct (0-shot) | 0.462 | 0.663 |
| Mixtral-8x7B-Instruct (0-shot) | 0.606 | 0.634 |
| **FeatureEnsemble (Ours)** | **-0.038** | **0.542** |
| GPT-4o-mini | 0.726 | 0.726 |
| GPT-4o | 0.756 | 0.755 |
| Human upper bound | 0.834 | 0.892 |

**Key Finding:** Surface-level lexical features achieve essentially **random performance** without semantic embeddings, demonstrating the insufficiency of classical WSD approaches for graded sense plausibility prediction.

---

## System Overview

**FeatureEnsemble** is a lightweight, interpretable baseline using 13 hand-crafted features fed into a weighted ensemble of 5 traditional machine learning models. No neural networks, no pre-trained embeddings. Trains in under 5 minutes on CPU.

**This is a negative result paper** — it demonstrates what *doesn't work* and establishes an important baseline for future research incorporating contextualized embeddings.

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
| **Ensemble (Dev)** | — | **0.1243** |
| **Ensemble (Test)** | — | **-0.038** |

Final prediction:
$$\hat{y} = 0.10 \cdot \text{Ridge} + 0.10 \cdot \text{Elastic} + 0.20 \cdot \text{RF} + 0.25 \cdot \text{GB} + 0.35 \cdot \text{XGB}$$

Predictions clipped to [1, 5].

---

## Key Findings

1. **Lesk-inspired Jaccard features fail** for graded sense plausibility despite theoretical grounding
2. **Annotation disagreement provides no predictive signal** for semantic ambiguity rankings
3. **Text statistics show no correlation** with sense plausibility scores
4. **Surface-level features cannot match LLMs** without semantic embeddings
5. **Dev→test performance collapse** (0.12 → -0.04) suggests homonym-specific generalization difficulty

This negative result establishes that **graded word sense plausibility requires deep semantic representations beyond surface lexical overlap**.

---

## Repository Structure

```
semeval2026-task5/
├── FIXED_semeval2026_task5.ipynb              # Corrected notebook (deterministic)
├── predictions.jsonl                          # Official submission (-0.038)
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

Open `FIXED_semeval2026_task5.ipynb` in Jupyter or Google Colab and run all cells in order.

**Expected output:**
- Dev Spearman: **0.1243**
- Test predictions: 930 values in range [1.43, 4.38]
- Mean prediction: 3.40, Std: 0.46

After submitting to post-evaluation leaderboard, you should see:
- Test Spearman: **-0.037542** (≈ -0.038)
- Test Acc@SD: **0.5419** (≈ 0.542)

---

## Hyperparameters

All models use default scikit-learn hyperparameters (no tuning performed):

```python
Ridge(alpha=1.0)
ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000)
RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
GradientBoostingRegressor(n_estimators=50, learning_rate=0.1, max_depth=5, random_state=42)
XGBRegressor(n_estimators=50, learning_rate=0.1, max_depth=5, random_state=42)
```

All features normalized with `StandardScaler` fitted **only on training data** to prevent data leakage.

---

## Task Description

[SemEval-2026 Task 5](https://www.codabench.org/competitions/10877/) uses the **AmbiStory dataset** — 3,798 English-language samples from 1,899 five-sentence stories, each featuring a homonymous word with two distinct meanings.

**Input:** Story (precontext + ambiguous sentence + optional ending) + candidate word sense  
**Output:** Plausibility score in [1, 5]  
**Evaluation:** Spearman correlation (ρ) + Accuracy within standard deviation

Dataset split is **by homonym** — test/dev words never appear in training, making generalization challenging.

---

## Paper

**"Paradise at SemEval-2026 Task 5: On the Limitations of Surface-Level Features for Graded Word Sense Plausibility Prediction"**

*Published at SemEval-2026 (System Paper)*

**Abstract:** This paper demonstrates that surface-level lexical features, while interpretable, are insufficient for graded sense plausibility prediction without deep semantic representations. Our system achieves essentially random performance (Spearman ρ = −0.038), establishing an important negative result baseline for future work incorporating contextualized embeddings.

---

## Citation

```bibtex
@inproceedings{goyal2026paradise,
  title={Paradise at SemEval-2026 Task 5: On the Limitations of Surface-Level Features for Graded Word Sense Plausibility Prediction},
  author={Goyal, Dhruv and Gupta, Ishita and Bedi, Jatin},
  booktitle={Proceedings of the 20th International Workshop on Semantic Evaluation (SemEval-2026)},
  year={2026},
  organization={Association for Computational Linguistics}
}
```

---

## Future Work

Adding transformer-based contextualized embeddings as additional features—such as cosine similarity between BERT or RoBERTa representations of sense definitions and story contexts—could improve performance to 0.65–0.70 while retaining interpretability.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgments

We thank the organizers of SemEval-2026 Task 5 (Janosch Gehring, Michael Roth, Selina Meyer) for their work on the AmbiStory dataset and this shared task.

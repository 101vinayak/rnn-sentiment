# RNN Sentiment Classification (IMDb)

This project implements and evaluates RNN, LSTM, and Bidirectional LSTM (BiLSTM) architectures for sentiment classification on the IMDb movie review dataset. It explores the effects of architecture, activation function, optimizer, sequence length, and gradient clipping on model stability and performance.
---

## 1. Project Structure
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt


Repo Layout

├── data/
├── src/
│ ├── preprocess.py
│ ├── models.py
│ ├── train.py
│ ├── evaluate.py
│ └── utils.py
├── results/
│ ├── metrics.csv
│ └── plots/
├── report.pdf
├── requirements.txt
└── README.md
```
---

## 2. Environment Setup

**Instance:** EC2 t3.large

```bash
# clone or copy project folder to your EC2 instance
cd ~/rnn-sentiment

# create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# install dependencies
pip install -r requirements.txt
````

**Main dependencies**:

* torch
* numpy
* pandas
* scikit-learn
* nltk
* matplotlib
* tqdm



---

## 3. Data Preprocessing

Downloads, cleans, tokenizes, and pads sequences. Builds a 10k-word vocabulary and prepares fixed-length sequences of lengths 25, 50, and 100.

```bash
python src/preprocess.py \
  --data_dir data \
  --output_dir data/processed \
  --vocab_size 10000 \
  --seq_lens 25 50 100
```

**Expected output**:

```
[ok] Saved vocab -> data/processed/vocab.json (size=10000)
[ok] Saved train/test for seq_len=25,50,100
[DONE] Preprocessing complete.
```

**Sanity check**:

```bash
python - << 'PY'
import numpy as np, json
for L in [25, 50, 100]:
    d = np.load(f"data/processed/seq_len_{L}/train.npz")
    print(L, d["X"].shape, d["y"].shape, "pos_rate:", d["y"].mean())
print("vocab size:", len(json.load(open("data/processed/vocab.json"))))
PY
```

---

## 4. Model Architectures

* **Embedding layer**: 100-dimensional
* **Hidden layers**: 2 × 64 units
* **Dropout**: 0.3–0.5
* **Output**: Fully connected layer with sigmoid activation (binary classification)
* **Loss**: Binary cross-entropy

| Category          | Options               |
| ----------------- | --------------------- |
| Architecture      | RNN / LSTM / BiLSTM   |
| Activation        | ReLU / Tanh / Sigmoid |
| Optimizer         | Adam / RMSProp / SGD  |
| Sequence Length   | 25 / 50 / 100         |
| Gradient Clipping | Enabled / Disabled    |

---

## 5. Training a Single Model

Example: LSTM with ReLU, Adam optimizer, sequence length 50, gradient clipping enabled, 5 epochs.

```bash
python src/train.py \
  --architecture lstm \
  --activation relu \
  --optimizer adam \
  --seq_len 50 \
  --grad_clipping \
  --epochs 5
```

Logs are appended to `results/metrics.csv`.

---

## 6. Grid Search: Full Benchmark

Run all combinations of architecture, activation, optimizer, sequence length, and gradient clipping:

```bash
for arch in rnn lstm bilstm; do
  for act in relu tanh sigmoid; do
    for opt in adam rmsprop sgd; do
      for L in 25 50 100; do
        for clip in 0 1; do
          extra=""
          if [ $clip -eq 1 ]; then extra="--grad_clipping"; fi
          python src/train.py \
            --architecture $arch \
            --activation $act \
            --optimizer $opt \
            --seq_len $L \
            $extra \
            --epochs 5
        done
      done
    done
  done
done
```

---

## 7. Evaluation and Aggregation

After all runs complete:

```bash
python src/evaluate.py
```

Outputs:

* `results/plots/summary_table.csv` (ranked results)
* `loss_curve_best.png` / `loss_curve_worst.png`
* `acc_f1_vs_seq_len.png`

**Example best configuration**:

```
BiLSTM + ReLU + RMSProp + SeqLen=100 + GradClip=Yes
Accuracy: 0.808 | F1: 0.808 | Time/Epoch: 103s
```

---

## 8. Deep Analysis and Visualization

Generate all analysis plots:

```bash
python src/analyze_results.py --csv results/plots/summary_table.csv
```

Produces:

* Distribution plots: `analysis_dist_accuracy.png`, `analysis_dist_f1.png`
* By-factor summaries: `analysis_f1_by_model.png`, `analysis_f1_by_activation.png`, `analysis_f1_by_optimizer.png`
* Gradient clipping effects: `analysis_f1_by_clipping.png`, `analysis_clip_delta_by_model.png`
* Sequence length: `analysis_f1_vs_seqlen_by_model.png`
* Training time correlation: `analysis_f1_vs_time.png`
* Cross-factor heatmaps: `analysis_heat_f1_model_opt.png`, `analysis_heat_f1_opt_act.png`

---

## 9. Interpretation Summary

| Aspect            | Insight                                             |
| ----------------- | --------------------------------------------------- |
| Best Model        | BiLSTM + ReLU + RMSProp + clip=Yes + SeqLen=100     |
| Activation Trend  | ReLU ≈ Tanh ≫ Sigmoid                               |
| Optimizer Trend   | RMSProp ≈ Adam ≫ SGD                                |
| Gradient Clipping | Improves all models; critical for vanilla RNN       |
| Sequence Length   | 100 > 50 > 25                                       |
| Speed vs Quality  | Higher F1 ↔ longer epoch time (BiLSTM ≈ 100s/epoch) |

---

## 10. Quick Tests

### 10.1 Single-run test (sanity check)

```bash
python src/train.py \
  --architecture rnn \
  --activation tanh \
  --optimizer adam \
  --seq_len 25 \
  --epochs 1
```

Expected:

```
[ok] Model trained: RNN-tanh-adam-L25
Acc=0.68, F1=0.66
```

### 10.2 Model parameter counts

```bash
python src/models.py
```

Outputs:

```
rnn    -> 1,019,009 parameters
lstm   -> 1,075,841 parameters
bilstm -> 1,184,449 parameters
```

---

## 12. Outputs Overview

| File                            | Description                            |
| ------------------------------- | -------------------------------------- |
| results/metrics.csv             | Raw metrics for all training runs      |
| results/plots/summary_table.csv | Aggregated leaderboard                 |
| results/plots/*.png             | All generated figures                  |
| data/processed/                 | Tokenized and padded train/test splits |
| data/vocab.json                 | 10k most frequent tokens               |
| results/hardware.json           | Environment and hardware snapshot      |

---

## 13. Typical Workflow Summary

```bash
# 1. Setup environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Preprocess data
python src/preprocess.py \
  --data_dir data \
  --output_dir data/processed \
  --vocab_size 10000 \
  --seq_lens 25 50 100

# 3. Train one model or run grid search
python src/train.py --architecture lstm --activation relu \
  --optimizer rmsprop --seq_len 100 --grad_clipping

# 4. Aggregate results
python src/evaluate.py

# 5. Analyze and visualize
python src/analyze_results.py --csv results/plots/summary_table.csv

# 6. Review plots in results/plots/
```

---

## 14. GitHub Deployment

```bash
git init
git add -A
git commit -m "Initial commit: RNN Sentiment Project"
git remote add origin git@github.com:YOUR_USERNAME/rnn-sentiment.git
git push -u origin main
```

**.gitignore** recommendations:

```
.venv/
data/
results/models/
results/plots/*.png
*.pt
*.npz
```

---

## 16. Authors

Vinayak Dhruv

---

## 17. Institution & Environment

University of Maryland
EC2 t3.large (2 vCPU, 8 GB RAM, CPU-only)


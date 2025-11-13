# Comparative Analysis of RNN Architectures for Sentiment Classification

This repo implements and evaluates RNN/LSTM/BiLSTM models on the IMDb dataset with controlled variations:
- Activation: Sigmoid / ReLU / Tanh
- Optimizer: Adam / SGD / RMSProp
- Sequence length: 25 / 50 / 100
- Gradient clipping: on / off

## Quickstart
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

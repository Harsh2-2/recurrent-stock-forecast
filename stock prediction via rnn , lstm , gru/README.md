# Stock price prediction with RNN, LSTM, and GRU

This repository is a small **PyTorch** experiment that downloads historical equity data, enriches it with **technical indicators**, builds **sliding windows** of past days, and trains one of three **recurrent** architectures—**vanilla RNN**, **LSTM**, or **GRU**—to predict the next step’s **scaled closing price** (with results reported in **original price units** after inverse scaling).

---

## What this project does (high level)

1. **Download** daily OHLCV history for a configurable ticker (default **AAPL**) via [yfinance](https://github.com/ranaroussi/yfinance).
2. **Engineer features**: SMA, EMA, RSI, MACD, Bollinger bands, and simple returns, on top of raw OHLCV.
3. **Normalize** all selected columns together with `MinMaxScaler` from scikit-learn.
4. **Form sequences** of length 30: each input is 30 consecutive days × number of features; the target is the **first column** of the next row (the **`Close`** column in the feature matrix).
5. **Split** the timeline: first 80% of rows for training sequences, last 20% for test sequences (chronological, not shuffled).
6. **Train** with Adam and MSE loss in mini-batches, optionally on **GPU** if CUDA is available.
7. **Evaluate** on the held-out test window: RMSE, MAE, R², and an optional matplotlib plot of actual vs predicted **close** in dollar terms.

Pre-trained weight files may appear in the project root (for example `RNN_AAPL.pth`, `lstm_AAPL.pth`, `gru_AAPL.pth`). They are listed in `.gitignore` so they are not committed by default.

---

## Repository layout

| Path | Role |
|------|------|
| `requirements.txt` | Python dependencies (PyTorch, pandas, yfinance, `ta`, scikit-learn, matplotlib, etc.). |
| `src/main.py` | CLI entry: pick model type, ticker, and epochs; runs training then evaluation. |
| `src/dataloader.py` | `load_data(ticker, start_date, end_date)` — Yahoo Finance download wrapper. |
| `src/preprocessing.py` | Indicators, scaling, sequence creation, and train/test sequence split. |
| `src/models.py` | `RNNModel`, `LSTMModel`, `GRUModel` — PyTorch `nn.Module` definitions. |
| `src/train_rnn.py` | End-to-end RNN training loop and checkpoint save. |
| `src/train_lstm.py` | Same for LSTM. |
| `src/train_gru.py` | Same for GRU. |
| `src/evaluation.py` | Test-set metrics and plotting with inverse `MinMaxScaler` for the close column. |
| `src/explainibility.py` | Placeholder (currently empty). |
| `src/__init__.py` | Package marker (empty). |

---

## Dependencies and environment

- **Python**: 3.10+ recommended (the included local `.venv` on the author’s machine used **3.12**).
- **PyTorch**: install a build that matches your OS and whether you need **CUDA** ([pytorch.org](https://pytorch.org/get-started/locally/)). `requirements.txt` pins `torch>=2.0.0` but does not select CPU vs GPU wheels.

Install dependencies (from the project root):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## How to run

Imports use the **`src` package** (`from src.models import ...`), so run modules **from the project root directory** (the folder that contains the `src` folder).

**Recommended (CLI):**

```bash
cd "d:\stock prediction via rnn , lstm , gru"
python -m src.main --model lstm --ticker AAPL --epochs 50
```

Use `--model rnn`, `--model lstm`, or `--model gru`.

**Train a single architecture directly:**

```bash
python -m src.train_lstm
python -m src.train_rnn
python -m src.train_gru
```

**Smoke-test the downloader:**

```bash
python -m src.dataloader
```

---

## CLI arguments (`src/main.py`)

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | *(required)* | One of `lstm`, `gru`, `rnn`. |
| `--ticker` | `AAPL` | Yahoo Finance symbol. |
| `--epochs` | `50` | Number of training epochs. |

---

## Data pipeline details

### Download (`src/dataloader.py`)

- Default range: **2020-01-27** through **2025-01-01** (end date is exclusive in pandas/yfinance convention).
- Raises `ValueError` if no rows are returned.

### Features and target (`src/preprocessing.py`)

- **Indicators** (via `ta` and pandas): 20-day SMA, 20-day EMA, 14-day RSI, MACD line, 25-day Bollinger upper/lower, and **pct_change** returns on close.
- **Columns used** (in order):  
  `Close`, `Open`, `High`, `Low`, `Volume`, `SMA_20`, `EMA_20`, `RSI_14`, `MACD`, `BB_high`, `BB_low`, `Returns`.
- **Scaling**: `MinMaxScaler.fit_transform` on the full matrix so all features share the same normalization; the model predicts in scaled space.
- **Sequences**: length **30** (hardcoded in `train_test_split_sequences` when calling `create_sequence`, even though `seq_length` exists on the split function).
- **Target**: `create_sequence` sets `Y` from `data[i, 0]`, i.e. the **first column**, which is **`Close`** after column selection.

### Train/test split

- **80% / 20%** split on the **scaled** row sequence (not random: preserves time order).
- Training uses mini-batches of size **32** (default in each `train_*.py`).

### Models (`src/models.py`)

Each model:

- Stacks **`num_layers`** recurrent layers (default **2**).
- Uses **`hidden_size`** 64 by default.
- Takes the **last time step** output and maps it through a **linear** layer to a **single** scalar (predicted scaled close).
- Initializes hidden (and cell, for LSTM) states to **zeros** at every forward pass.

### Training defaults (`train_rnn.py`, `train_lstm.py`, `train_gru.py`)

| Hyperparameter | Default |
|----------------|---------|
| `seq_length` | 30 |
| `hidden_size` | 64 |
| `num_layers` | 2 |
| `batch_size` | 32 |
| `epochs` | 50 |
| `lr` | 0.001 |
| Optimizer | Adam |
| Loss | MSE (`nn.MSELoss`) |

Checkpoints:

- RNN: `RNN_{ticker}.pth`
- LSTM: `lstm_{ticker}.pth`
- GRU: `gru_{ticker}.pth`

(State dict only; you must rebuild the same model class and `load_state_dict` to load them.)

### Evaluation (`src/evaluation.py`)

- Runs the model on `X_test`, inverse-transforms predictions and labels by **padding with zeros** for non-close columns so the vector length matches the scaler’s expected **12** features, then reads **column 0** as the close price.
- Reports **RMSE**, **MAE**, and **R²** in **price units**.
- If `plot` is true, shows a matplotlib figure (blocking `plt.show()`).

---

## Important limitations (read before trusting outputs)

1. **Not financial advice** — This is an educational / research-style pipeline. Markets are non-stationary; past patterns do not guarantee future prices.
2. **Data leakage awareness** — Indicators use rolling windows; scaling is fit on the **entire** series before the temporal split in the current code path, which can **leak** information from the test period into the scaler. For rigorous backtesting you would typically fit the scaler **only on the training** segment (or use purged/rolling validation).
3. **Single-step prediction** — The target is the **next day’s** scaled close in sequence space, not a long horizon forecast.
4. **yfinance quirks** — Column layout for `yf.download` can vary (e.g. MultiIndex columns for a single ticker in some versions). If downloads fail or columns mismatch, adapt `load_data` / preprocessing accordingly.
5. **Explainability** — `src/explainibility.py` is empty; there is no integrated attention or SHAP-style analysis in this repo.

---

## Known implementation notes

These are useful if you are debugging or refactoring:

- **`src/main.py` and `evaluate_model`**: `evaluate_model` is defined as `evaluate_model(model, test_data, scaler, plot=True)`. The fourth positional argument in `main` is currently `args.ticker`, which is bound to **`plot`**, not a ticker name. A non-empty ticker string is truthy, so plotting stays on; the variable is simply misnamed at the call site. Prefer `evaluate_model(model, test_data, scaler, plot=True)` or pass `plot` by keyword.
- **`train_rnn.py` / `train_lstm.py` / `train_gru.py`**: After `return model, (X_test, Y_test), scaler`, there are lines that call `evaluate_model(..., device=device, ...)`. That code is **unreachable**, and `evaluate_model` does not accept **`device`** anyway. Evaluation is effectively done from **`main.py`** when using the CLI, or not at all when importing only the `train_*` functions.
- **`train_gru.py`**: The success message says `grui_{ticker}.pth` while the file written is `gru_{ticker}.pth` — typo in the print string only.
- **`preprocessing.train_test_split_sequences`**: The `seq_length` argument to the split function is not passed through to `create_sequence` (which always uses **30** in that call).

---

## Extending the project

- Add **validation** split and early stopping on validation loss.
- Fit **scaler** only on training rows, then transform test.
- Log curves to **TensorBoard** or save figures to disk instead of `plt.show()`.
- Fill **`explainibility.py`** (e.g. permutation importance on features, or gradient-based saliency on the last timestep).
- Compare models on the **same** random seed and report confidence intervals over multiple seeds.

---

## License

No license file is present in the repository. Add one if you plan to distribute or reuse the code.

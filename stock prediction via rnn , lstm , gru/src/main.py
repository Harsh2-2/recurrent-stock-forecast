# src/main.py
import argparse
import src
from src.train_lstm import train_lstm
from src.train_gru import train_gru
from src.train_rnn import train_rnn
from src.evaluation import evaluate_model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=["lstm", "gru", "rnn"], required=True)
    parser.add_argument("--ticker", type=str, default="AAPL")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    print(f"🚀 Starting training with {args.model.upper()} on {args.ticker} for {args.epochs} epochs...")

    if args.model == "lstm":
        model, test_data, scaler = train_lstm(ticker=args.ticker, epochs=args.epochs)
    elif args.model == "gru":
        model, test_data, scaler = train_gru(ticker=args.ticker, epochs=args.epochs)
    elif args.model == "rnn":
        model, test_data, scaler = train_rnn(ticker=args.ticker, epochs=args.epochs)

    print("✅ Training complete. Running evaluation...")
    evaluate_model(model, test_data, scaler, args.ticker)

if __name__ == "__main__":
    print("📌 main.py started!")   # <--- Debug line
    main()

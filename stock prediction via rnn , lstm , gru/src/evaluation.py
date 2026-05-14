import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Always select correct device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------
# Evaluate model on test data
# --------------------------
def evaluate_model(model, test_data, scaler, plot=True):
    X_test, Y_test = test_data
    model.eval()

    with torch.no_grad():
        preds = model(X_test.to(device)).squeeze().cpu().numpy()

    # Convert y_test to numpy (fix: lowercase y_test)
    Y_test = Y_test.cpu().numpy()

    # Inverse scaling (rebuild full feature vector to match scaler shape)
    preds_rescaled = scaler.inverse_transform(
        np.concatenate([preds.reshape(-1, 1), np.zeros((len(preds), X_test.shape[2] - 1))], axis=1)
    )[:, 0]

    y_rescaled = scaler.inverse_transform(
        np.concatenate([Y_test.reshape(-1, 1), np.zeros((len(Y_test), X_test.shape[2] - 1))], axis=1)
    )[:, 0]

    # Metrics
    rmse = np.sqrt(mean_squared_error(y_rescaled, preds_rescaled))
    mae = mean_absolute_error(y_rescaled, preds_rescaled)
    r2 = r2_score(y_rescaled, preds_rescaled)

    print(f"📊 Evaluation Results:")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE : {mae:.4f}")
    print(f"R²  : {r2:.4f}")

    # Plot
    if plot:
        plt.figure(figsize=(12, 6))
        plt.plot(y_rescaled, label="Actual Price", color="blue")
        plt.plot(preds_rescaled, label="Predicted Price", color="red")
        plt.title("Stock Price Prediction")
        plt.xlabel("Time")
        plt.ylabel("Price")
        plt.legend()
        plt.show()

    return rmse, mae, r2

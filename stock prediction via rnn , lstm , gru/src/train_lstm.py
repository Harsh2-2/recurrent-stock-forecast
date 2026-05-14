import torch 
import torch.nn as nn
import torch.optim as optim 
from src.models import LSTMModel
from src.dataloader import load_data
from src.preprocessing import preprocess_data
from src.evaluation import evaluate_model

 

def train_lstm( ticker="AAPL",
    seq_length=30,
    hidden_size=64,
    num_layers=2,
    batch_size=32,
    epochs=50,
    lr=0.001):

     # 1. Load raw stock data
    df = load_data(ticker)

    # 2. Preprocess (indicators, scaling, sequence split)
    X_train, Y_train, X_test, Y_test, scaler = preprocess_data(df, seq_len=seq_length)
    
    #convert array into tensors
    X_train=torch.tensor(X_train,dtype=torch.float32)
    Y_train=torch.tensor(Y_train,dtype=torch.float32)
    X_test=torch.tensor(X_test,dtype=torch.float32)
    Y_test=torch.tensor(Y_test,dtype=torch.float32)

     # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train, Y_train = X_train.to(device), Y_train.to(device)
    X_test, Y_test   = X_test.to(device), Y_test.to(device)


# model , optimizer 

     
    model=LSTMModel(input_size=X_train.shape[2],hidden_size=hidden_size,num_layers=num_layers).to(device)
    criterion = nn.MSELoss(reduction="mean")
    optimizer=optim.Adam(model.parameters(),lr=lr)

    model.train()
    for epoch in range(epochs):
        epoch_loss=0.00


        for i in range(0, len(X_train), batch_size):
            X_batch = X_train[i:i+batch_size]
            Y_batch = Y_train[i:i+batch_size]


            optimizer.zero_grad()
            outputs = model(X_batch).squeeze()
            loss = criterion(outputs, Y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / (len(X_train) // batch_size)
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}")

    # 6. Save model
    torch.save(model.state_dict(), f"lstm_{ticker}.pth")
    print(f"✅ Model saved as lstm_{ticker}.pth")

    return model, (X_test, Y_test), scaler

 # 7. Evaluate on test set
    evaluate_model(model, (X_test, Y_test), scaler, device=device, plot=True)



if __name__ == "__main__":
    train_lstm()



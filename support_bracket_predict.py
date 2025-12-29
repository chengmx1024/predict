import os
from pathlib import Path
from typing import Tuple, List, Dict

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SequenceDataset(Dataset):
    def __init__(self, sequences: np.ndarray, targets: np.ndarray):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        return self.sequences[idx], self.targets[idx]


class LSTMRegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        last_hidden = output[:, -1, :]
        return self.head(last_hidden)


def _pick_column(df: pd.DataFrame, options: List[str]) -> str:
    lowered = {str(c).lower(): c for c in df.columns}
    for opt in options:
        if opt in df.columns:
            return opt
        opt_lower = str(opt).lower()
        if opt_lower in lowered:
            return lowered[opt_lower]
    raise KeyError(f"Could not find any of {options} in columns: {df.columns.tolist()}")


def load_and_prepare(
    data_path: Path,
    product_col_name: str,
    window_size: int = 20,
    delay_days: int = 15,
    max_rows: int = 500,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler, StandardScaler, pd.DataFrame]:
    df = pd.read_csv(data_path, encoding="utf-8-sig")
    df = df.head(max_rows)

    date_col = _pick_column(df, ["date", "日期", "A"])
    raw_col = _pick_column(df, ["热轧卷板", "原材料价格", "B"])
    # 直接使用传入的产品列名，若不匹配则抛错
    if product_col_name not in df.columns:
        raise KeyError(f"Product column '{product_col_name}' not found in columns: {df.columns.tolist()}")

    df = df.rename(columns={date_col: "date", raw_col: "raw_price", product_col_name: "product_price"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    df["raw_price_delayed_15d"] = df["raw_price"].shift(delay_days)
    df["raw_change"] = df["raw_price"].pct_change().fillna(0)
    df["prod_change"] = df["product_price"].pct_change().fillna(0)
    df["raw_ma5"] = df["raw_price"].rolling(window=5, min_periods=1).mean()
    df["prod_ma5"] = df["product_price"].rolling(window=5, min_periods=1).mean()

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.bfill().ffill().fillna(0)

    features = df[["raw_price", "raw_price_delayed_15d", "product_price", "raw_change", "prod_change", "raw_ma5", "prod_ma5"]].values
    target = df[["product_price"]].values

    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    features_scaled = feature_scaler.fit_transform(features)
    target_scaled = target_scaler.fit_transform(target)

    sequences, targets = [], []
    for i in range(len(df) - window_size):
        window_x = features_scaled[i : i + window_size]
        window_y = target_scaled[i + window_size]
        sequences.append(window_x)
        targets.append(window_y)

    return np.array(sequences), np.array(targets), feature_scaler, target_scaler, df


def train_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    input_size: int,
    hidden_size: int = 64,
    num_layers: int = 2,
    lr: float = 1e-2,
    weight_decay: float = 1e-5,
    epochs: int = 300,
    patience: int = 30,
    clip_grad: float = 1.0,
) -> LSTMRegressor:
    model = LSTMRegressor(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers).to(device)
    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.8, patience=10, min_lr=1e-5, verbose=False)

    best_val = float("inf")
    best_state = None
    wait = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb).squeeze(-1)
            loss = criterion(preds, yb.squeeze(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad)
            optimizer.step()
            train_loss += loss.item() * len(xb)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb).squeeze(-1)
                loss = criterion(preds, yb.squeeze(-1))
                val_loss += loss.item() * len(xb)
        val_loss /= len(val_loader.dataset)

        scheduler.step(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = model.state_dict()
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_future(
    model: LSTMRegressor,
    feature_scaler: StandardScaler,
    target_scaler: StandardScaler,
    df: pd.DataFrame,
    window_size: int,
    delay_days: int = 15,
    horizon: int = 30,
) -> pd.DataFrame:
    model.eval()
    features = df[["raw_price", "raw_price_delayed_15d", "product_price", "raw_change", "prod_change", "raw_ma5", "prod_ma5"]].values
    features_scaled = feature_scaler.transform(features)
    window = features_scaled[-window_size:].copy()

    future_dates = []
    future_preds = []
    last_date = df["date"].iloc[-1]

    if len(df) >= delay_days:
        delayed_raw_price = df["raw_price"].iloc[-delay_days]
    else:
        delayed_raw_price = df["raw_price"].iloc[0]

    with torch.no_grad():
        for step in range(1, horizon + 1):
            input_tensor = torch.tensor(window[np.newaxis, :, :], dtype=torch.float32, device=device)
            pred_scaled = model(input_tensor).cpu().numpy()[0, 0]
            pred_value = target_scaler.inverse_transform([[pred_scaled]])[0, 0]

            next_date = last_date + pd.Timedelta(days=step)
            future_dates.append(next_date)
            future_preds.append(pred_value)

            next_raw = window[-1, 0]
            next_delayed_raw = delayed_raw_price
            next_raw_change = (pred_scaled - window[-1, 2]) / (abs(window[-1, 2]) + 1e-6)
            next_prod_ma = (window[-1, 5] + window[-1, 6] + pred_scaled) / 3
            next_row = np.array([next_raw, next_delayed_raw, pred_scaled, next_raw_change, next_raw_change, next_raw, next_prod_ma])
            window = np.vstack([window[1:], next_row])

    return pd.DataFrame({"date": future_dates, "predicted": future_preds})


def run_for_product(
    data_path: Path,
    product_col_name: str,
    window_size: int = 20,
    batch_size: int = 16,
    horizon: int = 30,
    delay_days: int = 15,
) -> Dict[str, object]:
    sequences, targets, feature_scaler, target_scaler, df = load_and_prepare(
        data_path, product_col_name=product_col_name, window_size=window_size, delay_days=delay_days
    )

    split_idx = int(len(sequences) * 0.8)
    train_ds = SequenceDataset(sequences[:split_idx], targets[:split_idx])
    val_ds = SequenceDataset(sequences[split_idx:], targets[split_idx:])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = train_model(train_loader, val_loader, input_size=sequences.shape[-1])

    model.eval()
    with torch.no_grad():
        all_preds_scaled = []
        for xb, _ in DataLoader(SequenceDataset(sequences, targets), batch_size=batch_size):
            xb = xb.to(device)
            preds = model(xb).cpu().numpy()
            all_preds_scaled.append(preds)
    all_preds_scaled = np.vstack(all_preds_scaled)
    predicted = target_scaler.inverse_transform(all_preds_scaled)

    df_hist = df.iloc[window_size : window_size + len(predicted)].copy()
    df_hist["predicted"] = predicted[:, 0]

    future_df = predict_future(
        model, feature_scaler, target_scaler, df, window_size=window_size, delay_days=delay_days, horizon=horizon
    )

    return {
        "model": model,
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
        "df_hist": df_hist,  # 包含列：date, product_price, predicted
        "future_df": future_df,  # 列：date, predicted
        "df": df,
    }


def main():
    data_path = Path("futures_data") / "支架预测.csv"
    window_size = 20
    batch_size = 16
    horizon = 30
    delay_days = 15

    # 两个产品列名
    products = ["镀镁铝锌支架", "热镀锌支架"]

    results = {}
    for prod in products:
        print(f"训练并预测：{prod}")
        results[prod] = run_for_product(
            data_path,
            product_col_name=prod,
            window_size=window_size,
            batch_size=batch_size,
            horizon=horizon,
            delay_days=delay_days,
        )

    # 合并输出（历史部分对齐）
    hist_left = results[products[0]]["df_hist"][["date", "product_price", "predicted"]].rename(
        columns={"product_price": f"{products[0]}", "predicted": f"{products[0]}_预测"}
    )
    hist_right = results[products[1]]["df_hist"][["date", "product_price", "predicted"]].rename(
        columns={"product_price": f"{products[1]}", "predicted": f"{products[1]}_预测"}
    )
    hist_merged = pd.merge(hist_left, hist_right, on="date", how="outer").sort_values("date")

    # 合并未来预测部分（只包含预测列）
    fut_left = results[products[0]]["future_df"].rename(columns={"predicted": f"{products[0]}_预测"})
    fut_right = results[products[1]]["future_df"].rename(columns={"predicted": f"{products[1]}_预测"})
    fut_merged = pd.merge(fut_left, fut_right, on="date", how="outer").sort_values("date")

    # 历史 + 未来
    full_output = pd.concat([hist_merged, fut_merged], ignore_index=True)

    output_dir = Path("data")
    os.makedirs(output_dir, exist_ok=True)
    output_path = output_dir / "bracket_predictions_lstm_v3.csv"
    full_output.to_csv(output_path, index=False)

    # 分别保存模型与缩放器
    import pickle

    for prod in products:
        model_path = output_dir / f"bracket_model_{prod}_lstm_v3.pth"
        scaler_path = output_dir / f"bracket_scalers_{prod}_lstm_v3.pkl"
        torch.save(results[prod]["model"].state_dict(), model_path)
        with open(scaler_path, "wb") as f:
            pickle.dump(
                {
                    "feature_scaler": results[prod]["feature_scaler"],
                    "target_scaler": results[prod]["target_scaler"],
                },
                f,
            )

    print(f"预测已保存到 {output_path}")
    print("模型与缩放器分别保存（按产品命名）")


if __name__ == "__main__":
    main()

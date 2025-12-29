import os
from pathlib import Path
from typing import List, Tuple, Dict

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


def build_features(df: pd.DataFrame, feature_cols: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    """Add change and ma5 columns for each raw feature and return full feature column list."""
    raw_cols = feature_cols
    chg_cols, ma_cols = [], []
    for col in raw_cols:
        chg_col = f"{col}_chg"
        ma_col = f"{col}_ma5"
        df[chg_col] = df[col].pct_change().fillna(0)
        df[ma_col] = df[col].rolling(window=5, min_periods=1).mean()
        chg_cols.append(chg_col)
        ma_cols.append(ma_col)
    df = df.replace([np.inf, -np.inf], np.nan).bfill().ffill().fillna(0)
    feature_list = raw_cols + chg_cols + ma_cols
    return df, feature_list


def load_and_prepare(
    data_path: Path,
    target_col: str,
    feature_cols: List[str],
    window_size: int = 15,
    max_rows: int = 400,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler, StandardScaler, pd.DataFrame, List[str]]:
    df = pd.read_csv(data_path, encoding="utf-8-sig")
    df = df.head(max_rows)

    date_col = _pick_column(df, ["date", "日期", "A"])
    df = df.rename(columns={date_col: "date"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    missing = [c for c in feature_cols + [target_col] if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")

    df, full_feature_cols = build_features(df, feature_cols)

    features = df[full_feature_cols].values
    target = df[[target_col]].values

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

    return np.array(sequences), np.array(targets), feature_scaler, target_scaler, df, full_feature_cols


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


def run_for_product(
    data_path: Path,
    target_col: str,
    feature_cols: List[str],
    window_size: int = 15,
    batch_size: int = 16,
    max_rows: int = 800,
) -> Dict[str, object]:
    sequences, targets, feature_scaler, target_scaler, df, full_feature_cols = load_and_prepare(
        data_path, target_col=target_col, feature_cols=feature_cols, window_size=window_size, max_rows=max_rows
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

    df_pred = df.iloc[window_size : window_size + len(predicted)].copy()
    df_pred[f"{target_col}_pred"] = predicted[:, 0]

    return {
        "model": model,
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
        "df_pred": df_pred,
        "full_feature_cols": full_feature_cols,
    }


def main():
    data_path = Path("futures_data") / "电缆预测.csv"
    window_size = 15
    batch_size = 16

    # 铜缆：B-G 原材料
    copper_features = ["铜线", "交联聚乙烯", "铜带", "聚丙烯填充绳", "无纺布包带", "聚氯乙烯"]
    # 铝缆：C-H 原材料（交联聚乙烯至铝）
    aluminum_features = ["交联聚乙烯", "铜带", "聚丙烯填充绳", "无纺布包带", "聚氯乙烯", "铝"]

    results = {}
    results["铜缆"] = run_for_product(
        data_path,
        target_col="铜缆",
        feature_cols=copper_features,
        window_size=window_size,
        batch_size=batch_size,
    )
    results["铝缆"] = run_for_product(
        data_path,
        target_col="铝缆",
        feature_cols=aluminum_features,
        window_size=window_size,
        batch_size=batch_size,
    )

    df_left = results["铜缆"]["df_pred"][["date", "铜缆", "铜缆_pred"]]
    df_right = results["铝缆"]["df_pred"][["date", "铝缆", "铝缆_pred"]]
    merged = pd.merge(df_left, df_right, on="date", how="outer").sort_values("date")

    output_dir = Path("data")
    os.makedirs(output_dir, exist_ok=True)
    output_path = output_dir / "cable_predictions_lstm.csv"
    merged.to_csv(output_path, index=False)

    # 保存模型与缩放器
    import pickle

    for prod in ["铜缆", "铝缆"]:
        model_path = output_dir / f"cable_model_{prod}_lstm.pth"
        scaler_path = output_dir / f"cable_scalers_{prod}_lstm.pkl"
        torch.save(results[prod]["model"].state_dict(), model_path)
        with open(scaler_path, "wb") as f:
            pickle.dump(
                {
                    "feature_scaler": results[prod]["feature_scaler"],
                    "target_scaler": results[prod]["target_scaler"],
                    "feature_cols": results[prod]["full_feature_cols"],
                },
                f,
            )

    print(f"预测已保存到 {output_path}")


if __name__ == "__main__":
    main()

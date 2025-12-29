
from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
import numpy as np
import csv
import os
import pickle
from pathlib import Path
from typing import List, Tuple, Dict
import pandas as pd  # 数据处理库
from numpy.random import default_rng
import threading
import time
import sys
import subprocess

app = Flask(__name__)
CORS(app)

# 全局启动标志：确保初始化流程只执行一次
_initialization_done = False

# LSTM 回归模型定义（来自component_lstm_predict_v3.py）
class LSTMRegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        last_hidden = output[:, -1, :]
        return self.head(last_hidden)

# 全局变量存储模型和标准化器
model = None
feature_scaler = None
target_scaler = None
product_options = []
feature_fields = []
product_details = []
data_file_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'count_with_category_number.csv')
window_size = 20  # 滑动窗口大小
historical_data = None  # 存储历史数据用于构建序列

# 支架模型（镀镁铝锌支架 / 热镀锌支架）
BRACKET_PRODUCTS = ["镀镁铝锌支架", "热镀锌支架"]
bracket_models = {
    # '产品列名': {
    #   'model': LSTMRegressor,
    #   'feature_scaler': StandardScaler,
    #   'target_scaler': StandardScaler
    # }
}

# 电缆模型（铜缆 / 铝缆）
CABLE_PRODUCTS = {
    "铜缆": ["铜线", "交联聚乙烯", "铜带", "聚丙烯填充绳", "无纺布包带", "聚氯乙烯"],
    "铝缆": ["交联聚乙烯", "铜带", "聚丙烯填充绳", "无纺布包带", "聚氯乙烯", "铝"],
}
CABLE_WINDOW_SIZE = 15
cable_models = {
    # '铜缆' / '铝缆': {
    #   'model': LSTMRegressor,
    #   'feature_scaler': StandardScaler,
    #   'target_scaler': StandardScaler,
    #   'feature_cols': List[str]
    # }
}


def _pick_column(df, options):
    """在列名中匹配给定候选（不区分大小写）。"""
    lowered = {str(c).lower(): c for c in df.columns}
    for opt in options:
        if opt in df.columns:
            return opt
        opt_lower = str(opt).lower()
        if opt_lower in lowered:
            return lowered[opt_lower]
    raise KeyError(f"未找到列，候选: {options}, 实际: {df.columns.tolist()}")


def _build_cable_features(df: pd.DataFrame, feature_cols: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    """为电缆原材料特征生成 pct_change 与 ma5 列，返回带新特征的 df 与完整特征列顺序。"""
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


def _build_bracket_features(df, product_col_name: str, delay_days: int = 60):
    """根据支架CSV生成与训练一致的特征矩阵（未缩放）。
    列映射：日期列、原材料列=热轧卷板，产品列=传入列名。
    生成列：raw_price, raw_price_delayed_60d, product_price, raw_change, prod_change, raw_ma5, prod_ma5
    """
    date_col = _pick_column(df, ["date", "日期", "A"])
    raw_col = _pick_column(df, ["热轧卷板", "原材料价格", "B"])
    if product_col_name not in df.columns:
        raise KeyError(f"产品列未找到: {product_col_name}")

    df = df.rename(columns={date_col: "date", raw_col: "raw_price", product_col_name: "product_price"})
    df["date"] = pd.to_datetime(df["date"])  # 确保日期类型
    df = df.sort_values("date").reset_index(drop=True)

    df["raw_price_delayed_60d"] = df["raw_price"].shift(delay_days)
    df["raw_change"] = df["raw_price"].pct_change().fillna(0)
    df["prod_change"] = df["product_price"].pct_change().fillna(0)
    df["raw_ma5"] = df["raw_price"].rolling(window=5, min_periods=1).mean()
    df["prod_ma5"] = df["product_price"].rolling(window=5, min_periods=1).mean()

    df = df.replace([np.inf, -np.inf], np.nan).bfill().ffill().fillna(0)

    features = df[["raw_price", "raw_price_delayed_60d", "product_price", "raw_change", "prod_change", "raw_ma5", "prod_ma5"]].values
    return df, features


def build_window_from_history(latest_poly_price: float = None):
    """基于历史csv构建预测窗口，可选追加一条最新原材料价格记录。"""
    data_path = Path(__file__).resolve().parent.parent / 'futures_data' / '组件预测.csv'
    if not data_path.exists():
        raise FileNotFoundError(f"未找到历史数据文件: {data_path}")

    df = pd.read_csv(data_path, encoding='utf-8-sig')

    # 自动识别列
    date_col = _pick_column(df, ['date', '日期', 'A'])
    raw_col = _pick_column(df, ['多晶硅', '原材料多晶硅价格', 'B'])
    comp_col = _pick_column(df, ['组件', '产品组件价格', 'C'])

    df = df.rename(columns={date_col: 'date', raw_col: 'poly_price', comp_col: 'component_price'})
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)

    if latest_poly_price is not None:
        # 追加一条新记录：日期为最后日期+1天，组件价格沿用最后一条（缺失则前填充）
        last_date = df['date'].iloc[-1]
        last_comp = df['component_price'].iloc[-1]
        new_row = pd.DataFrame({
            'date': [last_date + pd.Timedelta(days=1)],
            'poly_price': [latest_poly_price],
            'component_price': [last_comp]
        })
        df = pd.concat([df, new_row], ignore_index=True)

    # 特征工程与训练一致
    df['poly_price_delayed_60d'] = df['poly_price'].shift(60)
    df['poly_change'] = df['poly_price'].pct_change().fillna(0)
    df['comp_change'] = df['component_price'].pct_change().fillna(0)
    df['comp_ma5'] = df['component_price'].rolling(window=5, min_periods=1).mean()
    df['poly_ma5'] = df['poly_price'].rolling(window=5, min_periods=1).mean()

    df = df.replace([np.inf, -np.inf], np.nan).bfill().ffill().fillna(0)

    features = df[['poly_price', 'poly_price_delayed_60d', 'component_price', 'poly_change', 'comp_change', 'poly_ma5', 'comp_ma5']].values

    if len(features) < window_size:
        # 数据不足时，复制最后一行填充
        last_row = features[-1]
        pad_count = window_size - len(features)
        features = np.vstack([features, np.repeat(last_row[None, :], pad_count, axis=0)])

    # 取最后 window_size 行
    window = features[-window_size:]
    window_scaled = feature_scaler.transform(window)
    return window_scaled.reshape(1, window_size, -1)


def build_bracket_window(product_col_name: str, latest_raw_price: float | None = None, delay_days: int = 60):
    """基于支架CSV构建模型需要的窗口，并可用最新原材料价格替换最后一行。
    注意：缩放在外部使用对应产品的 feature_scaler 完成。
    """
    data_path = Path(__file__).resolve().parent.parent / 'futures_data' / '支架预测.csv'
    if not data_path.exists():
        raise FileNotFoundError(f"未找到历史数据文件: {data_path}")

    df = pd.read_csv(data_path, encoding='utf-8-sig')
    df, features = _build_bracket_features(df, product_col_name=product_col_name, delay_days=delay_days)

    # 若提供最新原材料价格，则在末尾追加一行记录（日期+1，产品价格沿用最后值）后重算特征
    if latest_raw_price is not None:
        last_date = df['date'].iloc[-1]
        last_prod = df['product_price'].iloc[-1]
        new_row = pd.DataFrame({
            'date': [last_date + pd.Timedelta(days=1)],
            'raw_price': [float(latest_raw_price)],
            'product_price': [float(last_prod)],
        })
        df = pd.concat([df[['date', 'raw_price', 'product_price']], new_row], ignore_index=True)
        # 追加后重构全部特征列
        df["raw_price_delayed_60d"] = df["raw_price"].shift(delay_days)
        df["raw_change"] = df["raw_price"].pct_change().fillna(0)
        df["prod_change"] = df["product_price"].pct_change().fillna(0)
        df["raw_ma5"] = df["raw_price"].rolling(window=5, min_periods=1).mean()
        df["prod_ma5"] = df["product_price"].rolling(window=5, min_periods=1).mean()
        df = df.replace([np.inf, -np.inf], np.nan).bfill().ffill().fillna(0)
        features = df[["raw_price", "raw_price_delayed_60d", "product_price", "raw_change", "prod_change", "raw_ma5", "prod_ma5"]].values

    # 数据不足时填充
    if len(features) < window_size:
        last_row = features[-1]
        pad_count = window_size - len(features)
        features = np.vstack([features, np.repeat(last_row[None, :], pad_count, axis=0)])

    # 取最后窗口
    window_unscaled = features[-window_size:]
    return window_unscaled.reshape(1, window_size, -1)


def build_cable_window(product: str, latest_raw: Dict[str, float]):
    """基于电缆历史数据构建窗口，并将最新输入的原材料价格追加到末尾后重算特征。"""
    data_path = Path(__file__).resolve().parent.parent / 'futures_data' / '电缆预测.csv'
    if not data_path.exists():
        raise FileNotFoundError(f"未找到历史数据文件: {data_path}")

    if product not in CABLE_PRODUCTS:
        raise KeyError(f"未知产品: {product}")

    df = pd.read_csv(data_path, encoding='utf-8-sig')
    date_col = _pick_column(df, ['date', '日期', 'A'])
    df = df.rename(columns={date_col: 'date'})
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)

    feature_cols = CABLE_PRODUCTS[product]
    target_col = product

    missing = [c for c in feature_cols + [target_col] if c not in df.columns]
    if missing:
        raise KeyError(f"缺少列: {missing}")

    # 追加一行最新原材料，目标价格沿用最后一条
    last_date = df['date'].iloc[-1]
    last_target = df[target_col].iloc[-1]
    new_row = {col: df[col].iloc[-1] for col in df.columns}
    new_row.update(latest_raw)
    new_row['date'] = last_date + pd.Timedelta(days=1)
    new_row[target_col] = last_target
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    df, full_feature_cols = _build_cable_features(df, feature_cols)

    # 使用保存的特征列顺序（来自缩放器文件）
    scaler_feature_cols = cable_models[product]['feature_cols']
    for col in scaler_feature_cols:
        if col not in df.columns:
            raise KeyError(f"特征列缺失: {col}")

    features = df[scaler_feature_cols].values

    if len(features) < CABLE_WINDOW_SIZE:
        last_row = features[-1]
        pad = CABLE_WINDOW_SIZE - len(features)
        features = np.vstack([features, np.repeat(last_row[None, :], pad, axis=0)])

    window_unscaled = features[-CABLE_WINDOW_SIZE:]
    scaled = cable_models[product]['feature_scaler'].transform(window_unscaled)
    return scaled.reshape(1, CABLE_WINDOW_SIZE, -1)


def rule_based_price(latest_poly_price: float) -> float:
    """组件规则价：保留原逻辑（多晶硅 60 天延迟）。"""
    data_path = Path(__file__).resolve().parent.parent / 'futures_data' / '组件预测.csv'
    if not data_path.exists():
        raise FileNotFoundError(f"未找到历史数据文件: {data_path}")

    df = pd.read_csv(data_path, encoding='utf-8-sig')
    raw_col = _pick_column(df, ['多晶硅', '原材料多晶硅价格', 'B'])
    poly = df[raw_col].astype(float).tolist()

    poly.insert(0, float(latest_poly_price))

    delayed_price = poly[61] if len(poly) > 60 else poly[0]
    tail = poly[:5]
    avg = float(np.mean(tail)) if tail else 0.0
    slope = -float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail) >= 2 else 0.0
    print("tail:", tail)
    print("-------avg:-------", avg)
    print("-------slope:-------", slope)
    mean_factor = 1.0 + 2 * (slope / (avg if abs(avg) > 1e-6 else 1e-6))
    print("-------mean_factor:-------", mean_factor)
    rng = default_rng()
    random_factor = float(rng.normal(loc=mean_factor, scale=0.02))

    price = delayed_price * random_factor / 52000.0 * 0.62
    if not np.isfinite(price):
        return 0.0
    return max(price, 0.0)


def rule_based_bracket(latest_raw_price: float, factor: float = 1.7, delay_days: int = 15) -> float:
    """支架规则价：基于热轧卷板，15 天延迟，尾部 5 天斜率/均值调整，乘以给定系数。

    Excel 公式对应：
    =IFERROR(OFFSET(B2,15,0) * NORM.INV(RAND(), 1 + 0.1*(SLOPE(B2:B6,ROW(B2:B6))/AVERAGE(B2:B6)), 0.02) * factor, 0)
    """
    data_path = Path(__file__).resolve().parent.parent / 'futures_data' / '支架预测.csv'
    if not data_path.exists():
        raise FileNotFoundError(f"未找到历史数据文件: {data_path}")

    df = pd.read_csv(data_path, encoding='utf-8-sig')
    raw_col = _pick_column(df, ['热轧卷板', '原材料价格', 'B'])
    raw_list = df[raw_col].astype(float).tolist()

    # 在前面插入最新输入价格
    raw_list.insert(0, float(latest_raw_price))

    delayed_price = raw_list[delay_days + 1] if len(raw_list) > delay_days else raw_list[0]
    tail = raw_list[:5]
    avg = float(np.mean(tail)) if tail else 0.0
    slope = -float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail) >= 2 else 0.0

    mean_factor = 1.0 + 2 * (slope / (avg if abs(avg) > 1e-6 else 1e-6))
    rng = default_rng()
    random_factor = float(rng.normal(loc=mean_factor, scale=0.02))

    price = delayed_price * random_factor * factor
    if not np.isfinite(price):
        return 0.0
    return max(price, 0.0)


def _rule_term(values: List[float], latest_value: float, delay_days: int, rng) -> float:
    """单列规则项：插入最新值、取延迟价、按斜率/均值生成随机系数。"""
    series = [float(v) for v in values]
    series.insert(0, float(latest_value))

    delayed_price = series[delay_days + 1] if len(series) > delay_days else series[0]
    tail = series[:5]
    avg = float(np.mean(tail)) if tail else 0.0
    slope = -float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail) >= 2 else 0.0

    mean_factor = 1.0 + 2 * (slope / (avg if abs(avg) > 1e-6 else 1e-6))
    random_factor = float(rng.normal(loc=mean_factor, scale=0.02))

    price = delayed_price * random_factor
    if not np.isfinite(price):
        return 0.0
    return price


def rule_based_cable_copper(latest_raw: Dict[str, float], delay_days: int = 15) -> float:
    """电缆规则价（铜缆）：按 Excel 公式对 B-G 列分别计算并求和。"""
    data_path = Path(__file__).resolve().parent.parent / 'futures_data' / '电缆预测.csv'
    if not data_path.exists():
        raise FileNotFoundError(f"未找到历史数据文件: {data_path}")

    df = pd.read_csv(data_path, encoding='utf-8-sig')
    columns = ["铜线", "交联聚乙烯", "铜带", "聚丙烯填充绳", "无纺布包带", "聚氯乙烯"]
    coeffs = [
        214.58 / 85000 * 0.75,
        214.58 / 12000 * 0.02,
        214.58 / 83430 * 0.02,
        214.58 / 4880 * 0.07,
        214.58 / 7630 * 0.07,
        214.58 / 10000 * 0.07,
    ]

    rng = default_rng()
    total = 0.0
    for col, coef in zip(columns, coeffs):
        col_name = _pick_column(df, [col])
        series = df[col_name].astype(float).tolist()
        latest_val = latest_raw.get(col, series[-1] if series else 0.0)
        term_price = _rule_term(series, latest_val, delay_days, rng)
        total += term_price * coef

    return max(float(total), 0.0)


def rule_based_cable_aluminum(latest_raw: Dict[str, float], delay_days: int = 15) -> float:
    """电缆规则价（铝缆）：按 Excel 公式对 C-H 列分别计算并求和。"""
    data_path = Path(__file__).resolve().parent.parent / 'futures_data' / '电缆预测.csv'
    if not data_path.exists():
        raise FileNotFoundError(f"未找到历史数据文件: {data_path}")

    df = pd.read_csv(data_path, encoding='utf-8-sig')
    columns = ["交联聚乙烯", "铜带", "聚丙烯填充绳", "无纺布包带", "聚氯乙烯", "铝"]
    coeffs = [
        50.37 / 14080 * 0.45,
        50.37 / 83430 * 0.05,
        50.37 / 7860 * 0.05,
        50.37 / 7630 * 0.05,
        50.37 / 10000 * 0.25,
        50.37 / 24500 * 0.5,
    ]

    rng = default_rng()
    total = 0.0
    for col, coef in zip(columns, coeffs):
        col_name = _pick_column(df, [col])
        series = df[col_name].astype(float).tolist()
        latest_val = latest_raw.get(col, series[-1] if series else 0.0)
        term_price = _rule_term(series, latest_val, delay_days, rng)
        total += term_price * coef

    return max(float(total), 0.0)


def mix_price(rule_price: float, lstm_price: float, weight_rule: float = 0.5) -> float:
    """将规则结果与LSTM结果按权重混合，默认各占50%。"""
    weight_rule = float(weight_rule)
    weight_lstm = 1.0 - weight_rule
    mixed = weight_rule * float(rule_price) + weight_lstm * float(lstm_price)
    # 保证非负
    return max(float(mixed), 0.0)

def _get_last_poly_price() -> float:
    """读取历史数据中的最新原材料价格（多晶硅）。"""
    data_path = Path(__file__).resolve().parent.parent / 'futures_data' / '组件预测.csv'
    if not data_path.exists():
        raise FileNotFoundError(f"未找到历史数据文件: {data_path}")
    df = pd.read_csv(data_path, encoding='utf-8-sig')
    raw_col = _pick_column(df, ['多晶硅', '原材料多晶硅价格', 'B'])
    return float(df[raw_col].astype(float).iloc[-1])

def load_model():
    global model, feature_scaler, target_scaler
    try:
        print("正在加载LSTM模型...")
        model_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'model_lstm_v3.pth')
        scaler_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'scalers_lstm_v3.pkl')
        
        # 加载缩放器
        with open(scaler_path, 'rb') as f:
            scalers = pickle.load(f)
            feature_scaler_ = scalers['feature_scaler']
            target_scaler_ = scalers['target_scaler']
        
        # 模型参数（与训练时一致）
        input_size = 7  # poly_price, poly_price_delayed_60d, component_price, poly_change, comp_change, poly_ma5, comp_ma5
        hidden_size = 64
        num_layers = 2
        dropout = 0.2
        
        model_ = LSTMRegressor(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout)
        model_.load_state_dict(torch.load(model_path, map_location='cpu'))
        model_.eval()
        
        print("LSTM模型加载成功！")
        model = model_
        feature_scaler = feature_scaler_
        target_scaler = target_scaler_
        return True
    except Exception as e:
        print(f"模型加载失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def load_bracket_models():
    """加载两个支架产品的模型与缩放器。"""
    global bracket_models
    try:
        data_dir = Path(__file__).resolve().parent.parent / 'data'
        for prod in BRACKET_PRODUCTS:
            model_path = data_dir / f"bracket_model_{prod}_lstm_v3.pth"
            scaler_path = data_dir / f"bracket_scalers_{prod}_lstm_v3.pkl"
            if not model_path.exists() or not scaler_path.exists():
                print(f"支架模型文件缺失: {prod}")
                continue
            with open(scaler_path, 'rb') as f:
                scalers = pickle.load(f)
                feature_scaler_ = scalers['feature_scaler']
                target_scaler_ = scalers['target_scaler']

            input_size = 7
            model_ = LSTMRegressor(input_size=input_size, hidden_size=64, num_layers=2, dropout=0.2)
            model_.load_state_dict(torch.load(model_path, map_location='cpu'))
            model_.eval()

            bracket_models[prod] = {
                'model': model_,
                'feature_scaler': feature_scaler_,
                'target_scaler': target_scaler_,
            }
        print("支架模型加载完成: ", list(bracket_models.keys()))
        return True if bracket_models else False
    except Exception as exc:
        print(f"加载支架模型失败: {exc}")
        import traceback
        traceback.print_exc()
        return False


def load_cable_models():
    """加载铜缆/铝缆模型与缩放器。"""
    global cable_models
    try:
        data_dir = Path(__file__).resolve().parent.parent / 'data'
        for prod in CABLE_PRODUCTS.keys():
            model_path = data_dir / f"cable_model_{prod}_lstm.pth"
            scaler_path = data_dir / f"cable_scalers_{prod}_lstm.pkl"
            if not model_path.exists() or not scaler_path.exists():
                print(f"电缆模型文件缺失: {prod}")
                continue
            with open(scaler_path, 'rb') as f:
                scalers = pickle.load(f)
                feature_scaler_ = scalers['feature_scaler']
                target_scaler_ = scalers['target_scaler']
                feature_cols_ = scalers.get('feature_cols')
                if feature_cols_ is None:
                    raise KeyError("缩放器文件缺少 feature_cols")

            model_ = LSTMRegressor(input_size=len(feature_cols_), hidden_size=64, num_layers=2, dropout=0.2)
            model_.load_state_dict(torch.load(model_path, map_location='cpu'))
            model_.eval()

            cable_models[prod] = {
                'model': model_,
                'feature_scaler': feature_scaler_,
                'target_scaler': target_scaler_,
                'feature_cols': feature_cols_,
            }
        print("电缆模型加载完成: ", list(cable_models.keys()))
        return True if cable_models else False
    except Exception as exc:
        print(f"加载电缆模型失败: {exc}")
        import traceback
        traceback.print_exc()
        return False

def load_form_metadata():
    """读取CSV表头与产品选项供前端构建表单"""
    global product_options, feature_fields, product_details
    if product_options and feature_fields and product_details:
        return True
    if not os.path.exists(data_file_path):
        raise FileNotFoundError(f"未找到数据文件: {data_file_path}")
    try:
        with open(data_file_path, newline='', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            headers = reader.fieldnames
            if not headers or len(headers) < 3:
                raise ValueError('数据表头信息不足')
            feature_fields = headers[2:-1] or []
            products_map = {}
            for row in reader:
                product_name = (row.get(headers[0], '') or '').strip()
                category_raw = (row.get(headers[1], '') or '').strip()
                if not category_raw:
                    continue
                try:
                    category_value = int(float(category_raw))
                except ValueError:
                    category_value = category_raw
                if category_value in products_map:
                    continue
                defaults = {}
                required_fields = []
                for field in feature_fields:
                    raw_val = (row.get(field, '') or '').strip()
                    try:
                        num_value = float(raw_val) if raw_val else 0.0
                    except ValueError:
                        num_value = 0.0
                    defaults[field] = num_value
                    if num_value != 0:
                        required_fields.append(field)
                products_map[category_value] = {
                    'value': category_value,
                    'label': product_name or f'类别 {category_value}',
                    'features': required_fields,
                    'defaults': defaults
                }
            product_details = sorted(
                products_map.values(),
                key=lambda item: (0, item['value']) if isinstance(item['value'], (int, float)) else (1, str(item['value']))
            )
            product_options = [
                {
                    'label': item['label'],
                    'value': item['value']
                }
                for item in product_details
            ]
        return True
    except Exception as exc:
        print(f"加载表单配置失败: {exc}")
        raise


@app.route('/api/predict', methods=['POST'])
def predict_api():
    """接收前端数据并返回电缆价格预测结果（基于LSTM模型）"""
    try:
        data = request.json
        print(f"收到预测请求: {data}")
        if model is None or feature_scaler is None or target_scaler is None:
            return jsonify({'success': False, 'message': '模型未加载，请稍后重试'}), 500
        
        latest_poly_price = None
        if data and 'poly_price' in data:
            raw_price = data.get('poly_price', None)
            print(f"前端提供的原材料价格: {raw_price}")
            if raw_price is not None and raw_price != "":
                try:
                    latest_poly_price = float(raw_price)
                except ValueError as value_error:
                    return jsonify({'success': False, 'message': f'数据格式错误: {value_error}'}), 400

        print(f"最新原材料价格: {latest_poly_price}")
        # 计算规则与LSTM两路结果，并做50/50混合
        try:
            # 构建窗口：若提供最新原材料价格，则把该价格作为最新一行加入窗口
            window = build_window_from_history(latest_poly_price if latest_poly_price else None)
        except Exception as exc:
            print(f"构建历史窗口失败: {exc}")
            import traceback
            traceback.print_exc()
            return jsonify({'success': False, 'message': f'读取历史数据失败: {exc}'}), 500

        # LSTM 预测
        window_tensor = torch.FloatTensor(window)
        with torch.no_grad():
            prediction_scaled = model(window_tensor)
            prediction = target_scaler.inverse_transform(prediction_scaled.cpu().numpy())
            lstm_value = float(prediction[0, 0])

        print(f"LSTM预测结果: {lstm_value}")

        # 规则预测：优先使用前端输入的最新原材料价格；如未提供则使用历史中最新的原材料价格
        try:
            rule_input_price = latest_poly_price if latest_poly_price is not None and latest_poly_price != 0.0 else _get_last_poly_price()
            rule_value = rule_based_price(rule_input_price)
        except Exception as exc:
            print(f"规则公式计算失败: {exc}")
            import traceback
            traceback.print_exc()
            # 若规则失败，退回仅使用 LSTM 结果
            mixed_value = lstm_value
        else:
            print(f"规则公式预测结果: {rule_value}")
            mixed_value = mix_price(rule_value, lstm_value, weight_rule=0.5)

        print(f"混合预测结果(50/50): {mixed_value}")
        return jsonify({'success': True, 'prediction': round(mixed_value, 2), 'message': '预测成功', 'unit': '元/W'})
    except Exception as e:
        print(f"预测错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'message': f'预测失败: {str(e)}'}), 500


@app.route('/api/bracket/predict', methods=['POST'])
def bracket_predict_api():
    """输入热轧卷板价格，预测镀镁铝锌支架与热镀锌支架价格（LSTM）。"""
    try:
        data = request.json or {}
        # 接受两种键名：raw_price 或 中文列名 热轧卷板
        raw_price = data.get('raw_price', data.get('热轧卷板', None))
        if raw_price is None or raw_price == "":
            return jsonify({'success': False, 'message': '缺少热轧卷板价格(raw_price)'}), 400
        try:
            latest_raw_price = float(raw_price)
        except ValueError:
            return jsonify({'success': False, 'message': '原材料价格格式错误'}), 400

        if not bracket_models:
            return jsonify({'success': False, 'message': '支架模型未加载'}), 500

        predictions = {}
        factor_map = {"镀镁铝锌支架": 1.7, "热镀锌支架": 1.91}
        for prod, pack in bracket_models.items():
            window_unscaled = build_bracket_window(prod, latest_raw_price)
            # 缩放
            ws = pack['feature_scaler'].transform(window_unscaled.reshape(window_size, -1)).reshape(1, window_size, -1)
            # 预测
            with torch.no_grad():
                pred_scaled = pack['model'](torch.FloatTensor(ws))
                lstm_value = pack['target_scaler'].inverse_transform(pred_scaled.cpu().numpy())[0, 0]
            # 规则价
            factor = factor_map.get(prod, 1.0)
            rule_value = rule_based_bracket(latest_raw_price, factor=factor, delay_days=15)
            mixed_value = mix_price(rule_value, lstm_value, weight_rule=0.5)
            predictions[prod] = round(float(mixed_value), 2)

        return jsonify({'success': True, 'predictions': predictions, 'unit': '元/t'})
    except Exception as e:
        print(f"支架预测错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'message': f'支架预测失败: {str(e)}'}), 500


@app.route('/api/cable/predict', methods=['POST'])
def cable_predict_api():
    """输入 B-H 原材料价格，预测铜缆与铝缆价格（使用 cable_lstm_predict.py 训练的模型）。"""
    try:
        data = request.json or {}
        required_keys = ["铜线", "交联聚乙烯", "铜带", "聚丙烯填充绳", "无纺布包带", "聚氯乙烯", "铝"]
        missing = [k for k in required_keys if k not in data]
        if missing:
            return jsonify({'success': False, 'message': f'缺少字段: {missing}'}), 400

        latest_raw = {}
        for k in required_keys:
            try:
                latest_raw[k] = float(data[k])
            except (TypeError, ValueError):
                return jsonify({'success': False, 'message': f'字段 {k} 需要数值'}) , 400

        if not cable_models:
            return jsonify({'success': False, 'message': '电缆模型未加载'}), 500

        predictions = {}
        for prod in CABLE_PRODUCTS.keys():
            window_scaled = build_cable_window(prod, latest_raw)
            with torch.no_grad():
                pred_scaled = cable_models[prod]['model'](torch.FloatTensor(window_scaled))
                pred_value = cable_models[prod]['target_scaler'].inverse_transform(pred_scaled.cpu().numpy())[0, 0]

            # 规则价（按产品公式），失败则退回仅用 LSTM
            try:
                if prod == "铜缆":
                    rule_value = rule_based_cable_copper(latest_raw, delay_days=15)
                else:
                    rule_value = rule_based_cable_aluminum(latest_raw, delay_days=15)
            except Exception as exc:
                print(f"规则公式计算失败({prod}): {exc}")
                rule_value = None

            mixed_value = mix_price(rule_value, pred_value, weight_rule=0.5) if rule_value is not None else pred_value
            predictions[prod] = round(float(mixed_value), 4)

        return jsonify({'success': True, 'predictions': predictions, 'unit': '元/m'})
    except Exception as e:
        print(f"电缆预测错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'message': f'电缆预测失败: {str(e)}'}), 500

@app.route('/api/form-config', methods=['GET'])
def form_config():
    """提供前端表单需要的产品选项与特征字段"""
    try:
        load_form_metadata()
        return jsonify({
            'success': True,
            'products': product_options,
            'featureFields': feature_fields,
            'productDetails': product_details
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'加载表单配置失败: {e}'}), 500

@app.route('/api/health', methods=['GET'])
def health():
    """健康检查接口"""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None
    })

@app.route('/api/futures-prices', methods=['GET'])
def futures_prices_api():
    """返回最新的各期货参考价格（昨天的数据）。"""
    try:
        prices = {}
        
        # 组件预测 - 多晶硅
        try:
            comp_path = Path(__file__).resolve().parent.parent / 'futures_data' / '组件预测.csv'
            if comp_path.exists():
                comp_df = pd.read_csv(comp_path, encoding='utf-8-sig')
                if len(comp_df) > 0:
                    prices['多晶硅'] = round(float(comp_df.iloc[0]['多晶硅']), 2)
        except Exception as e:
            print(f"读取组件预测数据失败: {e}")
        
        # 支架预测 - 热轧卷板
        try:
            bracket_path = Path(__file__).resolve().parent.parent / 'futures_data' / '支架预测.csv'
            if bracket_path.exists():
                bracket_df = pd.read_csv(bracket_path, encoding='utf-8-sig')
                if len(bracket_df) > 0:
                    prices['热轧卷板'] = round(float(bracket_df.iloc[0]['热轧卷板']), 2)
        except Exception as e:
            print(f"读取支架预测数据失败: {e}")
        
        # 电缆预测 - 各原材料
        try:
            cable_path = Path(__file__).resolve().parent.parent / 'futures_data' / '电缆预测.csv'
            if cable_path.exists():
                cable_df = pd.read_csv(cable_path, encoding='utf-8-sig')
                if len(cable_df) > 0:
                    cable_cols = ['铜线', '交联聚乙烯', '铜带', '聚丙烯填充绳', '无纺布包带', '聚氯乙烯', '铝']
                    for col in cable_cols:
                        if col in cable_df.columns:
                            prices[col] = round(float(cable_df.iloc[0][col]), 2)
        except Exception as e:
            print(f"读取电缆预测数据失败: {e}")
        
        return jsonify({'success': True, 'prices': prices})
    except Exception as e:
        print(f"获取期货价格失败: {e}")
        return jsonify({'success': False, 'message': f'获取期货价格失败: {str(e)}'}), 500


def _run_bracket_update_once():
        """调用仓库根目录下的 update_bracket_from_sina.py 脚本进行一次数据更新，然后重新训练支架模型。"""
        try:
            # 更新数据
            script_path = Path(__file__).resolve().parent.parent / 'update_bracket_from_sina.py'
            if not script_path.exists():
                print(f"定时更新脚本不存在: {script_path}")
                return
            print("开始执行支架数据更新脚本...")
            subprocess.run([sys.executable, str(script_path)], check=True)
            print("支架数据更新完成")
            
            # 重新训练模型
            train_script = Path(__file__).resolve().parent.parent / 'support_bracket_predict.py'
            if train_script.exists():
                print("开始重新训练支架模型...")
                project_root = Path(__file__).resolve().parent.parent
                subprocess.run([sys.executable, str(train_script)], check=True, cwd=str(project_root))
                print("支架模型训练完成")
                
                # 重新加载模型
                global bracket_models
                print("重新加载支架模型...")
                bracket_ready = load_bracket_models()
                print("支架模型重新加载完成")
            else:
                print(f"支架训练脚本不存在: {train_script}")
        except Exception as exc:
            print(f"支架数据更新/训练失败: {exc}")
            import traceback
            traceback.print_exc()

def _run_component_update_once():
    """调用仓库根目录下的 update_component_from_sina.py 脚本进行一次数据更新，然后重新训练组件模型。"""
    try:
        # 更新数据
        script_path = Path(__file__).resolve().parent.parent / 'update_component_from_sina.py'
        if not script_path.exists():
            print(f"组件定时更新脚本不存在: {script_path}")
            return
        print("开始执行组件数据更新脚本...")
        subprocess.run([sys.executable, str(script_path)], check=True)
        print("组件数据更新完成")
        
        # 重新训练模型
        train_script = Path(__file__).resolve().parent.parent / 'component_lstm_predict_v3.py'
        if train_script.exists():
            print("开始重新训练组件模型...")
            project_root = Path(__file__).resolve().parent.parent
            subprocess.run([sys.executable, str(train_script)], check=True, cwd=str(project_root))
            print("组件模型训练完成")
            
            # 重新加载模型
            global model, feature_scaler, target_scaler
            print("重新加载组件模型...")
            model_ready = load_model()
            print("组件模型重新加载完成")
        else:
            print(f"组件训练脚本不存在: {train_script}")
    except Exception as exc:
        print(f"组件数据更新/训练失败: {exc}")
        import traceback
        traceback.print_exc()

def _run_cable_update_once():
    """调用仓库根目录下的 update_cable_from_sina.py 脚本进行一次数据更新，然后重新训练电缆模型。"""
    try:
        # 更新数据
        script_path = Path(__file__).resolve().parent.parent / 'update_cable_from_sina.py'
        if not script_path.exists():
            print(f"电缆定时更新脚本不存在: {script_path}")
            return
        print("开始执行电缆数据更新脚本...")
        subprocess.run([sys.executable, str(script_path)], check=True)
        print("电缆数据更新完成")
        
        # 重新训练模型
        train_script = Path(__file__).resolve().parent.parent / 'cable_lstm_predict.py'
        if train_script.exists():
            print("开始重新训练电缆模型...")
            project_root = Path(__file__).resolve().parent.parent
            subprocess.run([sys.executable, str(train_script)], check=True, cwd=str(project_root))
            print("电缆模型训练完成")
            
            # 重新加载模型
            global cable_models
            print("重新加载电缆模型...")
            cable_ready = load_cable_models()
            print("电缆模型重新加载完成")
        else:
            print(f"电缆训练脚本不存在: {train_script}")
    except Exception as exc:
        print(f"电缆数据更新/训练失败: {exc}")
        import traceback
        traceback.print_exc()

def _start_bracket_update_scheduler(interval_hours: float = 24.0):
    """启动后台定时任务：每 interval_hours 小时执行一次支架、组件、电缆数据更新。"""
    # 避免 Flask debug 模式下重启导致任务重复
    if app.debug and os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
        return
    def _loop():
        # 启动流程已经执行过一次，这里只在定时间隔后执行
        while True:
            try:
                time.sleep(int(interval_hours * 3600))
                print(f"\n[定时任务] {int(interval_hours)}小时到，开始更新数据和训练模型...")
                _run_bracket_update_once()
                _run_component_update_once()
                _run_cable_update_once()
            except Exception as exc:
                print(f"定时更新任务异常: {exc}")
    th = threading.Thread(target=_loop, daemon=True)
    th.start()


if __name__ == '__main__':

    # 避免 Flask debug 模式下重启导致重复执行
    if app.debug and os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
        print("[Debug模式] 跳过初始化流程，等待重启...")
    else:
        if _initialization_done:
            print("[已初始化] 跳过重复初始化流程")
        else:
            globals()['_initialization_done'] = True
            # 启动流程：先更新数据 -> 训练模型 -> 加载模型 -> 启动服务
            print("=" * 60)
            print("启动流程：数据更新 -> 模型训练 -> 模型加载")
            print("=" * 60)
            
            # 第一步：更新数据并训练模型
            print("\n[第1步] 开始更新数据和训练模型...")
            _run_bracket_update_once()
            _run_component_update_once()
            _run_cable_update_once()
            
            # 第二步：加载训练好的模型
            print("\n[第2步] 开始加载模型和配置...")
            model_ready = False
            bracket_ready = False
            cable_ready = False
            
            try:
                model_ready = load_model()
                print(f"组件模型加载状态: {model_ready}")
                
                bracket_ready = load_bracket_models()
                print(f"支架模型加载状态: {bracket_ready}")
                
                cable_ready = load_cable_models()
                print(f"电缆模型加载状态: {cable_ready}")
            except Exception as e:
                print(f"模型加载异常: {e}")
                import traceback
                traceback.print_exc()
            
            # 第三步：启动定时任务
            if model_ready and bracket_ready and cable_ready:
                print("\n[第3步] 所有模型和配置加载成功，启动定时任务...")
                _start_bracket_update_scheduler(interval_hours=24.0)
                print("=" * 60)
                print("Flask服务启动在 http://localhost:8192")
                print("=" * 60)
            else:
                print("\n[错误] 模型或表单配置加载失败，无法启动服务")
                print(f"状态: model={model_ready}, bracket={bracket_ready}, cable={cable_ready}")
    
    # 启动 Flask（需要在 if-else 块外，确保无论如何都启动）
    app.run(host='0.0.0.0', port=8192, debug=False)

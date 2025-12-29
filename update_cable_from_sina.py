import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

try:
    from akshare.futures.futures_zh_sina import futures_zh_daily_sina
except Exception as exc:  # pragma: no cover
    raise RuntimeError(f"无法导入 akshare 的日线接口: {exc}")


SYMBOL_MAP: Dict[str, str] = {
    "铜线": os.environ.get("CABLE_CU_SYMBOL", "CU0"),
    "交联聚乙烯": os.environ.get("CABLE_PE_SYMBOL", "L0"),
    "聚丙烯填充绳": os.environ.get("CABLE_PP_SYMBOL", "PP0"),
    "无纺布包带": os.environ.get("CABLE_PF_SYMBOL", "PF0"),
    "聚氯乙烯": os.environ.get("CABLE_PVC_SYMBOL", "V0"),
    "铝": os.environ.get("CABLE_AL_SYMBOL", "AL0"),
}


def _fetch_price_series(symbol: str, rename_to: str) -> pd.DataFrame:
    """抓取单个品种的日线并返回 date + 均价列，日期降序。"""
    df = futures_zh_daily_sina(symbol=symbol)
    required = {"date", "open", "high", "low", "close"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"{symbol} 数据缺少列: {required - set(df.columns)}")
    df = df[["date", "open", "high", "low", "close"]].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df[rename_to] = df[["open", "high", "low", "close"]].astype(float).replace([np.inf, -np.inf], np.nan).mean(axis=1)
    return df[["date", rename_to]].sort_values("date", ascending=False).reset_index(drop=True)


def _rule_term(series: List[float], idx: int, delay_days: int, rng: np.random.Generator) -> float:
    delayed_idx = idx + delay_days
    delayed_price = series[delayed_idx] if delayed_idx < len(series) else series[idx]
    tail = series[idx : min(idx + 5, len(series))]
    avg = float(np.mean(tail)) if tail else 0.0
    slope = -float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail) >= 2 else 0.0
    mean_factor = 1.0 + 2 * (slope / (avg if abs(avg) > 1e-6 else 1e-6))
    random_factor = float(rng.normal(loc=mean_factor, scale=0.02))
    return delayed_price * random_factor


def _compute_copper_cable(df: pd.DataFrame, delay_days: int = 15) -> List[float]:
    rng = np.random.default_rng()
    b = df["铜线"].tolist()
    c = df["交联聚乙烯"].tolist()
    d = df["铜带"].tolist()
    e = df["聚丙烯填充绳"].tolist()
    f = df["无纺布包带"].tolist()
    g = df["聚氯乙烯"].tolist()
    out = []
    for i in range(len(df)):
        term_b = _rule_term(b, i, delay_days, rng) * (214.58 / 85000 * 0.75)
        term_c = _rule_term(c, i, delay_days, rng) * (214.58 / 12000 * 0.02)
        term_d = _rule_term(d, i, delay_days, rng) * (214.58 / 83430 * 0.02)
        term_e = _rule_term(e, i, delay_days, rng) * (214.58 / 4880 * 0.07)
        term_f = _rule_term(f, i, delay_days, rng) * (214.58 / 7630 * 0.07)
        term_g = _rule_term(g, i, delay_days, rng) * (214.58 / 10000 * 0.07)
        price = term_b + term_c + term_d + term_e + term_f + term_g
        out.append(max(float(price), 0.0) if np.isfinite(price) else 0.0)
    return out


def _compute_aluminum_cable(df: pd.DataFrame, delay_days: int = 15) -> List[float]:
    rng = np.random.default_rng()
    c = df["交联聚乙烯"].tolist()
    d = df["铜带"].tolist()
    e = df["聚丙烯填充绳"].tolist()
    f = df["无纺布包带"].tolist()
    g = df["聚氯乙烯"].tolist()
    h = df["铝"].tolist()
    out = []
    for i in range(len(df)):
        term_c = _rule_term(c, i, delay_days, rng) * (50.37 / 14080 * 0.45)
        term_d = _rule_term(d, i, delay_days, rng) * (50.37 / 83430 * 0.05)
        term_e = _rule_term(e, i, delay_days, rng) * (50.37 / 7860 * 0.05)
        term_f = _rule_term(f, i, delay_days, rng) * (50.37 / 7630 * 0.05)
        term_g = _rule_term(g, i, delay_days, rng) * (50.37 / 10000 * 0.25)
        term_h = _rule_term(h, i, delay_days, rng) * (50.37 / 24500 * 0.5)
        price = term_c + term_d + term_e + term_f + term_g + term_h
        out.append(max(float(price), 0.0) if np.isfinite(price) else 0.0)
    return out


def update_cable_csv(output_path: Path | None = None) -> Path:
    """抓取多品种期货，生成电缆预测 CSV。"""
    # 拉取各品种
    series_frames = []
    for col_name, symbol in SYMBOL_MAP.items():
        df = _fetch_price_series(symbol, rename_to=col_name)
        series_frames.append(df)

    # 依次合并，按日期降序，使用内连接保证齐全
    merged = series_frames[0]
    for df in series_frames[1:]:
        merged = pd.merge(merged, df, on="date", how="inner")

    # 衍生铜带 = 铜线 + 1500
    merged["铜带"] = merged["铜线"] + 1500.0

    # 计算铜缆/铝缆
    merged["铜缆"] = _compute_copper_cable(merged, delay_days=15)
    merged["铝缆"] = _compute_aluminum_cable(merged, delay_days=15)

    # 输出
    merged = merged.sort_values("date", ascending=False).reset_index(drop=True)
    merged["date"] = pd.to_datetime(merged["date"]).dt.strftime("%Y/%m/%d")

    # 按要求的列顺序输出
    column_order = [
        "date",           # A
        "铜线",            # B
        "交联聚乙烯",      # C
        "铜带",            # D
        "聚丙烯填充绳",    # E
        "无纺布包带",      # F
        "聚氯乙烯",        # G
        "铝",              # H
        "铜缆",            # I
        "铝缆",            # J
    ]

    numeric_cols = [col for col in column_order if col != "date"]
    for col in numeric_cols:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    for col in numeric_cols:
        if col in ("铜缆", "铝缆"):
            merged[col] = merged[col].round(4)
        else:
            merged[col] = merged[col].round(2)

    merged = merged[column_order]

    if output_path is None:
        output_path = Path(__file__).resolve().parent / "futures_data" / "电缆预测.csv"
    merged.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


if __name__ == "__main__":
    path = update_cable_csv()
    print(f"电缆预测已更新: {path}")

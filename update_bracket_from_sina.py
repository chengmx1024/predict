import os
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

try:
    # 明确从 akshare.futures 模块导入该函数，避免顶层命名差异
    from akshare.futures.futures_zh_sina import futures_zh_daily_sina
except Exception as exc:
    raise RuntimeError(f"无法导入 akshare 的日线接口: {exc}")


def _compute_tail_params(series: List[float]) -> float:
    """根据尾部 5 个值计算随机系数的期望值。"""
    tail = series[:5]
    avg = float(np.mean(tail)) if tail else 0.0
    slope = -float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail) >= 2 else 0.0
    mean_factor = 1.0 + 2 * (slope / (avg if abs(avg) > 1e-6 else 1e-6))
    return mean_factor


def _compute_bracket_prices(raw_desc: List[float], factor: float, delay_days: int = 15) -> List[float]:
    """按 Excel 规则公式生成支架价格，输入为按日期降序的原材料价格列表。
    对每个索引 i:
      - 延迟价 = raw_desc[i + delay_days] 若存在，否则 raw_desc[i]
      - 尾部窗口 = raw_desc[i : i + 5]
      - 随机因子 ~ Normal(mean_factor(i), 0.02)
      - 结果 = 延迟价 * 随机因子 * factor
    """
    rng = np.random.default_rng()
    n = len(raw_desc)
    out = []
    for i in range(n):
        delayed_idx = i + delay_days
        delayed_price = raw_desc[delayed_idx] if delayed_idx < n else raw_desc[i]
        tail = raw_desc[i : min(i + 5, n)]
        avg = float(np.mean(tail)) if tail else 0.0
        slope = -float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail) >= 2 else 0.0
        mean_factor = 1.0 + 2 * (slope / (avg if abs(avg) > 1e-6 else 1e-6))
        random_factor = float(rng.normal(loc=mean_factor, scale=0.02))
        price = delayed_price * random_factor * factor
        out.append(max(float(price), 0.0) if np.isfinite(price) else 0.0)
    return out


def update_bracket_csv(symbol: str = "HC0", output_path: Path | None = None):
    """抓取新浪日线数据，计算热轧卷板均价与两类支架价格，并更新 CSV。"""
    # 获取日线
    df = futures_zh_daily_sina(symbol=symbol)
    # 需存在以下列
    required = {"date", "open", "high", "low", "close"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"日线数据缺少列: {required - set(df.columns)}")

    # 只取需要字段
    df = df[["date", "open", "high", "low", "close"]].copy()
    # 将日期转为 datetime，降序排列
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df = df.sort_values("date", ascending=False).reset_index(drop=True)

    # 计算热轧卷板价格 = 四价均值
    df["热轧卷板"] = (
        df[["open", "high", "low", "close"]].astype(float).replace([np.inf, -np.inf], np.nan).mean(axis=1)
    )

    # 按规则公式生成两列支架价格
    raw_desc = df["热轧卷板"].astype(float).tolist()
    df["镀镁铝锌支架"] = _compute_bracket_prices(raw_desc, factor=1.7, delay_days=15)
    df["热镀锌支架"] = _compute_bracket_prices(raw_desc, factor=1.91, delay_days=15)

    # 输出 CSV
    if output_path is None:
        output_path = Path(__file__).resolve().parent / "futures_data" / "支架预测.csv"
    df_out = df[["date", "热轧卷板", "镀镁铝锌支架", "热镀锌支架"]].copy()
    # 保持格式与现有文件一致，日期输出为 YYYY/MM/DD
    df_out["date"] = pd.to_datetime(df_out["date"]).dt.strftime("%Y/%m/%d")
    # 数值列保留两位小数
    for col in ["热轧卷板", "镀镁铝锌支架", "热镀锌支架"]:
        df_out[col] = pd.to_numeric(df_out[col], errors="coerce").round(2)
    df_out.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


if __name__ == "__main__":
    path = update_bracket_csv(symbol="HC0")
    print(f"支架预测已更新: {path}")

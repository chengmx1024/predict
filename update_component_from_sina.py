import os
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

try:
    from akshare.futures.futures_zh_sina import futures_zh_daily_sina
except Exception as exc:  # pragma: no cover - 环境导入异常直接抛出
    raise RuntimeError(f"无法导入 akshare 的日线接口: {exc}")


def _compute_component_prices(raw_desc: List[float], delay_days: int = 60) -> List[float]:
    """按 Excel 规则公式生成组件价格，输入为按日期降序的多晶硅价格列表。"""
    rng = np.random.default_rng()
    n = len(raw_desc)
    out: List[float] = []
    for i in range(n):
        delayed_idx = i + delay_days
        delayed_price = raw_desc[delayed_idx] if delayed_idx < n else raw_desc[i]
        tail = raw_desc[i : min(i + 5, n)]
        avg = float(np.mean(tail)) if tail else 0.0
        slope = -float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail) >= 2 else 0.0
        mean_factor = 1.0 + 2 * (slope / (avg if abs(avg) > 1e-6 else 1e-6))
        random_factor = float(rng.normal(loc=mean_factor, scale=0.02))
        price = delayed_price * random_factor / 52000.0 * 0.62
        out.append(max(float(price), 0.0) if np.isfinite(price) else 0.0)
    return out


def update_component_csv(symbol: str | None = None, output_path: Path | None = None) -> Path:
    """抓取新浪日线数据，计算多晶硅均价与组件价格，并更新 CSV。

    :param symbol: 期货品种代码，默认取环境变量 COMPONENT_SYMBOL，未设置则使用 'PS0'.
    :param output_path: 输出路径；默认写入仓库 futures_data/组件预测.csv。
    :returns: 输出文件路径
    """
    if symbol is None:
        symbol = os.environ.get("COMPONENT_SYMBOL", "PS0")

    df = futures_zh_daily_sina(symbol=symbol)
    required = {"date", "open", "high", "low", "close"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"日线数据缺少列: {required - set(df.columns)}")

    df = df[["date", "open", "high", "low", "close"]].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df = df.sort_values("date", ascending=False).reset_index(drop=True)

    # 计算多晶硅价格 = 四价均值
    df["多晶硅"] = (
        df[["open", "high", "low", "close"]].astype(float).replace([np.inf, -np.inf], np.nan).mean(axis=1)
    )

    raw_desc = df["多晶硅"].astype(float).tolist()
    df["组件"] = _compute_component_prices(raw_desc, delay_days=60)

    if output_path is None:
        output_path = Path(__file__).resolve().parent / "futures_data" / "组件预测.csv"

    df_out = df[["date", "多晶硅", "组件"]].copy()
    df_out["date"] = pd.to_datetime(df_out["date"]).dt.strftime("%Y/%m/%d")
    for col in ["多晶硅", "组件"]:
        df_out[col] = pd.to_numeric(df_out[col], errors="coerce").round(2)
    df_out.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


if __name__ == "__main__":
    path = update_component_csv()
    print(f"组件预测已更新: {path}")

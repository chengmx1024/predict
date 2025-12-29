import os  # 导入操作系统模块，用于文件路径和目录创建
from pathlib import Path  # Path 类用于跨平台路径处理
from typing import Tuple, List  # 类型注解工具

import numpy as np  # 数值计算库
import pandas as pd  # 数据处理库
import torch  # PyTorch 深度学习框架
from sklearn.preprocessing import StandardScaler  # 标准化工具（均值0，方差1）
from torch import nn  # 神经网络模块
from torch.utils.data import DataLoader, Dataset  # 数据加载器与数据集基类


# 设定随机种子，保证结果可复现
SEED = 42  # 随机种子数值
np.random.seed(SEED)  # 固定 NumPy 随机性
torch.manual_seed(SEED)  # 固定 PyTorch 随机性

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择 GPU 或 CPU


class SequenceDataset(Dataset):  # 序列到单步预测的数据集定义
    def __init__(self, sequences: np.ndarray, targets: np.ndarray):  # 初始化数据集
        self.sequences = torch.tensor(sequences, dtype=torch.float32)  # 将序列数据转为张量
        self.targets = torch.tensor(targets, dtype=torch.float32)  # 将目标数据转为张量

    def __len__(self) -> int:  # 返回数据集长度
        return len(self.sequences)  # 序列数量

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:  # 获取指定索引的数据
        return self.sequences[idx], self.targets[idx]  # 返回序列与目标


class LSTMRegressor(nn.Module):  # LSTM 回归模型定义
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):  # 初始化模型结构
        super().__init__()  # 调用父类构造
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)  # 堆叠 LSTM 层
        self.head = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_size, 1))  # MLP 输出头

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向传播逻辑
        output, _ = self.lstm(x)  # 通过 LSTM 获取时间维输出
        last_hidden = output[:, -1, :]  # 取最后时间步的隐藏状态
        return self.head(last_hidden)  # 经过 MLP 输出预测值


def _pick_column(df: pd.DataFrame, options: List[str]) -> str:  # 从候选列表中选择匹配列名
    lowered = {str(c).lower(): c for c in df.columns}  # 构造小写映射
    for opt in options:  # 遍历候选
        if opt in df.columns:  # 精确匹配
            return opt  # 返回匹配列
        opt_lower = str(opt).lower()  # 转小写
        if opt_lower in lowered:  # 小写匹配
            return lowered[opt_lower]  # 返回原始列名
    raise KeyError(f"Could not find any of {options} in columns: {df.columns.tolist()}")  # 未找到则抛错


def load_and_prepare(data_path: Path, window_size: int = 20, delay_days: int = 60, max_rows: int = 180) -> Tuple[np.ndarray, np.ndarray, StandardScaler, StandardScaler, pd.DataFrame]:  # 加载数据并生成滑动窗口（考虑60天延迟关系）
    df = pd.read_csv(data_path, encoding="utf-8-sig")  # 读取 CSV 数据
    df = df.head(max_rows)  # 只取前 max_rows 条数据

    date_col = _pick_column(df, ["date", "日期", "A"])  # 自动识别日期列
    raw_col = _pick_column(df, ["多晶硅", "原材料多晶硅价格", "B"])  # 自动识别原材料价格列
    product_col = _pick_column(df, ["组件", "产品组件价格", "C"])  # 自动识别组件价格列

    df = df.rename(columns={date_col: "date", raw_col: "poly_price", product_col: "component_price"})  # 统一列名
    df["date"] = pd.to_datetime(df["date"])  # 转换日期格式
    df = df.sort_values("date").reset_index(drop=True)  # 按日期排序并重置索引

    # 关键特征工程：加入 60 天延迟的原材料价格
    df["poly_price_delayed_60d"] = df["poly_price"].shift(delay_days)  # 原材料价格延迟 60 天（当前价格由 60 天前的原材料驱动）
    df["poly_change"] = df["poly_price"].pct_change().fillna(0)  # 多晶硅价格变化率
    df["comp_change"] = df["component_price"].pct_change().fillna(0)  # 组件价格变化率
    df["comp_ma5"] = df["component_price"].rolling(window=5, min_periods=1).mean()  # 5日移动平均
    df["poly_ma5"] = df["poly_price"].rolling(window=5, min_periods=1).mean()  # 多晶硅5日移动平均
    
    # 处理无穷和 NaN 值
    df = df.replace([np.inf, -np.inf], np.nan)  # 将无穷值替换为 NaN
    df = df.bfill().ffill().fillna(0)  # 向后填充再向前填充再填 0

    # 使用延迟的原材料价格作为核心特征
    features = df[["poly_price", "poly_price_delayed_60d", "component_price", "poly_change", "comp_change", "poly_ma5", "comp_ma5"]].values  # 七个特征：当前和延迟原材料价格、历史价格、变化率、移动平均
    target = df[["component_price"]].values  # 目标：下一步组件价格

    feature_scaler = StandardScaler()  # 特征缩放器（标准化）
    target_scaler = StandardScaler()  # 目标缩放器
    features_scaled = feature_scaler.fit_transform(features)  # 标准化输入特征
    target_scaled = target_scaler.fit_transform(target)  # 标准化目标

    sequences, targets = [], []  # 用于存放滑动窗口和对应标签
    for i in range(len(df) - window_size):  # 遍历可用窗口
        window_x = features_scaled[i : i + window_size]  # 当前窗口的特征
        window_y = target_scaled[i + window_size]  # 窗口后一个时间步的目标
        sequences.append(window_x)  # 保存窗口
        targets.append(window_y)  # 保存标签

    return np.array(sequences), np.array(targets), feature_scaler, target_scaler, df  # 返回窗口数据与缩放器


def train_model(  # 训练模型函数
    train_loader: DataLoader,  # 训练数据加载器
    val_loader: DataLoader,  # 验证数据加载器
    input_size: int,  # 输入特征维度
    hidden_size: int = 64,  # LSTM 隐层尺寸
    num_layers: int = 2,  # LSTM 层数
    lr: float = 1e-2,  # 初始学习率
    weight_decay: float = 1e-5,  # L2 正则项
    epochs: int = 300,  # 最大训练轮次
    patience: int = 30,  # 早停耐心
    clip_grad: float = 1.0,  # 梯度裁剪阈值
) -> LSTMRegressor:
    model = LSTMRegressor(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers).to(device)  # 实例化模型并放入设备
    criterion = nn.MSELoss()  # 均方误差损失

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)  # Adam 优化器
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.8, patience=10, min_lr=1e-5, verbose=False)  # 自适应降学习率

    best_val = float("inf")  # 最优验证损失初始化
    best_state = None  # 最优模型参数占位
    wait = 0  # 早停计数器

    for epoch in range(1, epochs + 1):  # 训练多轮
        model.train()  # 切换到训练模式
        train_loss = 0.0  # 训练损失累计
        for xb, yb in train_loader:  # 遍历训练批次
            xb, yb = xb.to(device), yb.to(device)  # 数据放到设备
            optimizer.zero_grad()  # 梯度清零
            preds = model(xb).squeeze(-1)  # 前向计算并压缩维度
            loss = criterion(preds, yb.squeeze(-1))  # 计算损失
            loss.backward()  # 反向传播
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad)  # 梯度裁剪
            optimizer.step()  # 参数更新
            train_loss += loss.item() * len(xb)  # 累加加权损失
        train_loss /= len(train_loader.dataset)  # 求平均训练损失

        model.eval()  # 切换到评估模式
        val_loss = 0.0  # 验证损失累计
        with torch.no_grad():  # 关闭梯度
            for xb, yb in val_loader:  # 遍历验证批次
                xb, yb = xb.to(device), yb.to(device)  # 数据放到设备
                preds = model(xb).squeeze(-1)  # 前向计算
                loss = criterion(preds, yb.squeeze(-1))  # 计算损失
                val_loss += loss.item() * len(xb)  # 累加加权损失
        val_loss /= len(val_loader.dataset)  # 求平均验证损失

        scheduler.step(val_loss)  # 根据验证损失调整学习率

        if epoch % 50 == 0:  # 每 50 轮打印一次
            print(f"Epoch {epoch}: train_loss={train_loss:.5f}, val_loss={val_loss:.5f}")  # 打印进度

        if val_loss < best_val:  # 如果取得更优验证损失
            best_val = val_loss  # 更新最佳损失
            best_state = model.state_dict()  # 记录最佳参数
            wait = 0  # 重置耐心计数
        else:
            wait += 1  # 未提升则累加耐心

        if wait >= patience:  # 超过耐心则早停
            print(f"Early stopping at epoch {epoch}")  # 打印早停信息
            break  # 结束训练

    if best_state is not None:  # 如果记录了最佳参数
        model.load_state_dict(best_state)  # 加载最佳参数
    return model  # 返回训练好的模型


def predict_future(  # 未来预测函数
    model: LSTMRegressor,  # 已训练模型
    feature_scaler: StandardScaler,  # 特征缩放器
    target_scaler: StandardScaler,  # 目标缩放器
    df: pd.DataFrame,  # 原始数据
    window_size: int,  # 滑动窗口长度
    delay_days: int = 60,  # 延迟天数
    horizon: int = 30,  # 预测天数
) -> pd.DataFrame:
    model.eval()  # 评估模式
    features = df[["poly_price", "poly_price_delayed_60d", "component_price", "poly_change", "comp_change", "poly_ma5", "comp_ma5"]].values  # 获取全部特征
    features_scaled = feature_scaler.transform(features)  # 应用特征缩放
    window = features_scaled[-window_size:].copy()  # 取最后一段窗口作为起点

    future_dates = []  # 存放未来日期
    future_preds = []  # 存放未来预测
    last_date = df["date"].iloc[-1]  # 获取最后日期
    
    # 获取 60 天前的原材料价格用于预测
    if len(df) >= delay_days:
        delayed_poly_price = df["poly_price"].iloc[-delay_days]  # 60 天前的原材料价格
    else:
        delayed_poly_price = df["poly_price"].iloc[0]  # 如果数据不足，用最早的

    with torch.no_grad():  # 关闭梯度
        for step in range(1, horizon + 1):  # 逐步滚动预测
            input_tensor = torch.tensor(window[np.newaxis, :, :], dtype=torch.float32, device=device)  # 构造输入张量
            pred_scaled = model(input_tensor).cpu().numpy()[0, 0]  # 得到标准化预测值
            pred_value = target_scaler.inverse_transform([[pred_scaled]])[0, 0]  # 反标准化为真实价格

            next_date = last_date + pd.Timedelta(days=step)  # 计算下一日期
            future_dates.append(next_date)  # 记录日期
            future_preds.append(pred_value)  # 记录预测

            # 对于未来预测，使用 60 天前的原材料价格（因为这是驱动因素）
            next_poly = window[-1, 0]  # 当前原材料价格
            next_delayed_poly = delayed_poly_price  # 保持 60 天延迟的价格
            next_poly_change = (pred_scaled - window[-1, 2]) / (abs(window[-1, 2]) + 1e-6)  # 估计变化率
            next_comp_ma = (window[-1, 5] + window[-1, 6] + pred_scaled) / 3  # 估计新移动平均
            next_row = np.array([next_poly, next_delayed_poly, pred_scaled, next_poly_change, next_poly_change, next_poly, next_comp_ma])  # 构造下一行特征
            window = np.vstack([window[1:], next_row])  # 滑动窗口前移，加入新预测

    return pd.DataFrame({"date": future_dates, "predicted_component_price": future_preds})  # 返回未来预测结果


def main():  # 主函数入口
    data_path = Path("futures_data") / "组件预测.csv"  # 数据文件路径
    window_size = 20  # 滑动窗口大小
    batch_size = 16  # 批量大小
    horizon = 30  # 预测未来天数
    delay_days = 60  # 产品价格相对原材料价格的延迟天数

    print("加载数据（考虑 60 天延迟关系）...")  # 打印日志
    sequences, targets, feature_scaler, target_scaler, df = load_and_prepare(data_path, window_size=window_size, delay_days=delay_days)  # 加载数据并生成窗口
    print(f"样本数: {len(sequences)}, 特征数: {sequences.shape[-1]}")  # 打印数据统计

    split_idx = int(len(sequences) * 0.8)  # 80/20 划分训练与验证
    train_ds = SequenceDataset(sequences[:split_idx], targets[:split_idx])  # 构建训练数据集
    val_ds = SequenceDataset(sequences[split_idx:], targets[split_idx:])  # 构建验证数据集

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)  # 训练数据加载器
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)  # 验证数据加载器

    print("训练模型...")  # 打印日志
    model = train_model(train_loader, val_loader, input_size=sequences.shape[-1])  # 训练模型

    print("生成预测...")  # 打印日志
    model.eval()  # 切换评估模式
    with torch.no_grad():  # 关闭梯度
        all_preds_scaled = []  # 收集所有标准化预测
        for xb, _ in DataLoader(SequenceDataset(sequences, targets), batch_size=batch_size):  # 全量预测
            xb = xb.to(device)  # 放入设备
            preds = model(xb).cpu().numpy()  # 获取预测
            all_preds_scaled.append(preds)  # 追加结果
    all_preds_scaled = np.vstack(all_preds_scaled)  # 拼接所有预测
    predicted = target_scaler.inverse_transform(all_preds_scaled)  # 反标准化得到真实预测

    df_pred = df.iloc[window_size : window_size + len(predicted)].copy()  # 按时间对齐预测
    df_pred["predicted_component_price"] = predicted[:, 0]  # 写入预测列

    future_df = predict_future(model, feature_scaler, target_scaler, df, window_size=window_size, delay_days=delay_days, horizon=horizon)  # 未来预测

    output_dir = Path("data")  # 输出目录
    os.makedirs(output_dir, exist_ok=True)  # 确保目录存在
    full_output = pd.concat([df_pred[["date", "component_price", "predicted_component_price"]], future_df], ignore_index=True)  # 合并历史预测与未来预测
    output_path = output_dir / "component_predictions_lstm_v3.csv"  # 输出文件路径
    full_output.to_csv(output_path, index=False)  # 写出 CSV

    print(f"预测已保存到 {output_path}")  # 打印保存路径
    
    # 保存模型和缩放器
    import pickle  # 导入 pickle 用于序列化
    model_path = output_dir / "model_lstm_v3.pth"  # 模型文件路径
    scaler_path = output_dir / "scalers_lstm_v3.pkl"  # 缩放器文件路径
    
    torch.save(model.state_dict(), model_path)  # 保存模型权重
    with open(scaler_path, 'wb') as f:  # 打开缩放器文件
        pickle.dump({'feature_scaler': feature_scaler, 'target_scaler': target_scaler}, f)  # 保存缩放器
    
    print(f"模型已保存到 {model_path}")  # 打印模型保存路径
    print(f"缩放器已保存到 {scaler_path}")  # 打印缩放器保存路径


if __name__ == "__main__":  # 脚本入口判断
    main()  # 调用主函数

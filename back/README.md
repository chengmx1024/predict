# Flask 后端服务

## 安装依赖

```bash
cd back
pip install -r requirements.txt
```

## 启动服务

```bash
python app.py
```

服务将在 http://localhost:8192 启动

## API 接口

### 1. 组件预测接口
- **URL**: `/api/predict`
- **方法**: POST
- **请求体**:
```json
{ "poly_price": 3200 }
```
- **响应**:
```json
{ "success": true, "prediction": 6123.45, "message": "预测成功", "unit": "元" }
```

### 2. 支架预测接口
- **URL**: `/api/bracket/predict`
- **方法**: POST
- **请求体**:
```json
{ "raw_price": 3300 }
```
- **响应**:
```json
{ "success": true, "predictions": { "镀镁铝锌支架": 5619.57, "热镀锌支架": 6378.81 }, "unit": "元" }
```

### 3. 健康检查
- **URL**: `/api/health`
- **方法**: GET
- **响应**:
```json
{
  "status": "ok",
  "model_loaded": true
}
```

## 前端启动

```bash
cd front
npm install
npm run serve
```

前端将在 http://localhost:8080 启动

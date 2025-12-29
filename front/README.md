# My Predict - 极简表单项目

基于 Vue 2 + Ant Design Vue 的极简表单项目

## 安装依赖

```bash
npm install
# 或
yarn install
```

## 运行项目

```bash
npm run serve
# 或
yarn serve
```

项目将在 http://localhost:8080 启动

## 构建生产版本

```bash
npm run build
# 或
yarn build
```

## 项目结构

```
my_predict/
├── public/          # 静态资源
├── src/
│   ├── components/  # 组件
│   ├── views/       # 页面
│   ├── router.js    # 路由配置
│   ├── App.vue      # 根组件
│   └── main.js      # 入口文件
├── package.json
└── vue.config.js
```

## 开发
1. vue目前使用的组件在main.js中，如需新组件，需在main.js中导入

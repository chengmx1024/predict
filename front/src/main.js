import Vue from 'vue'
import App from './App.vue'
import router from './router'
import {
  ConfigProvider,
  Layout,
  Card,
  Form,
  Input,
  Button,
  DatePicker,
  Radio,
  Select,
  InputNumber,
  Tabs,
  Alert,
  message
} from 'ant-design-vue'

Vue.config.productionTip = false

// 注册 Ant Design 组件
Vue.use(ConfigProvider)
Vue.use(Layout)
Vue.use(Card)
Vue.use(Form)
Vue.use(Input)
Vue.use(Button)
Vue.use(DatePicker)
Vue.use(Radio)
Vue.use(Select)
Vue.use(InputNumber)
Vue.use(Tabs)
Vue.use(Alert)

// 全局方法
Vue.prototype.$message = message

new Vue({
  router,
  render: h => h(App)
}).$mount('#app')

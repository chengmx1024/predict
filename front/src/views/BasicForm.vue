<template>
  <div class="basic-form-container">
    <a-layout>
      <a-layout-header class="header">
        <div class="logo">
          <h1>价格预测</h1>
        </div>
      </a-layout-header>
      <a-layout-content class="content">
        <div class="content-wrapper">
          <a-tabs :activeKey="activeKey" @change="onTabChange">
            <a-tab-pane key="component" tab="组件预测">
              <a-card 
                title="" 
                :bordered="false"
                :body-style="{padding: '24px 32px'}">
                <div class="reference-price" v-if="futuresPrices.多晶硅">
                  <p><strong>参考价格：</strong> 多晶硅：<span class="price-value">{{ futuresPrices.多晶硅 }}</span> 元/千克</p>
                </div>
                <a-form 
                  :form="form" 
                  @submit="handleSubmit"
                  class="basic-form">

                  <a-form-item
                    label="多晶硅"
                    :label-col="{lg: {span: 6}, sm: {span: 7}}"
                    :wrapper-col="{lg: {span: 14}, sm: {span: 17}}">
                    <a-input-number
                      style="width: 100%"
                      :placeholder="'请输入多晶硅'"
                      :min="0"
                      v-decorator="[
                        'poly_price',
                        {rules: [{ required: true, message: '请输入多晶硅' }]}
                      ]" />
                  </a-form-item>

                  <a-form-item
                    :wrapper-col="{ span: 24 }"
                    style="text-align: center">
                    <a-button 
                      type="primary" 
                      html-type="submit"
                      :loading="submitting">
                      预测
                    </a-button>
                    <a-button 
                      style="margin-left: 8px"
                      @click="handleReset">
                      重置
                    </a-button>
                  </a-form-item>
                </a-form>

                <div class="result-section" v-if="predictResult || resultError">
                  <template v-if="predictResult">
                    <h3>预测组件结果</h3>
                    <p>预测组件价格：
                      <span class="result-value">{{ predictResult.value }} {{ predictResult.unit }}</span>
                    </p>
                  </template>
                  <a-alert
                    v-else
                    type="error"
                    show-icon
                    :message="resultError" />
                </div>
              </a-card>
            </a-tab-pane>

            <a-tab-pane key="bracket" tab="支架预测" force-render>
              <a-card 
                title="" 
                :bordered="false"
                :body-style="{padding: '24px 32px'}">
                <div class="reference-price" v-if="futuresPrices.热轧卷板">
                  <p><strong>参考价格：</strong> 热轧卷板：<span class="price-value">{{ futuresPrices.热轧卷板 }}</span> 元/吨</p>
                </div>
                <a-form 
                  :form="bracketForm" 
                  @submit="handleBracketSubmit"
                  class="basic-form">

                  <a-form-item
                    label="热轧卷板"
                    :label-col="{lg: {span: 6}, sm: {span: 7}}"
                    :wrapper-col="{lg: {span: 14}, sm: {span: 17}}">
                    <a-input-number
                      style="width: 100%"
                      :placeholder="'请输入热轧卷板'"
                      :min="0"
                      v-decorator="[
                        'raw_price',
                        {rules: [{ required: true, message: '请输入热轧卷板' }]}
                      ]" />
                  </a-form-item>

                  <a-form-item
                    :wrapper-col="{ span: 24 }"
                    style="text-align: center">
                    <a-button 
                      type="primary" 
                      html-type="submit"
                      :loading="bracketSubmitting">
                      预测
                    </a-button>
                    <a-button 
                      style="margin-left: 8px"
                      @click="handleBracketReset">
                      重置
                    </a-button>
                  </a-form-item>
                </a-form>

                <div class="result-section" v-if="bracketResult || bracketError">
                  <template v-if="bracketResult">
                    <h3>支架预测结果</h3>
                    <p>
                      镀镁铝锌支架：
                      <span class="result-value">{{ bracketResult['镀镁铝锌支架'] }} {{ bracketUnit }}</span>
                    </p>
                    <p>
                      热镀锌支架：
                      <span class="result-value">{{ bracketResult['热镀锌支架'] }} {{ bracketUnit }}</span>
                    </p>
                  </template>
                  <a-alert
                    v-else
                    type="error"
                    show-icon
                    :message="bracketError" />
                </div>
              </a-card>
            </a-tab-pane>

            <a-tab-pane key="cable" tab="电缆预测" force-render>
              <a-card 
                title="" 
                :bordered="false"
                :body-style="{padding: '24px 32px'}">
                <div class="reference-price" v-if="futuresPrices.铜线">
                  <p style="display: flex; flex-wrap: wrap; gap: 20px; margin: 0;">
                    <span v-if="futuresPrices.铜线"><strong>参考价格：</strong> 铜线：<span class="price-value">{{ futuresPrices.铜线 }}</span></span>
                    <span v-if="futuresPrices.交联聚乙烯">交联聚乙烯：<span class="price-value">{{ futuresPrices.交联聚乙烯 }}</span></span>
                    <span v-if="futuresPrices.铜带">铜带：<span class="price-value">{{ futuresPrices.铜带 }}</span></span>
                    <span v-if="futuresPrices.聚丙烯填充绳">聚丙烯填充绳：<span class="price-value">{{ futuresPrices.聚丙烯填充绳 }}</span></span>
                    <span v-if="futuresPrices.无纺布包带">无纺布包带：<span class="price-value">{{ futuresPrices.无纺布包带 }}</span></span>
                    <span v-if="futuresPrices.聚氯乙烯">聚氯乙烯：<span class="price-value">{{ futuresPrices.聚氯乙烯 }}</span></span>
                    <span v-if="futuresPrices.铝">铝：<span class="price-value">{{ futuresPrices.铝 }}</span></span>
                  </p>
                </div>
                <a-form 
                  :form="cableForm" 
                  @submit="handleCableSubmit"
                  class="basic-form">

                  <a-row :gutter="16">
                    <a-col :span="12">
                      <a-form-item label="铜线" :label-col="{lg: {span: 6}, sm: {span: 7}}" :wrapper-col="{lg: {span: 15}, sm: {span: 17}}">
                        <a-input-number style="width: 100%" :min="0" v-decorator="['铜线', {rules: [{ required: true, message: '请输入铜线价格' }]}]" />
                      </a-form-item>
                    </a-col>
                    <a-col :span="12">
                      <a-form-item label="交联聚乙烯" :label-col="{lg: {span: 6}, sm: {span: 7}}" :wrapper-col="{lg: {span: 15}, sm: {span: 17}}">
                        <a-input-number style="width: 100%" :min="0" v-decorator="['交联聚乙烯', {rules: [{ required: true, message: '请输入交联聚乙烯价格' }]}]" />
                      </a-form-item>
                    </a-col>
                  </a-row>

                  <a-row :gutter="16">
                    <a-col :span="12">
                      <a-form-item label="铜带" :label-col="{lg: {span: 6}, sm: {span: 7}}" :wrapper-col="{lg: {span: 15}, sm: {span: 17}}">
                        <a-input-number style="width: 100%" :min="0" v-decorator="['铜带', {rules: [{ required: true, message: '请输入铜带价格' }]}]" />
                      </a-form-item>
                    </a-col>
                    <a-col :span="12">
                      <a-form-item label="聚丙烯填充绳" :label-col="{lg: {span: 6}, sm: {span: 7}}" :wrapper-col="{lg: {span: 15}, sm: {span: 17}}">
                        <a-input-number style="width: 100%" :min="0" v-decorator="['聚丙烯填充绳', {rules: [{ required: true, message: '请输入聚丙烯填充绳价格' }]}]" />
                      </a-form-item>
                    </a-col>
                  </a-row>

                  <a-row :gutter="16">
                    <a-col :span="12">
                      <a-form-item label="无纺布包带" :label-col="{lg: {span: 6}, sm: {span: 7}}" :wrapper-col="{lg: {span: 15}, sm: {span: 17}}">
                        <a-input-number style="width: 100%" :min="0" v-decorator="['无纺布包带', {rules: [{ required: true, message: '请输入无纺布包带价格' }]}]" />
                      </a-form-item>
                    </a-col>
                    <a-col :span="12">
                      <a-form-item label="聚氯乙烯" :label-col="{lg: {span: 6}, sm: {span: 7}}" :wrapper-col="{lg: {span: 15}, sm: {span: 17}}">
                        <a-input-number style="width: 100%" :min="0" v-decorator="['聚氯乙烯', {rules: [{ required: true, message: '请输入聚氯乙烯价格' }]}]" />
                      </a-form-item>
                    </a-col>
                  </a-row>

                  <a-row :gutter="16">
                    <a-col :span="12">
                      <a-form-item label="铝" :label-col="{lg: {span: 6}, sm: {span: 7}}" :wrapper-col="{lg: {span: 15}, sm: {span: 17}}">
                        <a-input-number style="width: 100%" :min="0" v-decorator="['铝', {rules: [{ required: true, message: '请输入铝价格' }]}]" />
                      </a-form-item>
                    </a-col>
                  </a-row>

                  <a-form-item :wrapper-col="{ span: 24 }" style="text-align: center">
                    <a-button type="primary" html-type="submit" :loading="cableSubmitting">预测</a-button>
                    <a-button style="margin-left: 8px" @click="handleCableReset">重置</a-button>
                  </a-form-item>
                </a-form>

                <div class="result-section" v-if="cableResult || cableError">
                  <template v-if="cableResult">
                    <h3>电缆预测结果</h3>
                    <p>铜缆：<span class="result-value">{{ cableResult['铜缆'] }} {{ cableUnit }}</span></p>
                    <p>铝缆：<span class="result-value">{{ cableResult['铝缆'] }} {{ cableUnit }}</span></p>
                  </template>
                  <a-alert v-else type="error" show-icon :message="cableError" />
                </div>
              </a-card>
            </a-tab-pane>
          </a-tabs>
        </div>
      </a-layout-content>
    </a-layout>
  </div>
</template>

<script>
export default {
  name: 'BasicForm',
  data () {
    return {
      form: this.$form.createForm(this),
      bracketForm: this.$form.createForm(this, { name: 'bracketForm' }),
      cableForm: this.$form.createForm(this, { name: 'cableForm' }),
      activeKey: 'component',
      submitting: false,
      predictResult: null,
      resultError: '',
      bracketSubmitting: false,
      bracketResult: null,
      bracketError: '',
      bracketUnit: '元/t',
      cableSubmitting: false,
      cableResult: null,
      cableError: '',
      cableUnit: '元/m',
      futuresPrices: {}
    }
  },
  mounted () {
    this.fetchFuturesPrices()
  },
  methods: {
    fetchFuturesPrices () {
      fetch('http://localhost:8192/api/futures-prices')
        .then(response => response.json())
        .then(data => {
          if (data.success) {
            this.futuresPrices = data.prices || {}
          }
        })
        .catch(error => {
          console.error('获取期货价格失败:', error)
        })
    },
    onTabChange (key) {
      this.activeKey = key
    },
    handleSubmit (e) {
      e.preventDefault()
      this.form.validateFields((err, values) => {
        if (!err) {
          this.submitting = true
          this.resultError = ''
          const polyPrice = Number(values.poly_price)
          const payload = {
            poly_price: polyPrice,
            poly_price_delayed_60d: polyPrice,
            component_price: 0,
            poly_change: 0,
            comp_change: 0,
            poly_ma5: polyPrice,
            comp_ma5: 0
          }

          fetch('http://localhost:8192/api/predict', {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json'
            },
            body: JSON.stringify(payload)
          })
          .then(response => response.json())
          .then(data => {
            this.submitting = false
            if (data.success) {
              this.predictResult = {
                value: data.prediction,
                unit: data.unit || '元/W',
                // timestamp: new Date().toLocaleString()
              }
            } else {
              this.predictResult = null
              this.resultError = data.message || '预测失败'
            }
          })
          .catch(error => {
            this.submitting = false
            console.error('请求错误:', error)
            this.predictResult = null
            this.resultError = '网络请求失败，请检查后端服务是否启动'
          })
        }
      })
    },
    handleReset () {
      this.form.resetFields()
      this.predictResult = null
      this.resultError = ''
    },
    handleBracketSubmit (e) {
      e.preventDefault()
      this.bracketForm.validateFields((err, values) => {
        if (!err) {
          this.bracketSubmitting = true
          this.bracketError = ''
          const payload = {
            raw_price: Number(values.raw_price)
          }

          fetch('http://localhost:8192/api/bracket/predict', {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json'
            },
            body: JSON.stringify(payload)
          })
          .then(response => response.json())
          .then(data => {
            this.bracketSubmitting = false
            if (data.success) {
              this.bracketResult = data.predictions || null
              this.bracketUnit = data.unit || '元'
            } else {
              this.bracketResult = null
              this.bracketError = data.message || '预测失败'
            }
          })
          .catch(error => {
            this.bracketSubmitting = false
            console.error('请求错误:', error)
            this.bracketResult = null
            this.bracketError = '网络请求失败，请检查后端服务是否启动'
          })
        }
      })
    },
    handleBracketReset () {
      this.bracketForm.resetFields()
      this.bracketResult = null
      this.bracketError = ''
    },
    handleCableSubmit (e) {
      e.preventDefault()
      this.cableForm.validateFields((err, values) => {
        if (!err) {
          this.cableSubmitting = true
          this.cableError = ''
          const payload = {
            '铜线': Number(values['铜线']),
            '交联聚乙烯': Number(values['交联聚乙烯']),
            '铜带': Number(values['铜带']),
            '聚丙烯填充绳': Number(values['聚丙烯填充绳']),
            '无纺布包带': Number(values['无纺布包带']),
            '聚氯乙烯': Number(values['聚氯乙烯']),
            '铝': Number(values['铝'])
          }

          fetch('http://localhost:8192/api/cable/predict', {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json'
            },
            body: JSON.stringify(payload)
          })
            .then(response => response.json())
            .then(data => {
              this.cableSubmitting = false
              if (data.success) {
                this.cableResult = data.predictions || null
                this.cableUnit = data.unit || '元'
              } else {
                this.cableResult = null
                this.cableError = data.message || '预测失败'
              }
            })
            .catch(error => {
              this.cableSubmitting = false
              console.error('请求错误:', error)
              this.cableResult = null
              this.cableError = '网络请求失败，请检查后端服务是否启动'
            })
        }
      })
    },
    handleCableReset () {
      this.cableForm.resetFields()
      this.cableResult = null
      this.cableError = ''
    }
  }
}
</script>

<style scoped>
.basic-form-container {
  min-height: 100vh;
  background-color: #f0f2f5;
}

.header {
  background: #001529;
  padding: 0 50px;
  display: flex;
  align-items: center;
}

.logo h1 {
  color: #fff;
  margin: 0;
  font-size: 20px;
}

.content {
  padding: 24px;
}

.content-wrapper {
  max-width: 1200px;
  margin: 0 auto;
}

.form-description {
  color: rgba(0, 0, 0, 0.45);
  margin-bottom: 24px;
  line-height: 22px;
}

.basic-form {
  margin-top: 24px;
}

.reference-price {
  background-color: #e6f7ff;
  border-left: 4px solid #1890ff;
  padding: 12px 16px;
  margin-bottom: 20px;
  border-radius: 2px;
}

.reference-price p {
  margin: 0;
  color: #262626;
  font-size: 14px;
}

.form-item-help {
  color: rgba(0, 0, 0, 0.45);
  font-size: 12px;
  margin-top: 4px;
}

.result-section {
  margin-top: 24px;
  padding: 16px;
  background: #f6ffed;
  border: 1px solid #b7eb8f;
  border-radius: 4px;
}

.result-value {
  font-size: 20px;
  font-weight: 600;
  color: #ff4d4f;
}

.price-value {
  color: #ff4d4f;
  font-weight: bold;
}

.result-time {
  color: rgba(0, 0, 0, 0.45);
  margin-top: 8px;
}
</style>

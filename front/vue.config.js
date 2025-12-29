module.exports = {
  lintOnSave: false,
  css: {
    loaderOptions: {
      less: {
        lessOptions: {
          modifyVars: {
            'primary-color': '#1890ff',
            'link-color': '#1890ff'
          },
          javascriptEnabled: true,
          math: 'always'
        }
      }
    }
  },
  devServer: {
    port: 8080,
    open: true
  }
}

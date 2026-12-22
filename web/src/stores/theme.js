import { ref } from 'vue'
import { defineStore } from 'pinia'
import { theme } from 'ant-design-vue'

export const useThemeStore = defineStore('theme', () => {
  // 默认采用深空科技主题，用户已显式保存浅色时沿用其选择
  const isDark = ref(localStorage.getItem('theme') !== 'light')

  const commonToken = {
    fontFamily:
      "'HarmonyOS Sans SC', Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, 'Fira Sans', 'Droid Sans', 'Helvetica Neue', sans-serif;",
    borderRadius: 10,
    controlHeight: 36,
    wireframe: false
  }

  // 浅色主题配置：暖白奶油底 + QwenPaw 风格品牌橙
  const lightTheme = {
    token: {
      ...commonToken,
      colorPrimary: '#ff7f16',
      colorInfo: '#1677ff',
      colorSuccess: '#52c41a',
      colorWarning: '#faad14',
      colorError: '#ff4d4f',
      colorLink: '#a84300',
      colorLinkHover: '#d95a00',
      colorLinkActive: '#7a3300',
      colorBgBase: '#f9f8f4',
      colorBgContainer: '#ffffff',
      colorBgElevated: '#ffffff',
      colorBorder: '#eae8e7',
      colorBorderSecondary: '#f0eeeb',
      colorText: 'rgba(20, 20, 19, 0.88)',
      colorTextSecondary: 'rgba(20, 20, 19, 0.58)',
      colorFillSecondary: 'rgba(0, 0, 0, 0.06)',
      colorFillTertiary: 'rgba(0, 0, 0, 0.04)'
    }
  }

  // 深色主题配置：深空蓝黑 + 电光青 + 星云紫
  const darkTheme = {
    token: {
      ...commonToken,
      colorPrimary: '#22d3ee',
      colorInfo: '#38bdf8',
      colorSuccess: '#34d399',
      colorWarning: '#fbbf24',
      colorError: '#fb7185',
      colorLink: '#22d3ee',
      colorLinkHover: '#67e8f9',
      colorLinkActive: '#a5f3fc',
      colorBgBase: '#050a14',
      colorBgContainer: '#0c1626',
      colorBgElevated: '#112036',
      colorBorder: 'rgba(96, 165, 250, 0.2)',
      colorBorderSecondary: 'rgba(96, 165, 250, 0.12)',
      colorText: '#e6f1ff',
      colorTextSecondary: 'rgba(230, 241, 255, 0.68)',
      colorFillSecondary: 'rgba(34, 211, 238, 0.08)',
      colorFillTertiary: 'rgba(34, 211, 238, 0.05)'
    },
    algorithm: theme.darkAlgorithm
  }

  // 当前主题配置
  const currentTheme = ref(isDark.value ? darkTheme : lightTheme)

  // 切换主题
  function toggleTheme() {
    setTheme(!isDark.value)
  }

  // 设置主题
  function setTheme(dark) {
    isDark.value = dark
    currentTheme.value = dark ? darkTheme : lightTheme
    localStorage.setItem('theme', dark ? 'dark' : 'light')
    updateDocumentTheme()
  }

  // 更新 document 的主题类
  function updateDocumentTheme() {
    if (isDark.value) {
      document.documentElement.classList.add('dark')
    } else {
      document.documentElement.classList.remove('dark')
    }
  }

  // 初始化时设置主题
  updateDocumentTheme()

  return {
    isDark,
    currentTheme,
    toggleTheme,
    setTheme
  }
})

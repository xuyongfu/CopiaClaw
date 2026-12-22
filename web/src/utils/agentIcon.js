const SLUG_PRESETS = {
  'default-chatbot': 'assistant',
  'deep-research': 'research',
  'research-explorer': 'explorer',
  'fact-verifier': 'verifier',
  'web-search': 'web',
  'general-purpose': 'general'
}

const KEYWORD_RULES = [
  ['verifier', ['fact-verifier', 'verifier', '事实核查', '核查', '校验', '审核', '审计']],
  ['explorer', ['research-explorer', 'explorer', '调研', '探索', '调查']],
  ['research', ['deep-research', 'research', '深度研究', '研究', '研报']],
  ['web', ['web-search', 'search', '网页', '检索', '搜索', '爬虫']],
  ['general', ['general-purpose', 'general', '通用任务', '通用']],
  ['assistant', ['default-chatbot', 'chatbot', '智能助手', 'assistant']]
]

export const AGENT_ICON_PRESETS = Object.freeze({
  assistant: Object.freeze({ tone: 'brand', iconName: 'bot' }),
  research: Object.freeze({ tone: 'violet', iconName: 'telescope' }),
  explorer: Object.freeze({ tone: 'blue', iconName: 'compass' }),
  verifier: Object.freeze({ tone: 'green', iconName: 'shield-check' }),
  web: Object.freeze({ tone: 'amber', iconName: 'globe' }),
  general: Object.freeze({ tone: 'cyan', iconName: 'boxes' }),
  custom: Object.freeze({ tone: 'brand', iconName: 'brain-circuit' })
})

/** 根据智能体 slug 与名称解析语义图标预设。 */
export const getAgentIconPreset = ({ agentId, slug, name } = {}) => {
  const normalizedSlug = String(slug || agentId || '')
    .trim()
    .toLowerCase()
  const slugKey = SLUG_PRESETS[normalizedSlug]
  if (slugKey) return { key: slugKey, ...AGENT_ICON_PRESETS[slugKey] }

  const haystack = `${normalizedSlug} ${String(name || '').toLowerCase()}`
  for (const [key, words] of KEYWORD_RULES) {
    if (words.some((word) => haystack.includes(word))) {
      return { key, ...AGENT_ICON_PRESETS[key] }
    }
  }
  return { key: 'custom', ...AGENT_ICON_PRESETS.custom }
}

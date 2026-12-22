import test from 'node:test'
import assert from 'node:assert/strict'

import { getAgentIconPreset } from '../../src/utils/agentIcon.js'

test('内置智能体与子智能体按语义映射专业图标', () => {
  assert.deepEqual(getAgentIconPreset({ slug: 'default-chatbot', name: '智能助手' }), {
    key: 'assistant',
    tone: 'brand',
    iconName: 'bot'
  })
  assert.equal(getAgentIconPreset({ slug: 'deep-research', name: '深度研究' }).iconName, 'telescope')
  assert.equal(
    getAgentIconPreset({ slug: 'research-explorer', name: '调研探索员' }).iconName,
    'compass'
  )
  assert.equal(
    getAgentIconPreset({ slug: 'fact-verifier', name: '事实核查员' }).iconName,
    'shield-check'
  )
  assert.equal(getAgentIconPreset({ slug: 'web-search', name: '网页检索' }).iconName, 'globe')
  assert.equal(
    getAgentIconPreset({ slug: 'general-purpose', name: '通用任务' }).iconName,
    'boxes'
  )
})

test('自定义智能体按名称关键词选择语义图标并提供稳定兜底', () => {
  assert.equal(getAgentIconPreset({ name: '网页研究助手' }).iconName, 'telescope')
  assert.equal(getAgentIconPreset({ name: '事实审核专员' }).iconName, 'shield-check')
  assert.equal(getAgentIconPreset({ name: '数据探索助手' }).iconName, 'compass')
  assert.equal(getAgentIconPreset({ name: '代码评审助手' }).iconName, 'brain-circuit')
  assert.equal(getAgentIconPreset({ agentId: 'custom-uuid-1' }).key, 'custom')
})

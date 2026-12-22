import assert from 'node:assert/strict'
import test from 'node:test'

import { createMarkdownRenderer, renderMarkdown } from '../../src/utils/markdown_preview.js'

test('无代码高亮器时 Markdown 仍保留结构化渲染', () => {
  const renderer = createMarkdownRenderer({ themeName: 'github-light', highlighter: null })
  const html = renderer.render('# Skill\n\n```python\nprint(42)\n```')
  assert.match(html, /<h1>Skill<\/h1>/)
  assert.match(html, /<pre><code/)
})

test('无浏览器 DOM 时 Markdown 安全降级为转义文本且不输出渲染错误', async () => {
  const errors = []
  const originalError = console.error
  console.error = (...args) => errors.push(args)
  try {
    const html = await renderMarkdown('<script>alert("x")</script>')
    assert.equal(html, '<pre>&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;</pre>')
    assert.deepEqual(errors, [])
  } finally {
    console.error = originalError
  }
})

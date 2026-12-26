const API_BASE = '/api/v1'

async function request(path, options = {}) {
  const resp = await fetch(`${API_BASE}${path}`, options)
  if (!resp.ok) {
    let msg = `请求失败 (${resp.status})`
    try {
      const data = await resp.json()
      msg = data.detail || data.message || msg
    } catch {
      // ignore
    }
    throw new Error(msg)
  }
  return resp.json()
}

export const api = {
  getSamples(limit = 60) {
    return request(`/samples?limit=${encodeURIComponent(limit)}`)
  },

  /**
   * Stream Multi-Agent SSE events for real-time Coze/Dify node visualization.
   */
  async detectStream(formData, onEvent) {
    const resp = await fetch(`${API_BASE}/detect/stream`, {
      method: 'POST',
      body: formData,
    })
    if (!resp.ok) {
      let msg = `检测启动失败 (${resp.status})`
      try {
        const err = await resp.json()
        msg = err.detail || msg
      } catch {
        // ignore
      }
      throw new Error(msg)
    }

    const reader = resp.body.getReader()
    const decoder = new TextDecoder('utf-8')
    let buffer = ''

    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })

      const parts = buffer.split('\n\n')
      buffer = parts.pop() || ''

      for (const block of parts) {
        let eventName = 'message'
        let dataLines = []
        for (const line of block.split('\n')) {
          if (line.startsWith('event:')) {
            eventName = line.slice(6).trim()
          } else if (line.startsWith('data:')) {
            dataLines.push(line.slice(5).trim())
          }
        }
        if (dataLines.length > 0) {
          try {
            const parsed = JSON.parse(dataLines.join('\n'))
            onEvent(eventName, parsed)
          } catch (e) {
            console.warn('SSE JSON parse error:', e)
          }
        }
      }
    }
  },

  getHistory(params = {}) {
    const q = new URLSearchParams()
    if (params.status) q.set('status', params.status)
    if (params.keyword) q.set('keyword', params.keyword)
    const qs = q.toString() ? `?${q.toString()}` : ''
    return request(`/history${qs}`)
  },

  getHistoryDetail(recordId) {
    return request(`/history/${encodeURIComponent(recordId)}`)
  },

  getHistoryPdfExportUrl(recordId) {
    return `${API_BASE}/history/${encodeURIComponent(recordId)}/export-pdf`
  },

  deleteHistory(recordId) {
    return request(`/history/${encodeURIComponent(recordId)}`, { method: 'DELETE' })
  },

  getKnowledge(keyword = '') {
    const qs = keyword ? `?keyword=${encodeURIComponent(keyword)}` : ''
    return request(`/knowledge${qs}`)
  },

  getKnowledgeStats() {
    return request('/knowledge/stats')
  },

  addKnowledge(payload) {
    return request('/knowledge', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
  },

  deleteKnowledge(id) {
    return request(`/knowledge/${encodeURIComponent(id)}`, { method: 'DELETE' })
  },

  searchKnowledge(payload) {
    return request('/knowledge/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
  },

  getBenchmarkRuns() {
    return request('/benchmark/runs')
  },

  runBenchmark(payload) {
    return request('/benchmark/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
  },

  getBenchmarkDataset() {
    return request('/benchmark/dataset')
  },

  async detectSingle(formData) {
    const resp = await fetch(`${API_BASE}/detect/single`, {
      method: 'POST',
      body: formData,
    })
    if (!resp.ok) {
      let msg = `单模型基线对比失败 (${resp.status})`
      try {
        const err = await resp.json()
        msg = err.detail || msg
      } catch {
        // ignore
      }
      throw new Error(msg)
    }
    return resp.json()
  },

  async detectCompare(formData) {
    const resp = await fetch(`${API_BASE}/detect/compare`, {
      method: 'POST',
      body: formData,
    })
    if (!resp.ok) {
      let msg = `同屏对比失败 (${resp.status})`
      try {
        const err = await resp.json()
        msg = err.detail || msg
      } catch {
        // ignore
      }
      throw new Error(msg)
    }
    return resp.json()
  },

  getBenchmarkExportUrl(runId) {
    return `${API_BASE}/benchmark/export/${encodeURIComponent(runId)}`
  },

  getSettings() {
    return request('/settings')
  },

  updateSettings(payload) {
    return request('/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
  },

  testConnection(payload) {
    return request('/settings/test-connection', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
  },

  listRemoteModels(payload) {
    return request('/settings/list-models', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
  },
}

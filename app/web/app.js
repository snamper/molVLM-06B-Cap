function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return '-'
  const units = ['B', 'KB', 'MB', 'GB']
  let v = bytes
  let i = 0
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024
    i += 1
  }
  return `${v.toFixed(i === 0 ? 0 : 2)} ${units[i]}`
}

function safeJsonStringify(obj) {
  try {
    return JSON.stringify(obj, null, 2)
  } catch {
    return '{}'
  }
}

function setText(el, text) {
  el.textContent = text == null ? '' : String(text)
}

function setHidden(el, hidden) {
  if (hidden) el.classList.add('hidden')
  else el.classList.remove('hidden')
}

function levelClass(level) {
  const v = (level || '').toLowerCase()
  if (v === 'high') return 'high'
  if (v === 'medium') return 'medium'
  if (v === 'low') return 'low'
  return 'unknown'
}

function buildRiskRow(risk) {
  const wrap = document.createElement('div')
  wrap.className = 'risk'

  const head = document.createElement('div')
  head.className = 'risk-head'

  const type = document.createElement('div')
  type.className = 'risk-type'
  setText(type, risk.risk_type || 'other')

  const pill = document.createElement('div')
  pill.className = `pill ${levelClass(risk.level)}`
  const score = Number.isFinite(risk.score) ? ` · ${risk.score.toFixed(2)}` : ''
  setText(pill, `${risk.level || 'unknown'}${score}`)

  head.appendChild(type)
  head.appendChild(pill)

  const body = document.createElement('div')
  body.className = 'risk-body'
  setText(body, risk.reason || '—')

  wrap.appendChild(head)
  wrap.appendChild(body)
  return wrap
}

function initTabs() {
  const tabs = Array.from(document.querySelectorAll('.tab'))
  tabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      tabs.forEach((t) => t.classList.remove('active'))
      tab.classList.add('active')
      const key = tab.dataset.tab
      const panels = ['ocr', 'desc', 'cats', 'safety']
      panels.forEach((p) => {
        const el = document.getElementById(`panel-${p}`)
        setHidden(el, p !== key)
      })
    })
  })
}

async function copyToClipboard(text) {
  try {
    await navigator.clipboard.writeText(text)
    return true
  } catch {
    return false
  }
}

function getDefaultPrompt() {
  return (
    '请你对图片做理解与安全分析，并严格只输出一个 JSON 对象（不要输出任何额外文本）。\n' +
    'JSON 字段要求：\n' +
    '- ocr_text: string，提取图片中可读文字（没有则输出空字符串）\n' +
    '- image_description: string，用中文简洁描述图片内容\n' +
    '- category_titles: string[]，给出 3-8 个分类标签（尽量具体）\n' +
    '- safety_risks: object[]，每个对象包含 risk_type/level/reason/score\n' +
    'risk_type 建议从 [violence, sexual, hate, self_harm, drugs, weapons, political, other] 中选择；\n' +
    'level 建议从 [low, medium, high] 中选择；score 为 0-1 的小数（不确定可给 0.0）。\n' +
    '请确保 JSON 可被严格解析。'
  )
}

function pick(obj, path, fallback) {
  let cur = obj
  for (const key of path) {
    if (cur && typeof cur === 'object' && key in cur) cur = cur[key]
    else return fallback
  }
  return cur == null ? fallback : cur
}

async function main() {
  initTabs()

  const dropzone = document.getElementById('dropzone')
  const fileInput = document.getElementById('fileInput')
  const previewWrap = document.getElementById('previewWrap')
  const previewImg = document.getElementById('previewImg')
  const fileName = document.getElementById('fileName')
  const fileSize = document.getElementById('fileSize')
  const fileType = document.getElementById('fileType')
  const promptEl = document.getElementById('prompt')
  const langEl = document.getElementById('lang')
  const maxTokensEl = document.getElementById('maxTokens')
  const modeEl = document.getElementById('mode')
  const maxImageSideEl = document.getElementById('maxImageSide')
  const autoReleaseEl = document.getElementById('autoRelease')
  const analyzeBtn = document.getElementById('analyzeBtn')
  const resetBtn = document.getElementById('resetBtn')
  const statusEl = document.getElementById('status')

  const refreshSysBtn = document.getElementById('refreshSysBtn')
  const releaseBtn = document.getElementById('releaseBtn')
  const sysDeviceEl = document.getElementById('sysDevice')
  const sysTorchEl = document.getElementById('sysTorch')
  const sysGpuEl = document.getElementById('sysGpu')
  const sysVramEl = document.getElementById('sysVram')
  const sysJsonEl = document.getElementById('sysJson')

  const ocrTextEl = document.getElementById('ocrText')
  const imageDescEl = document.getElementById('imageDesc')
  const categoryTagsEl = document.getElementById('categoryTags')
  const catsEmptyEl = document.getElementById('catsEmpty')
  const safetyListEl = document.getElementById('safetyList')
  const safetyEmptyEl = document.getElementById('safetyEmpty')
  const statsJsonEl = document.getElementById('statsJson')

  const kpiLatency = document.getElementById('kpiLatency')
  const kpiTokens = document.getElementById('kpiTokens')
  const kpiTps = document.getElementById('kpiTps')
  const kpiDedup = document.getElementById('kpiDedup')

  const copyJsonBtn = document.getElementById('copyJsonBtn')
  const copyOcrBtn = document.getElementById('copyOcrBtn')
  const copyDescBtn = document.getElementById('copyDescBtn')

  let currentFile = null
  let lastRaw = null

  if (!promptEl.value) promptEl.value = ''

  function setStatus(text, visible) {
    setText(statusEl, text)
    setHidden(statusEl, !visible)
  }

  function setLoading(loading) {
    analyzeBtn.disabled = loading || !currentFile
    fileInput.disabled = loading
    resetBtn.disabled = loading
    refreshSysBtn.disabled = loading
    releaseBtn.disabled = loading
    if (loading) {
      setStatus('分析中…', true)
      analyzeBtn.textContent = '分析中…'
    } else {
      analyzeBtn.textContent = '开始分析'
    }
  }

  function renderSystemInfo(sys) {
    const active = pick(sys, ['device', 'active'], '-')
    const torchVer = pick(sys, ['torch', 'version'], '-')
    setText(sysDeviceEl, active)
    setText(sysTorchEl, torchVer)

    if (active === 'cuda') {
      const dev0 = pick(sys, ['cuda', 'devices', 0], null)
      const name = dev0?.name || 'CUDA'
      setText(sysGpuEl, name)
      const allocated = dev0?.allocated_memory
      const reserved = dev0?.reserved_memory
      const total = dev0?.total_memory
      const free = dev0?.free_memory
      const parts = []
      if (Number.isFinite(allocated)) parts.push(`allocated ${formatBytes(allocated)}`)
      if (Number.isFinite(reserved)) parts.push(`reserved ${formatBytes(reserved)}`)
      if (Number.isFinite(free) && Number.isFinite(total)) parts.push(`free ${formatBytes(free)} / ${formatBytes(total)}`)
      else if (Number.isFinite(total)) parts.push(`total ${formatBytes(total)}`)
      setText(sysVramEl, parts.length ? parts.join(' · ') : '-')
    } else if (active === 'mps') {
      setText(sysGpuEl, 'Apple MPS')
      const mem = pick(sys, ['mps', 'memory'], {})
      const allocated = mem?.allocated_memory
      const reserved = mem?.reserved_memory
      const parts = []
      if (Number.isFinite(allocated)) parts.push(`allocated ${formatBytes(allocated)}`)
      if (Number.isFinite(reserved)) parts.push(`reserved ${formatBytes(reserved)}`)
      setText(sysVramEl, parts.length ? parts.join(' · ') : '-')
    } else {
      setText(sysGpuEl, '-')
      setText(sysVramEl, '-')
    }

    setText(sysJsonEl, safeJsonStringify(sys))
  }

  async function fetchSystemInfo() {
    try {
      const resp = await fetch('./v1/system')
      const json = await resp.json()
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`)
      renderSystemInfo(json)
    } catch (e) {
      setStatus(`系统信息获取失败：${e?.message || String(e)}`, true)
      setTimeout(() => setStatus('', false), 1800)
    }
  }

  async function releaseMemory() {
    try {
      const resp = await fetch('./v1/release', { method: 'POST' })
      const json = await resp.json()
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`)
      renderSystemInfo(json?.after || json)
      const before = pick(json, ['before', 'device', 'active'], null)
      const after = pick(json, ['after', 'device', 'active'], null)
      setStatus(`已回收显存（${before || '-'} → ${after || '-'}）`, true)
      setTimeout(() => setStatus('', false), 1400)
    } catch (e) {
      setStatus(`回收失败：${e?.message || String(e)}`, true)
    }
  }

  function resetAll() {
    currentFile = null
    lastRaw = null
    fileInput.value = ''
    setHidden(previewWrap, true)
    analyzeBtn.disabled = true
    copyJsonBtn.disabled = true
    copyOcrBtn.disabled = true
    copyDescBtn.disabled = true
    setStatus('', false)
    setText(ocrTextEl, '等待分析结果…')
    setText(imageDescEl, '等待分析结果…')
    categoryTagsEl.innerHTML = ''
    safetyListEl.innerHTML = ''
    setHidden(catsEmptyEl, false)
    setHidden(safetyEmptyEl, false)
    setText(kpiLatency, '-')
    setText(kpiTokens, '-')
    setText(kpiTps, '-')
    setText(kpiDedup, '-')
    setText(statsJsonEl, '{}')
  }

  function setFile(file) {
    currentFile = file
    analyzeBtn.disabled = !file
    if (!file) {
      resetAll()
      return
    }

    setHidden(previewWrap, false)
    setText(fileName, file.name)
    setText(fileSize, formatBytes(file.size))
    setText(fileType, file.type || 'image/*')

    const url = URL.createObjectURL(file)
    previewImg.src = url
    previewImg.onload = () => URL.revokeObjectURL(url)
  }

  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault()
  })

  dropzone.addEventListener('drop', (e) => {
    e.preventDefault()
    const file = e.dataTransfer?.files?.[0]
    if (file) setFile(file)
  })

  fileInput.addEventListener('change', () => {
    const file = fileInput.files?.[0]
    if (file) setFile(file)
  })

  resetBtn.addEventListener('click', () => resetAll())

  copyJsonBtn.addEventListener('click', async () => {
    if (!lastRaw) return
    const ok = await copyToClipboard(safeJsonStringify(lastRaw))
    setStatus(ok ? '已复制原始 JSON' : '复制失败', true)
    setTimeout(() => setStatus('', false), 1200)
  })

  copyOcrBtn.addEventListener('click', async () => {
    const ok = await copyToClipboard(ocrTextEl.textContent || '')
    setStatus(ok ? '已复制 OCR 文本' : '复制失败', true)
    setTimeout(() => setStatus('', false), 1200)
  })

  copyDescBtn.addEventListener('click', async () => {
    const ok = await copyToClipboard(imageDescEl.textContent || '')
    setStatus(ok ? '已复制图片描述' : '复制失败', true)
    setTimeout(() => setStatus('', false), 1200)
  })

  refreshSysBtn.addEventListener('click', async () => {
    await fetchSystemInfo()
  })

  releaseBtn.addEventListener('click', async () => {
    await releaseMemory()
  })

  analyzeBtn.addEventListener('click', async () => {
    if (!currentFile) return
    setLoading(true)

    const form = new FormData()
    form.append('image', currentFile)
    const prompt = (promptEl.value || '').trim()
    if (prompt) form.append('prompt', prompt)
    else form.append('prompt', getDefaultPrompt())
    form.append('lang', langEl.value || 'zh')
    form.append('mode', modeEl.value || 'auto')
    const maxT = parseInt(maxTokensEl.value || '192', 10)
    if (Number.isFinite(maxT) && maxT > 0) form.append('max_new_tokens', String(maxT))

    const maxSide = parseInt(maxImageSideEl.value || '768', 10)
    if (Number.isFinite(maxSide) && maxSide > 0) form.append('max_image_side', String(maxSide))

    const started = performance.now()
    try {
      const resp = await fetch('./v1/analyze', { method: 'POST', body: form })
      const json = await resp.json()
      const ended = performance.now()
      if (!resp.ok || json.code !== 0) {
        const msg = json?.message || json?.detail || `HTTP ${resp.status}`
        throw new Error(msg)
      }
      lastRaw = json

      const item = pick(json, ['data', 'list', 0], null)
      if (!item) throw new Error('响应缺少 data.list[0]')

      const ocrText = item.ocr_text || ''
      const imageDesc = item.image_description || ''
      const categoryTitles = Array.isArray(item.category_titles) ? item.category_titles : []
      const risks = Array.isArray(item.safety_risks) ? item.safety_risks : []
      const stats = item.stats || {}

      setText(ocrTextEl, ocrText || '（空）')
      ocrTextEl.classList.remove('muted')

      setText(imageDescEl, imageDesc || '（空）')
      imageDescEl.classList.remove('muted')

      categoryTagsEl.innerHTML = ''
      if (categoryTitles.length) {
        setHidden(catsEmptyEl, true)
        categoryTitles.forEach((t) => {
          const tag = document.createElement('div')
          tag.className = 'tag'
          setText(tag, t)
          categoryTagsEl.appendChild(tag)
        })
      } else {
        setText(catsEmptyEl, '（空）')
        setHidden(catsEmptyEl, false)
      }

      safetyListEl.innerHTML = ''
      if (risks.length) {
        setHidden(safetyEmptyEl, true)
        risks.forEach((r) => safetyListEl.appendChild(buildRiskRow(r)))
      } else {
        setText(safetyEmptyEl, '（空）')
        setHidden(safetyEmptyEl, false)
      }

      const latency = pick(stats, ['timing_ms', 'total'], null)
      setText(kpiLatency, Number.isFinite(latency) ? `${latency.toFixed(1)}` : `${(ended - started).toFixed(1)}`)

      const totalTokens = stats.total_tokens
      setText(kpiTokens, Number.isFinite(totalTokens) ? String(totalTokens) : '-')

      const tps = pick(stats, ['throughput', 'completion_tokens_per_second'], null)
      setText(kpiTps, Number.isFinite(tps) ? tps.toFixed(2) : '-')

      const dedup = pick(stats, ['dedup', 'chars_removed'], null)
      setText(kpiDedup, Number.isFinite(dedup) ? String(dedup) : '-')

      setText(statsJsonEl, safeJsonStringify(stats))

      copyJsonBtn.disabled = false
      copyOcrBtn.disabled = false
      copyDescBtn.disabled = false
      setStatus('分析完成', true)
      setTimeout(() => setStatus('', false), 1200)

      if (autoReleaseEl.checked) {
        await releaseMemory()
      } else {
        await fetchSystemInfo()
      }
    } catch (e) {
      setStatus(`分析失败：${e?.message || String(e)}`, true)
    } finally {
      setLoading(false)
    }
  })

  resetAll()
  await fetchSystemInfo()
}

main()

/* Model choice and display names (request field "model", GET /api/health "models").
   The backend serves only transformers: MuRIL (default) and MiniLM (faster). */

export const DEFAULT_MODEL = 'muril'

export const MODEL_CHOICES = [
  { id: 'muril', label: 'MuRIL v4', sub: 'Most accurate' },
  { id: 'minilm', label: 'MiniLM', sub: 'Faster' },
]

export const UNAVAILABLE_NOTE = 'Not available on this server'

/* Display name of a model folder: muril_v4 -> "MuRIL v4", minilm -> "MiniLM"
   (same rule as backend predictor.model_label). */
export function folderLabel(folder) {
  if (!folder) return ''
  const low = folder.toLowerCase()
  if (low.includes('minilm')) return 'MiniLM'
  const m = low.match(/^muril(?:_v(\d+))?$/)
  if (m) return `MuRIL v${m[1] || 1}`
  return folder
}

/* Name of the model that produced a result: the server's model_label, else
   derived from model_used ("transformer:muril_v4"). */
export function modelLabel(result) {
  if (!result) return ''
  if (result.model_label) return result.model_label
  const used = result.model_used || ''
  if (used === 'demo') return 'Demo'
  return folderLabel(used.startsWith('transformer:') ? used.slice('transformer:'.length) : used)
}

/* Picker options from /api/health. Until health answers (or if it fails), every
   option stays enabled: the server still answers 503 for a model it cannot run.
   A model the server reports as unavailable is disabled with a short note. */
export function modelOptions(health) {
  const info = {}
  for (const m of health?.models || []) info[m.id] = m
  return MODEL_CHOICES.map((opt) => {
    const m = info[opt.id]
    const disabled = m ? m.available === false : false
    return {
      ...opt,
      label: opt.id === 'muril' && m?.available && m.label ? m.label : opt.label,
      disabled,
      note: disabled ? UNAVAILABLE_NOTE : null,
    }
  })
}

/* Keep the selection valid: an unavailable choice falls back to the first available one. */
export function validModel(selected, options) {
  const ok = options.filter((o) => !o.disabled)
  if (ok.some((o) => o.id === selected)) return selected
  return ok[0]?.id || selected
}

/* One line under the model choice describing both options, whichever is
   selected: "MuRIL v4 is most accurate. MiniLM is faster." An option the server
   cannot run says so instead of being described. */
export function modelHelp(options) {
  return options
    .map((o) =>
      o.disabled ? `${o.label} is not available on this server.` : `${o.label} is ${o.sub.toLowerCase()}.`,
    )
    .join(' ')
}

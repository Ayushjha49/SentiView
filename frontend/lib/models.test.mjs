import { test } from 'node:test'
import assert from 'node:assert/strict'
import { DEFAULT_MODEL, folderLabel, modelHelp, modelLabel, modelOptions, validModel } from './models.mjs'

const health = (minilmAvailable, murilLabel = 'MuRIL v4') => ({
  status: 'ok',
  models: [
    { id: 'muril', label: murilLabel, folder: 'muril_v4', loaded: true, available: true, note: null },
    {
      id: 'minilm',
      label: 'MiniLM',
      folder: 'minilm',
      loaded: false,
      available: minilmAvailable,
      note: null,
    },
  ],
})

test('display names replace "Transformer (muril_v4)"', () => {
  assert.equal(modelLabel({ model_used: 'transformer:muril_v4' }), 'MuRIL v4')
  assert.equal(modelLabel({ model_used: 'transformer:muril_v2' }), 'MuRIL v2')
  assert.equal(modelLabel({ model_used: 'transformer:minilm' }), 'MiniLM')
  assert.equal(modelLabel({ model_used: 'demo' }), 'Demo')
  assert.equal(modelLabel({ model_used: 'transformer:muril_v2', model_label: 'MuRIL v2' }), 'MuRIL v2')
  assert.equal(folderLabel('muril'), 'MuRIL v1')
})

test('picker: MuRIL is the default and both choices are offered', () => {
  assert.equal(DEFAULT_MODEL, 'muril')
  const opts = modelOptions(health(true))
  assert.deepEqual(
    opts.map((o) => [o.id, o.label, o.sub, o.disabled]),
    [
      ['muril', 'MuRIL v4', 'Most accurate', false],
      ['minilm', 'MiniLM', 'Faster', false],
    ],
  )
})

test('picker: MiniLM is disabled with a note when health says it is unavailable', () => {
  const minilm = modelOptions(health(false)).find((o) => o.id === 'minilm')
  assert.equal(minilm.disabled, true)
  assert.match(minilm.note, /not available/i)
})

test('picker: nothing is disabled before health answers', () => {
  assert.ok(modelOptions(null).every((o) => !o.disabled))
  assert.ok(modelOptions({ status: 'ok' }).every((o) => !o.disabled))
})

test('picker: the MuRIL label follows the model the server actually serves', () => {
  assert.equal(modelOptions(health(true, 'MuRIL v2'))[0].label, 'MuRIL v2')
})

test('a disabled selection falls back to an available model', () => {
  assert.equal(validModel('minilm', modelOptions(health(false))), 'muril')
  assert.equal(validModel('minilm', modelOptions(health(true))), 'minilm')
})

test('model help describes both options, using the label the server reports', () => {
  assert.equal(modelHelp(modelOptions(health(true))), 'MuRIL v4 is most accurate. MiniLM is faster.')
  assert.equal(modelHelp(modelOptions(null)), 'MuRIL v4 is most accurate. MiniLM is faster.')
  assert.equal(
    modelHelp(modelOptions(health(true, 'MuRIL v2'))),
    'MuRIL v2 is most accurate. MiniLM is faster.',
  )
  assert.equal(
    modelHelp(modelOptions(health(false))),
    'MuRIL v4 is most accurate. MiniLM is not available on this server.',
  )
})

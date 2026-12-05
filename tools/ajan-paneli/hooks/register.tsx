import { atom, read, update } from 'claude-code'
import type { EngineInterface, Register } from 'claude-code'

import type { AgentDef, Run, RunStatus } from '../types'

const PANE = 'ajan-paneli'
const TITLE = 'Ajanlar'
const AGENTS_DIR = '.claude/agents'
const STORE_KEY = 'runs-v1'

// Change a shape tag when that value's fields change: it declines what an
// earlier version stored, which outlives a reload.
const agents = atom({ plugin: 'ajan-paneli', key: 'agents' } as const, [], { shape: 'agents-1' })
const runs = atom({ plugin: 'ajan-paneli', key: 'runs' } as const, {}, { shape: 'runs-1' })
const open = atom({ plugin: 'ajan-paneli', key: 'open' } as const, null, { shape: 'open-1' })

// Short Turkish role labels and the order the pipeline runs in.
const ROLES: Record<string, string> = {
  'training-planner': 'Eğitimi planlar, config taslağı yazar',
  'experiment-runner': 'Planı uygular: eğitim, test, evaluate',
  'work-auditor': 'İşi denetler: ONAY veya DÜZELTME',
  'experiment-analyst': 'Sonuçları karşılaştırır, overfit bulur',
  'docs-tr': 'README ve docs dosyalarını günceller',
  'project-manager': 'Sana kısa durum raporu verir',
  'cem-hoca-reporter': 'Cem Hoca için sade özet hazırlar',
}
const ORDER = Object.keys(ROLES)

const FLOW = [
  'training-planner -> experiment-runner -> work-auditor',
  'experiment-analyst -> docs-tr -> work-auditor',
  'project-manager (sana)  |  cem-hoca-reporter (hocaya)',
]

function field(front: string, key: string): string {
  const m = front.match(new RegExp(`^${key}:\\s*(.*)$`, 'm'))
  return m?.[1]?.trim() ?? ''
}

function parseAgent(text: string, file: string): AgentDef | null {
  const m = text.match(/^---\n([\s\S]*?)\n---/)
  if (!m?.[1]) return null
  const front = m[1]
  return {
    name: field(front, 'name') || file.replace(/\.md$/, ''),
    description: field(front, 'description'),
    tools: field(front, 'tools'),
    model: field(front, 'model') || 'inherit',
  }
}

function ago(ms: number): string {
  const s = Math.max(0, Math.round((Date.now() - ms) / 1000))
  if (s < 60) return `${s} sn önce`
  if (s < 3600) return `${Math.round(s / 60)} dk önce`
  if (s < 86400) return `${Math.round(s / 3600)} sa önce`
  return `${Math.round(s / 86400)} gün önce`
}

function took(run: Run): string {
  const end = run.endedAt ?? Date.now()
  const s = Math.round((end - run.startedAt) / 1000)
  return s < 60 ? `${s} sn` : `${Math.round(s / 60)} dk`
}

const STATUS: Record<RunStatus, { label: string; color: string }> = {
  running: { label: 'çalışıyor', color: 'warning' },
  completed: { label: 'bitti', color: 'success' },
  failed: { label: 'hata', color: 'error' },
  stopped: { label: 'durduruldu', color: 'subtle' },
}

async function loadAgents($: EngineInterface) {
  let list: AgentDef[] = []
  try {
    const entries = await $.fs.list(AGENTS_DIR)
    for (const entry of entries) {
      if (entry.kind !== 'file' || !entry.name.endsWith('.md')) continue
      const def = parseAgent(await $.fs.read(`${AGENTS_DIR}/${entry.name}`), entry.name)
      if (def) list.push(def)
    }
  } catch {
    list = []
  }
  const rank = (n: string) => (ORDER.includes(n) ? ORDER.indexOf(n) : ORDER.length)
  list.sort((a, b) => rank(a.name) - rank(b.name) || a.name.localeCompare(b.name))
  await update($, agents, () => list)
}

// Never throws: the panel must not block or break an agent's run.
async function setRun($: EngineInterface, name: string, fn: (run: Run | undefined) => Run) {
  try {
    await update($, runs, all => ({ ...all, [name]: fn(all[name]) }))
    await $.store.set(STORE_KEY, await read($, runs))
  } catch {
    // keep the agent running even if the panel's state cannot be written
  }
}

async function isKnown($: EngineInterface, name: string): Promise<boolean> {
  try {
    return (await read($, agents)).some(a => a.name === name)
  } catch {
    return false
  }
}

export const register: Register = on => {
  on('session.start', async ($, e, next) => {
    await $.command.register({
      name: 'ajanlar',
      description: 'Alt ajan panelini açar ve ajan listesini yeniler',
    })
    const saved = (await $.store.get(STORE_KEY).catch(() => undefined)) as Record<string, Run> | undefined
    if (saved && typeof saved === 'object') {
      // A run left "running" by an earlier session can no longer finish.
      const fixed: Record<string, Run> = {}
      for (const [name, run] of Object.entries(saved)) {
        fixed[name] = run.status === 'running' ? { ...run, status: 'stopped' } : run
      }
      await update($, runs, current => ({ ...fixed, ...current }))
    }
    await loadAgents($)
    void $.ui.open({ id: PANE, title: TITLE })
    return next(e)
  })

  on('command.run', { command: 'ajanlar' }, async $ => {
    await loadAgents($)
    await $.ui.open({ id: PANE, title: TITLE })
    return { text: 'Ajan paneli açıldı.' }
  })

  on('agent.spawn', async ($, e, next) => {
    if (!(await isKnown($, e.subagentType))) return next(e)
    await setRun($, e.subagentType, () => ({
      status: 'running',
      task: e.description,
      startedAt: Date.now(),
    }))
    const result = await next(e)
    if (result.agentId) {
      const agentId = result.agentId
      await setRun($, e.subagentType, run => ({ ...(run as Run), agentId }))
    }
    if (result.deny) {
      await setRun($, e.subagentType, run => ({ ...(run as Run), status: 'failed', endedAt: Date.now() }))
    }
    return result
  })

  on('agent.report', async ($, e, next) => {
    if (await isKnown($, e.subagentType)) {
      await setRun($, e.subagentType, run => ({
        task: run?.task ?? '',
        startedAt: run?.startedAt ?? Date.now(),
        agentId: run?.agentId,
        status: e.status,
        endedAt: Date.now(),
        report: e.text.slice(0, 4000),
      }))
    }
    return next(e)
  })

  on('ui.render', { component: 'Pane', requestId: PANE }, async ($, e) => {
    const { Box, Text, Button } = $.ui.resolve(e)
    const list = await read($, agents)
    const all = await read($, runs)
    const shown = await read($, open)
    const narrow = e.props.placement === 'widget'

    const ask = (text: string) => () => $.prompt.fill({ text, mode: 'replace' })

    if (narrow) {
      const busy = list.filter(a => all[a.name]?.status === 'running').length
      return (
        <Box flexDirection="column">
          <Text bold>{list.length} ajan</Text>
          <Text dimColor>{busy > 0 ? `${busy} tanesi çalışıyor` : 'hepsi boşta'}</Text>
        </Box>
      )
    }

    return (
      <Box flexDirection="column" gap={1}>
        <Box flexDirection="column">
          <Text bold>Akış</Text>
          {FLOW.map(line => (
            <Text key={line} dimColor>
              {line}
            </Text>
          ))}
        </Box>

        {list.length === 0 && (
          <Text dimColor>{AGENTS_DIR} klasöründe ajan bulunamadı. /ajanlar ile yenile.</Text>
        )}

        {list.map(agent => {
          const run = all[agent.name]
          const st = run ? STATUS[run.status] : undefined
          const isOpen = shown === agent.name
          return (
            <Box key={agent.name} flexDirection="column" borderStyle="round" paddingX={1}>
              <Box flexDirection="row" justifyContent="space-between">
                <Text bold>{agent.name}</Text>
                <Text color={st?.color ?? 'subtle'}>{st?.label ?? 'boşta'}</Text>
              </Box>
              <Text>{ROLES[agent.name] ?? agent.description.split('. ')[0]}</Text>
              <Text dimColor>
                model: {agent.model} · araçlar: {agent.tools || 'hepsi'}
              </Text>
              {run && (
                <Text dimColor>
                  son iş: {run.task || '—'} · {run.status === 'running' ? `${took(run)} sürüyor` : `${ago(run.endedAt ?? run.startedAt)}, ${took(run)}`}
                </Text>
              )}
              <Box flexDirection="row" gap={1}>
                <Button key="talk" onPress={ask(`${agent.name} ajanını kullanarak: `)}>
                  Görev ver
                </Button>
                <Button key="about" onPress={ask(`${agent.name} ajanı ne yapıyor, ne zaman kullanmalıyım? Dosyası: ${AGENTS_DIR}/${agent.name}.md`)}>
                  Hakkında konuş
                </Button>
                {run?.report && (
                  <Button key="report" onPress={() => update($, open, cur => (cur === agent.name ? null : agent.name))}>
                    {isOpen ? 'Raporu gizle' : 'Son rapor'}
                  </Button>
                )}
                {run?.status === 'running' && run.agentId && (
                  <Button key="watch" onPress={() => $.ui.view({ agentId: run.agentId })}>
                    İzle
                  </Button>
                )}
              </Box>
              {isOpen && run?.report && <Text>{run.report}</Text>}
            </Box>
          )
        })}

        <Box flexDirection="row" gap={1}>
          <Button key="status" variant="primary" onPress={ask('project-manager ile kısa bir durum raporu ver.')}>
            Durum raporu
          </Button>
          <Button key="cem" onPress={ask('cem-hoca-reporter ile bu haftanın özetini hazırla.')}>
            Cem Hoca özeti
          </Button>
          <Button key="refresh" onPress={() => loadAgents($)}>
            Yenile
          </Button>
        </Box>
      </Box>
    )
  })
}

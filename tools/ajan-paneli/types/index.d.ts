export type AgentDef = {
  name: string
  description: string
  tools: string
  model: string
}

export type RunStatus = 'running' | 'completed' | 'failed' | 'stopped'

export type Run = {
  status: RunStatus
  task: string
  startedAt: number
  endedAt?: number
  agentId?: string
  report?: string
}

declare module 'claude-code' {
  interface PluginState {
    'ajan-paneli': {
      agents: Shaped<AgentDef[]>
      runs: Shaped<Record<string, Run>>
      open: Shaped<string | null>
    }
  }
}

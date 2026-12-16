const tabs = new Set(['docking', 'analyze', 'studio', 'md', 'affinity']);

export function resolveInitialTab({ requestedTab, transportKind, hideHud = false, selfTest = false }) {
  if (hideHud || selfTest) return 'studio';
  if (tabs.has(requestedTab)) return requestedTab;
  return transportKind === 'vite-static' ? 'analyze' : 'docking';
}

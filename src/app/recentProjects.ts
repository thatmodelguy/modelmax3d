// Pure recent-project helpers for the browser app.
// Keep in sync with desktop/recentProjects.cjs (used by Electron main).

export const RECENT_PROJECTS_KEY = 'modelmax3d.recentProjects';
export const MAX_RECENT_PROJECTS = 8;

function recentKey(filePath: string): string {
  return filePath.trim().toLowerCase();
}

/** Clean a stored recent-project list: strings only, newest first, no duplicates. */
export function parseRecentProjects(raw: string | null | undefined): string[] {
  if (!raw) return [];
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const result: string[] = [];
    const seen = new Set<string>();
    for (const item of parsed) {
      if (typeof item !== 'string') continue;
      const filePath = item.trim();
      if (!filePath) continue;
      const key = recentKey(filePath);
      if (seen.has(key)) continue;
      seen.add(key);
      result.push(filePath);
      if (result.length >= MAX_RECENT_PROJECTS) break;
    }
    return result;
  } catch {
    return [];
  }
}

/** Move a project path to the top of the recent list. */
export function addRecentProject(list: readonly string[], filePath: string): string[] {
  const trimmed = filePath.trim();
  if (!trimmed) return [...list];
  const key = recentKey(trimmed);
  return [trimmed, ...list.filter((item) => recentKey(item) !== key)].slice(0, MAX_RECENT_PROJECTS);
}

/** Drop a project path from the recent list. */
export function removeRecentProject(list: readonly string[], filePath: string): string[] {
  const key = recentKey(filePath);
  return list.filter((item) => recentKey(item) !== key);
}

/** Short file name shown in the Open Recent submenu. */
export function recentProjectLabel(filePath: string): string {
  return filePath.split(/[\\/]/).pop() || filePath;
}

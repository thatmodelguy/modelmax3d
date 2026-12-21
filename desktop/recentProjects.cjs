// Keep in sync with src/app/recentProjects.ts (browser copy).
const RECENT_PROJECTS_KEY = 'modelmax3d.recentProjects';
const MAX_RECENT_PROJECTS = 8;

function recentKey(filePath) {
  return filePath.trim().toLowerCase();
}

/** Clean a stored recent-project list: strings only, newest first, no duplicates. */
function parseRecentProjects(raw) {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const result = [];
    const seen = new Set();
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
function addRecentProject(list, filePath) {
  const trimmed = filePath.trim();
  if (!trimmed) return [...list];
  const key = recentKey(trimmed);
  return [trimmed, ...list.filter((item) => recentKey(item) !== key)].slice(
    0,
    MAX_RECENT_PROJECTS,
  );
}

/** Drop a project path from the recent list. */
function removeRecentProject(list, filePath) {
  const key = recentKey(filePath);
  return list.filter((item) => recentKey(item) !== key);
}

/** Short file name shown in the Open Recent submenu. */
function recentProjectLabel(filePath) {
  return filePath.split(/[\\/]/).pop() || filePath;
}

module.exports = {
  RECENT_PROJECTS_KEY,
  MAX_RECENT_PROJECTS,
  parseRecentProjects,
  addRecentProject,
  removeRecentProject,
  recentProjectLabel,
};

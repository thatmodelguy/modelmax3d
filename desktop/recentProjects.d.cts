export const RECENT_PROJECTS_KEY: string;
export const MAX_RECENT_PROJECTS: number;
export function parseRecentProjects(raw: string | null | undefined): string[];
export function addRecentProject(list: readonly string[], filePath: string): string[];
export function removeRecentProject(list: readonly string[], filePath: string): string[];
export function recentProjectLabel(filePath: string): string;

import { describe, expect, it } from 'vitest';
import {
  MAX_RECENT_PROJECTS,
  addRecentProject,
  parseRecentProjects,
  recentProjectLabel,
  removeRecentProject,
} from '../src/app/recentProjects';

describe('recent projects list', () => {
  it('reads valid paths, drops bad values, and removes duplicates', () => {
    const raw = JSON.stringify([
      'C:\\Work\\Room.modelmax.json',
      '',
      12,
      'c:\\work\\room.modelmax.json',
      '  C:\\Work\\House.modelmax.json  ',
    ]);
    expect(parseRecentProjects(raw)).toEqual([
      'C:\\Work\\Room.modelmax.json',
      'C:\\Work\\House.modelmax.json',
    ]);
  });

  it('returns an empty list for missing or damaged data', () => {
    expect(parseRecentProjects(null)).toEqual([]);
    expect(parseRecentProjects('not json')).toEqual([]);
    expect(parseRecentProjects(JSON.stringify({ path: 'C:\\Work\\Room.modelmax.json' }))).toEqual([]);
  });

  it('moves an opened project to the top and keeps only the newest entries', () => {
    const list = Array.from({ length: MAX_RECENT_PROJECTS }, (_, i) => `C:\\Work\\P${i}.modelmax.json`);
    expect(addRecentProject(list, 'C:\\Work\\Old.modelmax.json')).toHaveLength(MAX_RECENT_PROJECTS);
    expect(addRecentProject(list, 'C:\\Work\\Old.modelmax.json')[0]).toBe(
      'C:\\Work\\Old.modelmax.json',
    );
    expect(addRecentProject(list, 'C:\\Work\\P3.modelmax.json')[0]).toBe(
      'C:\\Work\\P3.modelmax.json',
    );
    expect(addRecentProject(list, 'C:\\Work\\P3.modelmax.json')).toHaveLength(MAX_RECENT_PROJECTS);
    expect(addRecentProject(list, 'C:\\Work\\P3.modelmax.json')[1]).toBe(
      'C:\\Work\\P0.modelmax.json',
    );
  });

  it('removes a project path without matching case', () => {
    const list = ['C:\\Work\\Room.modelmax.json', 'C:\\Work\\House.modelmax.json'];
    expect(removeRecentProject(list, 'c:\\work\\room.modelmax.json')).toEqual([
      'C:\\Work\\House.modelmax.json',
    ]);
  });

  it('uses the file name for the menu label', () => {
    expect(recentProjectLabel('C:\\Work\\Room.modelmax.json')).toBe('Room.modelmax.json');
    expect(recentProjectLabel('C:/Work/Plan.json')).toBe('Plan.json');
  });
});

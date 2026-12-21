import { describe, expect, it, vi } from 'vitest';
import {
  buildAppMenuTemplate,
  type AppMenuItem,
  type DesktopMenuAction,
} from '../desktop/appMenu.cjs';
import { parseRecentProjects } from '../desktop/recentProjects.cjs';

function itemLabel(item: AppMenuItem): string {
  return item.label ?? item.role ?? item.type ?? '';
}

function submenuItems(item: AppMenuItem): AppMenuItem[] {
  return (item.submenu ?? []).filter((entry) => entry.type !== 'separator');
}

describe('desktop application menu', () => {
  it('puts the file actions under File and Settings to the right of Window', () => {
    const actions: string[] = [];
    const template = buildAppMenuTemplate({
      platform: 'win32',
      onAction: (action) => actions.push(action),
    });

    expect(template.map(itemLabel)).toEqual([
      'File',
      'editMenu',
      'viewMenu',
      'windowMenu',
      'Settings',
    ]);

    const file = template[0];
    const fileItems = submenuItems(file);
    expect(fileItems.map(itemLabel)).toEqual([
      'New',
      'Open',
      'Open Recent',
      'Save',
      'Save As',
      'Export',
      'Import Image',
      'Import SKP',
      'quit',
    ]);

    const expected: Array<[string, DesktopMenuAction]> = [
      ['New', 'new'],
      ['Open', 'open'],
      ['Save', 'save'],
      ['Save As', 'save-as'],
      ['Export', 'export'],
      ['Import Image', 'import-image'],
      ['Import SKP', 'import-skp'],
    ];
    for (const [label, action] of expected) {
      fileItems.find((item) => item.label === label)?.click?.();
      expect(actions.at(-1)).toBe(action);
    }
    expect(fileItems.find((item) => item.label === 'Save As')?.accelerator).toBe(
      'CmdOrCtrl+Shift+S',
    );

    const settings = template[4];
    submenuItems(settings)[0].click?.();
    expect(actions.at(-1)).toBe('settings');
  });

  it('lists recent projects under Open Recent and opens the chosen path', () => {
    const onAction = vi.fn();
    const template = buildAppMenuTemplate({
      platform: 'win32',
      recentProjects: ['C:\\Work\\Room.modelmax.json', 'D:\\House.json'],
      onAction,
    });
    const recent = submenuItems(template[0]).find((item) => item.label === 'Open Recent')!;
    const items = recent.submenu ?? [];
    expect(items.map((item) => item.label)).toEqual(['Room.modelmax.json', 'House.json']);
    items[1].click?.();
    expect(onAction).toHaveBeenCalledWith('open-recent', 'D:\\House.json');
  });

  it('disables Open Recent when the stored recent list is empty or invalid', () => {
    const template = buildAppMenuTemplate({ platform: 'win32' });
    const recent = submenuItems(template[0]).find((item) => item.label === 'Open Recent')!;
    expect(recent.submenu).toEqual([
      { label: 'No recent projects', enabled: false },
    ]);

    expect(parseRecentProjects(null)).toEqual([]);
    expect(parseRecentProjects('not json')).toEqual([]);
    expect(
      parseRecentProjects(
        JSON.stringify([' C:\\One.json ', 4, 'c:\\one.json', 'C:\\Two.json', '', null]),
      ),
    ).toEqual(['C:\\One.json', 'C:\\Two.json']);
    const many = Array.from({ length: 12 }, (_, index) => `C:\\Project ${index}.json`);
    expect(parseRecentProjects(JSON.stringify(many))).toHaveLength(8);
  });
});

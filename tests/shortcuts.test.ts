import { describe, expect, it } from 'vitest';
import { RESERVED_SHORTCUTS, TOOL_SHORTCUTS, toolShortcutFor } from '../src/core/shortcuts';

describe('tool shortcuts', () => {
  it('maps the implemented tools to their SketchUp keys', () => {
    expect(TOOL_SHORTCUTS).toEqual({
      ' ': 'select',
      l: 'line',
      c: 'circle',
      a: 'arc',
      f: 'follow',
      o: 'offset',
      e: 'eraser',
      h: 'hide',
      m: 'move',
      p: 'pushpull',
      q: 'rotate',
      r: 'box',
      s: 'scale',
      v: 'bevel',
      b: 'paint',
      t: 'tape',
      i: 'image',
    });
    for (const [key, tool] of Object.entries(TOOL_SHORTCUTS)) {
      expect(toolShortcutFor(key)).toBe(tool);
      expect(toolShortcutFor(key.toUpperCase())).toBe(tool);
    }
  });

  it('keeps the SketchUp reserved keys free of tools', () => {
    expect(RESERVED_SHORTCUTS).toEqual([
      [' ', true], // Lasso Select
    ]);
    for (const [key, shiftKey] of RESERVED_SHORTCUTS) {
      expect(toolShortcutFor(key, shiftKey)).toBeNull();
      expect(toolShortcutFor(key.toUpperCase(), shiftKey)).toBeNull();
      if (!shiftKey) expect(TOOL_SHORTCUTS[key]).toBeUndefined();
    }
  });

  it('does not switch tools for shifted keys', () => {
    for (const key of Object.keys(TOOL_SHORTCUTS)) {
      expect(toolShortcutFor(key, true)).toBeNull();
    }
    expect(toolShortcutFor('x')).toBeNull();
  });
});

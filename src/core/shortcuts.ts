/**
 * SketchUp-style shortcuts for implemented tools.
 * Reserved for planned tools: Shift+Space (Lasso Select).
 */
export const TOOL_SHORTCUTS: Record<string, string> = {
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
};

/** Shortcuts kept free for planned tools, as [key, shiftKey]. */
export const RESERVED_SHORTCUTS: ReadonlyArray<[key: string, shiftKey: boolean]> = [
  [' ', true], // Lasso Select
];

/** Tool for a key press, or null when the key is not a tool shortcut. */
export function toolShortcutFor(key: string, shiftKey = false): string | null {
  if (shiftKey) return null;
  return TOOL_SHORTCUTS[key.toLowerCase()] ?? null;
}

import { describe, expect, it } from 'vitest';
import { History } from '../src/core/history';

describe('History', () => {
  it('keeps recent steps and undo / redo restores them in order', () => {
    const history = new History({ maxSteps: 2, maxBytes: 1000 });
    history.record('s1');
    history.record('s2');
    history.record('s3');

    expect(history.canUndo()).toBe(true);
    expect(history.undo('current')).toBe('s3');
    expect(history.undo('s3')).toBe('s2');
    expect(history.undo('s2')).toBeNull();
    expect(history.canUndo()).toBe(false);
    expect(history.canRedo()).toBe(true);

    expect(history.redo('s2')).toBe('s3');
    expect(history.redo('s3')).toBe('current');
    expect(history.canRedo()).toBe(false);
    expect(history.redo('current')).toBeNull();
    expect(history.undo('current')).toBe('s3');
  });

  it('drops the oldest snapshots when the memory limit is reached', () => {
    // Each string is 30 code units, estimated as 60 bytes. Three fit in 200 bytes.
    const history = new History({ maxBytes: 200 });
    const state = (n: number) => `state-${String(n).padStart(24, '0')}`;
    for (let i = 1; i <= 5; i++) history.record(state(i));

    expect(history.undo('now')).toBe(state(5));
    expect(history.undo(state(5))).toBe(state(4));
    expect(history.undo(state(4))).toBe(state(3));
    expect(history.undo(state(3))).toBeNull();

    // Redo still steps forward through the kept states.
    expect(history.redo(state(3))).toBe(state(4));
    expect(history.redo(state(4))).toBe(state(5));
    expect(history.redo(state(5))).toBe('now');
    expect(history.redo('now')).toBeNull();
  });

  it('always keeps the newest snapshot even when it is larger than the limit', () => {
    const history = new History({ maxBytes: 50 });
    const huge = 'x'.repeat(100); // 200 estimated bytes, over the 50 byte cap.
    history.record(huge);
    expect(history.canUndo()).toBe(true);
    expect(history.undo('current')).toBe(huge);
    expect(history.undo(huge)).toBeNull();

    // A new edit drops older snapshots and keeps the newest huge one.
    history.record('older');
    history.record(huge + 'y');
    expect(history.undo('current')).toBe(huge + 'y');
    expect(history.undo(huge + 'y')).toBeNull();
  });

  it('clears redo after a new edit and on clear', () => {
    const history = new History();
    history.record('s1');
    expect(history.undo('current')).toBe('s1');
    expect(history.canRedo()).toBe(true);
    history.record('s2');
    expect(history.canRedo()).toBe(false);
    expect(history.redo('current')).toBeNull();

    history.clear();
    expect(history.canUndo()).toBe(false);
    expect(history.canRedo()).toBe(false);
    expect(history.undo('current')).toBeNull();
  });
});

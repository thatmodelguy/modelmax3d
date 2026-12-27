/** Most undo steps kept, even when the memory cap has room for more. */
export const HISTORY_MAX_STEPS = 200;

/** Undo snapshots drop oldest entries when their estimated memory passes 64 MB. */
export const HISTORY_MAX_BYTES = 64 * 1024 * 1024;

export interface HistoryOptions {
  maxSteps?: number;
  maxBytes?: number;
}

/** Safe estimate of a snapshot string in memory: two bytes per UTF-16 code unit. */
function stateBytes(state: string): number {
  return state.length * 2;
}

/** Undo / redo with full snapshots. Old history is dropped as snapshot memory grows. */
export class History {
  private undoStack: string[] = [];
  private redoStack: string[] = [];
  private readonly limit: number;
  private readonly maxBytes: number;

  constructor(options: HistoryOptions = {}) {
    this.limit = options.maxSteps ?? HISTORY_MAX_STEPS;
    this.maxBytes = options.maxBytes ?? HISTORY_MAX_BYTES;
  }

  record(before: string): void {
    this.undoStack.push(before);
    if (this.undoStack.length > this.limit) this.undoStack.shift();
    this.redoStack = [];
    let total = 0;
    for (const state of this.undoStack) total += stateBytes(state);
    // Always keep the newest state so even a snapshot larger than the cap can be undone.
    while (this.undoStack.length > 1 && total > this.maxBytes) {
      total -= stateBytes(this.undoStack.shift()!);
    }
  }

  undo(current: string): string | null {
    const state = this.undoStack.pop();
    if (state === undefined) return null;
    this.redoStack.push(current);
    return state;
  }

  redo(current: string): string | null {
    const state = this.redoStack.pop();
    if (state === undefined) return null;
    this.undoStack.push(current);
    return state;
  }

  canUndo(): boolean {
    return this.undoStack.length > 0;
  }

  canRedo(): boolean {
    return this.redoStack.length > 0;
  }

  clear(): void {
    this.undoStack = [];
    this.redoStack = [];
  }
}

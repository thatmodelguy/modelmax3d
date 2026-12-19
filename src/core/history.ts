/** Undo / redo with full snapshots. The model is small, so snapshots are cheap and safe. */
export class History {
  private undoStack: string[] = [];
  private redoStack: string[] = [];
  private readonly limit = 200;

  record(before: string): void {
    this.undoStack.push(before);
    if (this.undoStack.length > this.limit) this.undoStack.shift();
    this.redoStack = [];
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

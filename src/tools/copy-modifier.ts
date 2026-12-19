import type { App } from '../app';

/** A modifier press and release shorter than this (milliseconds) toggles copy mode. */
const COPY_TAP_MS = 300;

function isCopyKey(key: string): boolean {
  return key === 'Control' || key === 'Alt' || key === 'Meta';
}

function isCopyPointer(e: PointerEvent | undefined): boolean {
  return !!e && (e.ctrlKey || e.altKey || e.metaKey);
}

/** Shared copy-mode state for tools that can hold or tap Ctrl while transforming. */
export class CopyModifier {
  private sticky = false;
  private keyDown = false;
  private keyUsed = false;
  private keyDownAt = 0;

  get active(): boolean {
    return this.sticky || this.keyDown;
  }

  get held(): boolean {
    return this.keyDown;
  }

  reset(): void {
    this.sticky = false;
    this.keyDown = false;
    this.keyUsed = false;
  }

  /** Update copy state from a pointer press that carries a copy modifier. */
  press(app: App, e: PointerEvent | undefined, after?: () => void): void {
    if (!isCopyPointer(e)) return;
    if (!this.keyDown) {
      this.keyDown = true;
      this.keyDownAt = performance.now();
    }
    this.keyUsed = true;
    this.refresh(app, after);
  }

  markUsed(): void {
    if (this.keyDown) this.keyUsed = true;
  }

  /** Show or hide the modifier badge, then run the tool's preview refresh. */
  refresh(app: App, after?: () => void): void {
    if (this.active) app.showModifierBadge('+');
    else app.hideModifierBadge();
    after?.();
  }

  clearHeld(): void {
    this.keyDown = false;
  }

  onKeyDown(app: App, e: KeyboardEvent, after?: () => void): boolean {
    if (!isCopyKey(e.key)) return false;
    if (e.repeat || this.keyDown) return true;
    this.keyDown = true;
    this.keyUsed = false;
    this.keyDownAt = performance.now();
    this.refresh(app, after);
    return true;
  }

  onKeyUp(app: App, e: KeyboardEvent, after?: () => void): void {
    if (!isCopyKey(e.key) || !this.keyDown) return;
    const quick = performance.now() - this.keyDownAt < COPY_TAP_MS;
    const used = this.keyUsed;
    this.keyDown = false;
    if (quick && !used) this.sticky = !this.sticky;
    this.refresh(app, after);
  }

  onChord(app: App, after?: () => void): void {
    if (!this.keyDown) return;
    this.keyUsed = true;
    this.keyDown = false;
    this.refresh(app, after);
  }
}

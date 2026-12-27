import type { App } from '../app';

export interface Tool {
  readonly id: string;
  readonly name: string;
  /** Label of the measurement box, or null when the tool takes no typed value. */
  readonly measurementLabel: string | null;
  readonly placeholder?: string;
  /** Example text for the measurement box when the unit system is metric. */
  readonly metricPlaceholder?: string;
  readonly hint: string;
  activate?(app: App): void;
  deactivate?(app: App): void;
  onMove(app: App, e?: PointerEvent): void;
  /** True while a drag is in progress, so hover inference can be skipped. */
  isDragging?(): boolean;
  onPointerDown(app: App, e: PointerEvent): void;
  /** Pointer button released on the 3D view. */
  onPointerUp?(app: App, e: PointerEvent): void;
  /** Typed value changed, for a live preview before Enter. */
  onInput?(app: App, text: string): void;
  /** Typed value submitted with Enter. Return true to keep the box focused. */
  onSubmit?(app: App, text: string): boolean;
  /** Escape pressed. */
  onCancel?(app: App): void;
  /** Return true when the key was used. */
  onKeyDown?(app: App, e: KeyboardEvent): boolean;
  /** Key released (for modifier keys). */
  onKeyUp?(app: App, e: KeyboardEvent): void;
  /** Mouse wheel used by the tool. Return true to consume the event. */
  onWheel?(app: App, e: WheelEvent): boolean;
  /** A modifier key was pressed together with another key as a shortcut. */
  onModifierChord?(app: App): void;
  /** The window lost focus. */
  onBlur?(app: App): void;
}

export interface UpdateInfo {
  version?: string;
}

export interface AutoUpdaterLike {
  autoDownload: boolean;
  autoInstallOnAppQuit: boolean;
  checkForUpdates(): Promise<unknown>;
  quitAndInstall(): void;
  on(event: 'error', listener: (error: unknown) => void): unknown;
  on(event: 'update-downloaded', listener: (info: UpdateInfo) => void | Promise<void>): unknown;
}

export interface UpdateDialog {
  showMessageBox(options: unknown): Promise<{ response: number }>;
  showMessageBox(win: unknown, options: unknown): Promise<{ response: number }>;
}

export interface AutoUpdaterOptions {
  isPackaged: boolean;
  isPortable?: boolean;
  autoUpdater: AutoUpdaterLike;
  dialog: UpdateDialog;
  getWindow?: () => unknown;
  onBeforeQuitAndInstall?: () => void;
  checkIntervalMs?: number;
}

export interface AutoUpdaterController {
  check(): Promise<void>;
  stop(): void;
}

export const DEFAULT_CHECK_INTERVAL_MS: number;
export function setupAutoUpdater(options: AutoUpdaterOptions): AutoUpdaterController | null;

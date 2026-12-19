import { describe, expect, it, vi } from 'vitest';
import {
  DEFAULT_CHECK_INTERVAL_MS,
  setupAutoUpdater,
  type AutoUpdaterLike,
  type AutoUpdaterOptions,
} from '../desktop/autoUpdater.cjs';

function makeAutoUpdater() {
  const listeners = new Map<string, Array<(...args: unknown[]) => unknown>>();
  const updater = {
    autoDownload: false,
    autoInstallOnAppQuit: false,
    checkForUpdates: vi.fn(async () => null),
    quitAndInstall: vi.fn(),
    on: vi.fn((event: string, listener: (...args: unknown[]) => unknown) => {
      const list = listeners.get(event) ?? [];
      list.push(listener);
      listeners.set(event, list);
      return updater;
    }),
    async emit(event: string, ...args: unknown[]) {
      for (const listener of listeners.get(event) ?? []) await listener(...args);
    },
  };
  return updater;
}

function setup(
  updater: ReturnType<typeof makeAutoUpdater>,
  options: Partial<AutoUpdaterOptions> = {},
) {
  const dialog = options.dialog ?? {
    showMessageBox: vi.fn(async () => ({ response: 0 })),
  };
  const controller = setupAutoUpdater({
    isPackaged: true,
    autoUpdater: updater as unknown as AutoUpdaterLike,
    dialog,
    getWindow: () => null,
    ...options,
  });
  return { controller, dialog };
}

describe('desktop automatic updates', () => {
  it('skips update checks in development and portable builds', () => {
    const updater = makeAutoUpdater();
    expect(setup(updater, { isPackaged: false }).controller).toBeNull();
    expect(setup(updater, { isPortable: true }).controller).toBeNull();
    expect(updater.checkForUpdates).not.toHaveBeenCalled();
    expect(updater.autoDownload).toBe(false);
    expect(updater.autoInstallOnAppQuit).toBe(false);
  });

  it('checks on startup and on the timer, and stops cleanly', async () => {
    vi.useFakeTimers();
    try {
      const updater = makeAutoUpdater();
      const { controller } = setup(updater);
      expect(controller).not.toBeNull();
      expect(updater.autoDownload).toBe(true);
      expect(updater.autoInstallOnAppQuit).toBe(true);
      expect(updater.checkForUpdates).toHaveBeenCalledTimes(1);

      await vi.advanceTimersByTimeAsync(DEFAULT_CHECK_INTERVAL_MS);
      expect(updater.checkForUpdates).toHaveBeenCalledTimes(2);

      controller!.stop();
      await vi.advanceTimersByTimeAsync(DEFAULT_CHECK_INTERVAL_MS);
      expect(updater.checkForUpdates).toHaveBeenCalledTimes(2);
    } finally {
      vi.useRealTimers();
    }
  });

  it('does not start another check while one is in flight', async () => {
    let finishCheck: (value: null) => void = () => {};
    const updater = makeAutoUpdater();
    updater.checkForUpdates.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finishCheck = resolve;
        }),
    );
    const { controller } = setup(updater);
    expect(updater.checkForUpdates).toHaveBeenCalledTimes(1);

    await controller!.check();
    expect(updater.checkForUpdates).toHaveBeenCalledTimes(1);
    finishCheck(null);
    await Promise.resolve();
    await Promise.resolve();

    await controller!.check();
    expect(updater.checkForUpdates).toHaveBeenCalledTimes(2);
    controller!.stop();
  });

  it('restarts and installs a downloaded update when Restart Now is chosen', async () => {
    const updater = makeAutoUpdater();
    const win = { isDestroyed: () => false };
    const dialog = { showMessageBox: vi.fn(async () => ({ response: 0 })) };
    const beforeInstall = vi.fn();
    const { controller } = setup(updater, {
      dialog,
      getWindow: () => win,
      onBeforeQuitAndInstall: beforeInstall,
    });

    await updater.emit('update-downloaded', { version: '0.2.0' });

    expect(dialog.showMessageBox).toHaveBeenCalledWith(
      win,
      expect.objectContaining({
        title: 'Update Ready',
        buttons: ['Restart Now', 'Later'],
        message: expect.stringContaining('0.2.0'),
      }),
    );
    expect(beforeInstall).toHaveBeenCalledTimes(1);
    expect(updater.quitAndInstall).toHaveBeenCalledTimes(1);
    controller!.stop();
  });

  it('waits when Later is chosen on a downloaded update', async () => {
    const updater = makeAutoUpdater();
    const dialog = { showMessageBox: vi.fn(async () => ({ response: 1 })) };
    const beforeInstall = vi.fn();
    const { controller } = setup(updater, { dialog, onBeforeQuitAndInstall: beforeInstall });

    await updater.emit('update-downloaded', { version: '0.2.0' });

    expect(dialog.showMessageBox).toHaveBeenCalledWith(
      expect.objectContaining({
        title: 'Update Ready',
        message: expect.stringContaining('0.2.0'),
      }),
    );
    expect(beforeInstall).not.toHaveBeenCalled();
    expect(updater.quitAndInstall).not.toHaveBeenCalled();
    controller!.stop();
  });

  it('logs update-check failures without throwing', async () => {
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const updater = makeAutoUpdater();
    updater.checkForUpdates.mockRejectedValueOnce(new Error('Offline'));
    try {
      const { controller } = setup(updater);
      await controller!.check();
      expect(errorSpy).toHaveBeenCalledWith('Could not check for updates:', expect.any(Error));
      controller!.stop();
    } finally {
      errorSpy.mockRestore();
    }
  });
});

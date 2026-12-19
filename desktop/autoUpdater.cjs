const DEFAULT_CHECK_INTERVAL_MS = 4 * 60 * 60 * 1000;

/**
 * Check GitHub Releases for a newer installed build, download it in the
 * background, and ask the user to restart when it is ready.
 */
function setupAutoUpdater({
  isPackaged,
  isPortable = false,
  autoUpdater,
  dialog,
  getWindow,
  onBeforeQuitAndInstall,
  checkIntervalMs = DEFAULT_CHECK_INTERVAL_MS,
}) {
  if (!isPackaged || isPortable) return null;

  autoUpdater.autoDownload = true;
  autoUpdater.autoInstallOnAppQuit = true;

  let checkInFlight = false;
  let promptOpen = false;

  const check = async () => {
    if (checkInFlight) return;
    checkInFlight = true;
    try {
      await autoUpdater.checkForUpdates();
    } catch (error) {
      console.error('Could not check for updates:', error);
    } finally {
      checkInFlight = false;
    }
  };

  autoUpdater.on('error', (error) => {
    console.error('Auto update failed:', error);
  });

  autoUpdater.on('update-downloaded', async (info) => {
    if (promptOpen) return;
    promptOpen = true;
    try {
      const version =
        info && typeof info.version === 'string' && info.version ? info.version : 'a new version';
      const win = typeof getWindow === 'function' ? getWindow() : null;
      const options = {
        type: 'info',
        buttons: ['Restart Now', 'Later'],
        defaultId: 0,
        cancelId: 1,
        noLink: true,
        title: 'Update Ready',
        message: `Model Max 3-D ${version} is ready to install.`,
        detail:
          'Restart the app to finish installing the update. If you choose Later, the update installs when you quit.',
      };
      const result =
        win && !(typeof win.isDestroyed === 'function' && win.isDestroyed())
          ? await dialog.showMessageBox(win, options)
          : await dialog.showMessageBox(options);
      if (result && result.response === 0) {
        if (typeof onBeforeQuitAndInstall === 'function') onBeforeQuitAndInstall();
        autoUpdater.quitAndInstall();
      }
    } catch (error) {
      console.error('Could not show the update prompt:', error);
    } finally {
      promptOpen = false;
    }
  });

  void check();
  const timer = setInterval(() => {
    void check();
  }, checkIntervalMs);
  if (timer && typeof timer.unref === 'function') timer.unref();

  return {
    check,
    stop() {
      clearInterval(timer);
    },
  };
}

module.exports = { DEFAULT_CHECK_INTERVAL_MS, setupAutoUpdater };

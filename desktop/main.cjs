const { app, BrowserWindow, dialog, ipcMain, Menu } = require('electron');
const { autoUpdater } = require('electron-updater');
const fs = require('node:fs/promises');
const path = require('node:path');
const channels = require('./ipcChannels.cjs');
const { setupAutoUpdater } = require('./autoUpdater.cjs');
const { confirmCloseWithUnsavedChanges } = require('./closeGuard.cjs');
const {
  openProjectFile,
  openProjectPath,
  openSkpFile,
  openImageFile,
  saveProjectFile,
  saveExportFiles,
  createProjectSaveController,
} = require('./projectHandlers.cjs');
const { appDataPaths, createAppStorage } = require('./appStorage.cjs');
const { buildAppMenuTemplate } = require('./appMenu.cjs');
const { RECENT_PROJECTS_KEY, parseRecentProjects } = require('./recentProjects.cjs');

const CLOSE_SAVE_TIMEOUT_MS = 120000;

const storagePaths = appDataPaths(app.getPath('documents'));
app.setPath('userData', storagePaths.profile);
const storage = createAppStorage(storagePaths, fs);

const projectSaves = createProjectSaveController();

let mainWindow = null;
let isDirty = false;
let forceClose = false;
let closePromptInFlight = false;
let pendingCloseSave = null;

function senderWindow(event) {
  return BrowserWindow.fromWebContents(event.sender) ?? mainWindow;
}

function sendMenuAction(action, filePath) {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  mainWindow.webContents.send(channels.menuAction, action, filePath);
}

function refreshAppMenu() {
  const recentProjects = parseRecentProjects(storage.getSettings()[RECENT_PROJECTS_KEY]);
  const template = buildAppMenuTemplate({ recentProjects, onAction: sendMenuAction });
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

function registerIpc() {
  ipcMain.handle(channels.openProject, (event) =>
    openProjectFile(senderWindow(event), dialog, fs),
  );

  ipcMain.handle(channels.openProjectPath, (_event, filePath) => openProjectPath(fs, filePath));

  ipcMain.handle(channels.openSkp, (event) => openSkpFile(senderWindow(event), dialog, fs));

  ipcMain.handle(channels.openImage, (event) => openImageFile(senderWindow(event), dialog, fs));

  ipcMain.handle(channels.saveProject, (event, request) =>
    saveProjectFile(senderWindow(event), dialog, fs, request),
  );

  ipcMain.handle(channels.saveProjectBegin, (event, request) =>
    projectSaves.begin(senderWindow(event), dialog, fs, request),
  );

  ipcMain.handle(channels.saveProjectWrite, (_event, id, chunk) =>
    projectSaves.write(fs, id, chunk),
  );

  ipcMain.handle(channels.saveProjectFinish, (_event, id) => projectSaves.finish(fs, id));

  ipcMain.handle(channels.saveProjectCancel, (_event, id) => projectSaves.cancel(fs, id));

  ipcMain.handle(channels.saveExportFiles, (event, request) =>
    saveExportFiles(senderWindow(event), dialog, fs, request),
  );

  ipcMain.on(channels.setDirty, (_event, dirty) => {
    isDirty = dirty === true;
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.setTitle(isDirty ? 'Model Max 3-D *' : 'Model Max 3-D');
    }
  });

  ipcMain.on(channels.loadSettings, (event) => {
    event.returnValue = storage.getSettings();
  });

  ipcMain.on(channels.setSetting, (_event, key, value) => {
    storage
      .setSetting(key, value)
      .then(() => {
        if (key === RECENT_PROJECTS_KEY) refreshAppMenu();
      })
      .catch((error) => {
        console.error('Could not save a setting:', error);
      });
  });

  ipcMain.handle(channels.loadTextures, () => storage.loadTextures());

  ipcMain.handle(channels.saveTexture, (_event, request) => storage.saveTexture(request));

  ipcMain.handle(channels.deleteTexture, (_event, id) => storage.deleteTexture(id));

  ipcMain.on(channels.saveBeforeCloseResult, (event, saved) => {
    if (mainWindow && event.sender === mainWindow.webContents) {
      pendingCloseSave?.(saved === true);
    }
  });
}

function requestRendererSave(win) {
  return new Promise((resolve) => {
    let timer = null;
    const finish = (saved) => {
      if (pendingCloseSave !== finish) return;
      pendingCloseSave = null;
      clearTimeout(timer);
      resolve(saved === true);
    };
    pendingCloseSave = finish;
    timer = setTimeout(() => finish(false), CLOSE_SAVE_TIMEOUT_MS);
    try {
      win.webContents.send(channels.requestSaveBeforeClose);
    } catch (error) {
      console.error('Could not ask the window to save before closing:', error);
      finish(false);
    }
  });
}

function setupCloseGuard(win) {
  win.on('close', (event) => {
    if (forceClose || !isDirty) return;
    event.preventDefault();
    if (closePromptInFlight) return;
    closePromptInFlight = true;
    void (async () => {
      let shouldClose = false;
      try {
        shouldClose = await confirmCloseWithUnsavedChanges(win, dialog, requestRendererSave);
      } catch (error) {
        console.error('Could not confirm closing the window:', error);
      } finally {
        closePromptInFlight = false;
      }
      if (!shouldClose || win.isDestroyed()) return;
      forceClose = true;
      win.close();
    })();
  });
}

function createWindow() {
  isDirty = false;
  forceClose = false;
  closePromptInFlight = false;
  pendingCloseSave = null;
  const win = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 900,
    minHeight: 600,
    title: 'Model Max 3-D',
    icon: app.isPackaged ? undefined : path.join(__dirname, '..', 'build', 'icon.ico'),
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  mainWindow = win;
  win.once('ready-to-show', () => win.show());
  win.on('page-title-updated', (event) => event.preventDefault());
  setupCloseGuard(win);
  win.on('closed', () => {
    if (mainWindow === win) mainWindow = null;
    void projectSaves.cancelAll(fs);
  });

  const devArg = process.argv.includes('--dev');
  const devUrl = process.env.MODELMAX_DEV_URL || (devArg ? 'http://127.0.0.1:5173/' : null);
  const loading = devUrl
    ? win.loadURL(devUrl)
    : win.loadFile(path.join(__dirname, '..', 'dist', 'index.html'));
  loading.catch((error) => {
    console.error('Could not load the Model Max 3-D window:', error);
    if (win.isDestroyed()) return;
    win.show();
    dialog.showErrorBox('Model Max 3-D', 'The app window could not load.');
  });
}

app.whenReady().then(async () => {
  try {
    await storage.init();
  } catch (error) {
    console.error('Could not create the Model Max 3-D data folder:', error);
    dialog.showErrorBox('Model Max 3-D', 'Could not create the data folder in Documents.');
    app.quit();
    return;
  }
  registerIpc();
  refreshAppMenu();
  createWindow();
  setupAutoUpdater({
    isPackaged: app.isPackaged,
    isPortable: Boolean(process.env.PORTABLE_EXECUTABLE_FILE),
    autoUpdater,
    dialog,
    getWindow: () => mainWindow,
    onBeforeQuitAndInstall: () => {
      forceClose = true;
    },
  });
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});

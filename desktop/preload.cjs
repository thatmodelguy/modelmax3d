const { contextBridge, ipcRenderer } = require('electron');

// The preload runs in a sandbox and cannot load local files. Keep these names in sync
// with desktop/ipcChannels.cjs.
const channels = {
  openProject: 'modelmax:open-project',
  openProjectPath: 'modelmax:open-project-path',
  openSkp: 'modelmax:open-skp',
  openImage: 'modelmax:open-image',
  saveProject: 'modelmax:save-project',
  saveProjectBegin: 'modelmax:save-project-begin',
  saveProjectWrite: 'modelmax:save-project-write',
  saveProjectFinish: 'modelmax:save-project-finish',
  saveProjectCancel: 'modelmax:save-project-cancel',
  saveExportFiles: 'modelmax:save-export-files',
  setDirty: 'modelmax:set-dirty',
  loadSettings: 'modelmax:load-settings',
  setSetting: 'modelmax:set-setting',
  loadTextures: 'modelmax:load-textures',
  saveTexture: 'modelmax:save-texture',
  deleteTexture: 'modelmax:delete-texture',
  requestSaveBeforeClose: 'modelmax:request-save-before-close',
  saveBeforeCloseResult: 'modelmax:save-before-close-result',
  menuAction: 'modelmax:menu-action',
};

function cleanIpcError(error) {
  const message = error instanceof Error ? error.message : String(error);
  const cleaned = message.replace(/^Error invoking remote method '[^']+': (?:Error: )?/, '').trim();
  return cleaned || 'The desktop request failed.';
}

async function invoke(channel, ...args) {
  try {
    return await ipcRenderer.invoke(channel, ...args);
  } catch (error) {
    throw new Error(cleanIpcError(error));
  }
}

function readSettings() {
  try {
    const settings = ipcRenderer.sendSync(channels.loadSettings);
    return settings && typeof settings === 'object' && !Array.isArray(settings) ? settings : {};
  } catch {
    return {};
  }
}

const settings = readSettings();

contextBridge.exposeInMainWorld('modelmaxDesktop', {
  openProject: () => invoke(channels.openProject),
  openProjectPath: (filePath) => invoke(channels.openProjectPath, filePath),
  openSkpFile: () => invoke(channels.openSkp),
  openImageFile: () => invoke(channels.openImage),
  saveProject: (request) => invoke(channels.saveProject, request),
  saveProjectBegin: (request) => invoke(channels.saveProjectBegin, request),
  saveProjectWrite: (id, chunk) => invoke(channels.saveProjectWrite, id, chunk),
  saveProjectFinish: (id) => invoke(channels.saveProjectFinish, id),
  saveProjectCancel: (id) => invoke(channels.saveProjectCancel, id),
  saveExportFiles: (request) => invoke(channels.saveExportFiles, request),
  setDirty: (dirty) => ipcRenderer.send(channels.setDirty, dirty === true),
  getSetting: (key) =>
    typeof key === 'string' && Object.prototype.hasOwnProperty.call(settings, key)
      ? settings[key]
      : null,
  setSetting: (key, value) => {
    if (typeof key !== 'string' || typeof value !== 'string') return;
    settings[key] = value;
    ipcRenderer.send(channels.setSetting, key, value);
  },
  loadTextureLibrary: () => invoke(channels.loadTextures),
  saveTexture: (request) => invoke(channels.saveTexture, request),
  deleteTexture: (id) => invoke(channels.deleteTexture, id),
  onMenuAction: (callback) => {
    ipcRenderer.removeAllListeners(channels.menuAction);
    ipcRenderer.on(channels.menuAction, (_event, action, filePath) => {
      if (typeof callback !== 'function') return;
      callback(action, typeof filePath === 'string' ? filePath : undefined);
    });
  },
  onSaveBeforeClose: (callback) => {
    ipcRenderer.removeAllListeners(channels.requestSaveBeforeClose);
    ipcRenderer.on(channels.requestSaveBeforeClose, () => {
      let finished = false;
      const finish = (saved) => {
        if (finished) return;
        finished = true;
        try {
          ipcRenderer.send(channels.saveBeforeCloseResult, saved === true);
        } catch {
          // The window is already closing.
        }
      };
      try {
        const result = callback();
        if (result && typeof result.then === 'function') {
          result.then(finish, () => finish(false));
        } else {
          finish(result);
        }
      } catch {
        finish(false);
      }
    });
  },
});

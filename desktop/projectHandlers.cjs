const path = require('node:path');

function projectFilters() {
  return [{ name: 'Model Max 3-D Project', extensions: ['json'] }];
}

function exportFilters(format) {
  return [
    format === 'fbx'
      ? { name: 'FBX Model', extensions: ['fbx'] }
      : { name: 'OBJ Model', extensions: ['obj'] },
  ];
}

function isSafeFileName(name) {
  return (
    typeof name === 'string' &&
    name.length > 0 &&
    name !== '.' &&
    name !== '..' &&
    !/[\\/\u0000]/.test(name)
  );
}

function isValidExportPayload(payload) {
  return (
    !!payload &&
    (payload.encoding === 'utf8' || payload.encoding === 'base64') &&
    typeof payload.data === 'string'
  );
}

async function readProjectFile(fs, filePath) {
  if (typeof filePath !== 'string' || !filePath.trim()) {
    throw new Error('The project path is not valid.');
  }
  const target = filePath.trim();
  const text = await fs.readFile(target, 'utf8');
  return { path: target, text };
}

async function openProjectFile(win, dialog, fs) {
  const result = await dialog.showOpenDialog(win, {
    title: 'Open Project',
    properties: ['openFile'],
    filters: projectFilters(),
  });
  if (result.canceled || result.filePaths.length === 0) return null;
  return readProjectFile(fs, result.filePaths[0]);
}

async function openProjectPath(fs, filePath) {
  return readProjectFile(fs, filePath);
}

async function openSkpFile(win, dialog, fs) {
  const result = await dialog.showOpenDialog(win, {
    title: 'Import SketchUp Model',
    properties: ['openFile'],
    filters: [{ name: 'SketchUp Model', extensions: ['skp', 'skb'] }],
  });
  if (result.canceled || result.filePaths.length === 0) return null;
  const target = result.filePaths[0];
  const data = await fs.readFile(target);
  return { name: path.basename(target), data };
}

async function openImageFile(win, dialog, fs) {
  const result = await dialog.showOpenDialog(win, {
    title: 'Import Image',
    properties: ['openFile'],
    filters: [{ name: 'Image', extensions: ['png', 'jpg', 'jpeg', 'gif', 'webp'] }],
  });
  if (result.canceled || result.filePaths.length === 0) return null;
  const target = result.filePaths[0];
  const data = await fs.readFile(target);
  return { name: path.basename(target), data };
}

async function chooseProjectSaveTarget(win, dialog, request) {
  const saveAs = request.saveAs === true;
  const existingPath =
    typeof request.existingPath === 'string' && request.existingPath
      ? request.existingPath
      : null;
  let target = saveAs ? null : existingPath;
  if (!target) {
    const suggestedName =
      typeof request.suggestedName === 'string' && request.suggestedName
        ? request.suggestedName
        : 'model.modelmax.json';
    const result = await dialog.showSaveDialog(win, {
      title: saveAs ? 'Save Project As' : 'Save Project',
      defaultPath: saveAs ? (existingPath ?? suggestedName) : suggestedName,
      filters: projectFilters(),
    });
    if (result.canceled || !result.filePath) return null;
    target = result.filePath;
    if (!/\.json$/i.test(target)) target += '.modelmax.json';
  }
  return target;
}

async function saveProjectFile(win, dialog, fs, request) {
  if (!request || typeof request.text !== 'string') {
    throw new Error('The save request is not valid.');
  }
  const target = await chooseProjectSaveTarget(win, dialog, request);
  if (!target) return null;
  await fs.writeFile(target, request.text, 'utf8');
  return { path: target };
}

async function writeAll(handle, text) {
  const data = Buffer.from(text, 'utf8');
  let offset = 0;
  while (offset < data.length) {
    const { bytesWritten } = await handle.write(data, offset, data.length - offset);
    if (!bytesWritten) throw new Error('Could not write the project file.');
    offset += bytesWritten;
  }
}

/**
 * Streamed project save sessions. Text chunks go to a temp file next to the
 * target; the temp file is renamed over the target when the save finishes, so a
 * failed or cancelled save never damages the existing project file.
 */
function createProjectSaveController() {
  const sessions = new Map();
  let nextId = 1;

  async function discard(fs, session) {
    try {
      await session.handle.close();
    } catch {
      // The handle may already be closed.
    }
    try {
      await fs.rm(session.tempPath, { force: true });
    } catch {
      // The temp file may not exist.
    }
  }

  return {
    async begin(win, dialog, fs, request) {
      if (!request || typeof request !== 'object') {
        throw new Error('The save request is not valid.');
      }
      const target = await chooseProjectSaveTarget(win, dialog, request);
      if (!target) return null;
      const id = nextId++;
      const tempPath = `${target}.part-${id}-${Date.now()}`;
      const handle = await fs.open(tempPath, 'w');
      sessions.set(id, { target, tempPath, handle });
      return { id, path: target };
    },
    async write(fs, id, chunk) {
      const session = sessions.get(id);
      if (!session || typeof chunk !== 'string') {
        throw new Error('The save session is not valid.');
      }
      try {
        await writeAll(session.handle, chunk);
      } catch (error) {
        sessions.delete(id);
        await discard(fs, session);
        throw error;
      }
    },
    async finish(fs, id) {
      const session = sessions.get(id);
      if (!session) throw new Error('The save session is not valid.');
      sessions.delete(id);
      try {
        await session.handle.close();
        await fs.rename(session.tempPath, session.target);
      } catch (error) {
        await discard(fs, session);
        throw error;
      }
      return { path: session.target };
    },
    async cancel(fs, id) {
      const session = sessions.get(id);
      if (!session) return;
      sessions.delete(id);
      await discard(fs, session);
    },
    async cancelAll(fs) {
      for (const id of [...sessions.keys()]) {
        const session = sessions.get(id);
        sessions.delete(id);
        if (session) await discard(fs, session);
      }
    },
  };
}

async function saveExportFiles(win, dialog, fs, request) {
  const format = request?.format;
  const extras = request?.extras ?? [];
  if (
    (format !== 'obj' && format !== 'fbx') ||
    !isValidExportPayload(request?.main) ||
    !Array.isArray(extras) ||
    extras.some((extra) => !isSafeFileName(extra?.filename) || !isValidExportPayload(extra))
  ) {
    throw new Error('The export request is not valid.');
  }
  const extension = format;
  const suggestedName =
    typeof request.suggestedName === 'string' && request.suggestedName.trim()
      ? request.suggestedName.trim()
      : `model.${extension}`;
  const result = await dialog.showSaveDialog(win, {
    title: 'Export Model',
    defaultPath: suggestedName,
    filters: exportFilters(format),
  });
  if (result.canceled || !result.filePath) return null;
  let target = result.filePath;
  if (!new RegExp(`\\.${extension}$`, 'i').test(target)) target += `.${extension}`;
  const directory = path.dirname(target);
  const files = [target];
  await fs.writeFile(target, request.main.data, request.main.encoding);
  for (const extra of extras) {
    const extraPath = path.join(directory, extra.filename);
    await fs.writeFile(extraPath, extra.data, extra.encoding);
    files.push(extraPath);
  }
  return { path: target, directory, files };
}

module.exports = {
  openProjectFile,
  openProjectPath,
  openSkpFile,
  openImageFile,
  saveProjectFile,
  saveExportFiles,
  createProjectSaveController,
};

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

async function saveProjectFile(win, dialog, fs, request) {
  if (!request || typeof request.text !== 'string') {
    throw new Error('The save request is not valid.');
  }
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
  await fs.writeFile(target, request.text, 'utf8');
  return { path: target };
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

module.exports = { openProjectFile, openProjectPath, saveProjectFile, saveExportFiles };

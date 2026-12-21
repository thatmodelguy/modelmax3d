const { recentProjectLabel } = require('./recentProjects.cjs');

/** Build the desktop application menu. File actions send commands to the renderer. */
function buildAppMenuTemplate(options = {}) {
  const { recentProjects = [], onAction = () => {}, platform = process.platform } = options;
  const recentSubmenu =
    recentProjects.length > 0
      ? recentProjects.map((filePath) => ({
          label: recentProjectLabel(filePath),
          click: () => onAction('open-recent', filePath),
        }))
      : [{ label: 'No recent projects', enabled: false }];

  const template = [
    {
      label: 'File',
      submenu: [
        { label: 'New', accelerator: 'CmdOrCtrl+N', click: () => onAction('new') },
        { label: 'Open', accelerator: 'CmdOrCtrl+O', click: () => onAction('open') },
        { label: 'Open Recent', submenu: recentSubmenu },
        { type: 'separator' },
        { label: 'Save', accelerator: 'CmdOrCtrl+S', click: () => onAction('save') },
        {
          label: 'Save As',
          accelerator: 'CmdOrCtrl+Shift+S',
          click: () => onAction('save-as'),
        },
        { label: 'Export', click: () => onAction('export') },
        { type: 'separator' },
        { label: 'Import Image', click: () => onAction('import-image') },
        { label: 'Import SKP', click: () => onAction('import-skp') },
        { type: 'separator' },
        { role: 'quit' },
      ],
    },
    { role: 'editMenu' },
    { role: 'viewMenu' },
    { role: 'windowMenu' },
    {
      label: 'Settings',
      submenu: [{ label: 'Settings', click: () => onAction('settings') }],
    },
  ];
  if (platform === 'darwin') template.unshift({ role: 'appMenu' });
  return template;
}

module.exports = {
  buildAppMenuTemplate,
};

export type DesktopMenuAction =
  | 'new'
  | 'open'
  | 'open-recent'
  | 'save'
  | 'save-as'
  | 'export'
  | 'import-image'
  | 'import-skp'
  | 'settings';

export interface AppMenuItem {
  label?: string;
  type?: string;
  role?: string;
  enabled?: boolean;
  accelerator?: string;
  submenu?: AppMenuItem[];
  click?: () => void;
}

export interface AppMenuOptions {
  recentProjects?: readonly string[];
  onAction?: (action: DesktopMenuAction, filePath?: string) => void;
  platform?: string;
}

export function buildAppMenuTemplate(options?: AppMenuOptions): AppMenuItem[];

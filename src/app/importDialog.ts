import { detectTextureSets } from '../core/textureImport';
import type { UnitSystem } from '../core/units';
import {
  TEXTURE_MAP_KEYS,
  TEXTURE_MAP_LABELS,
  type TextureEntry,
  type TextureFiles,
  type TextureMapKey,
  type TexturePalette,
  type TextureUrls,
} from '../view/textures';
import { ALL_CATEGORY, COLORS_CATEGORY, DEFAULT_TEXTURE_CATEGORY } from './texturePanel';
import {
  applyTileUnitInput,
  clampTileSize,
  defaultTileUnitForSystem,
  formatTileSize,
  fromDisplayTileSize,
  tileUnitLabel,
  tileUnitSuffix,
  tileUnitsForSystem,
  type TileUnit,
} from './textureUnits';

export interface ImportSetState {
  name: string;
  category: string;
  maps: Partial<Record<TextureMapKey, number>>;
  /** Tile width in model inches. */
  tileWidth: number;
  /** Tile height in model inches. */
  tileHeight: number;
  lockTile: boolean;
  unit: TileUnit;
}

export interface ImportDialogState {
  files: File[];
  sets: ImportSetState[];
}

/** Data and actions the texture import dialog needs from the app. */
export interface ImportDialogHost {
  importDialog: HTMLElement;
  importFilesInput: HTMLInputElement;
  importSetsEl: HTMLElement;
  importErrorEl: HTMLElement;
  palette: TexturePalette;
  unitSystem: UnitSystem;
  /** Starting tile width in model inches for new textures. */
  defaultTileWidth: number;
  /** Starting tile height in model inches for new textures. */
  defaultTileHeight: number;
  state: ImportDialogState;
  activeCategory: string;
  setActiveCategory(category: string): void;
  setActiveMaterialId(id: string): void;
  ensureCustomCategory(raw: string): string;
  persistTextureEntry(entry: TextureEntry): void;
  categories(): readonly string[];
  updateTexturePaletteUI(): void;
  rebuild(): void;
  setTexturePanelOpen(open: boolean): void;
}

function newTextureId(): string {
  return typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
    ? crypto.randomUUID()
    : `tex-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export function openImportDialog(host: ImportDialogHost): void {
  host.state.files = [];
  host.state.sets = [];
  host.importFilesInput.value = '';
  host.importSetsEl.replaceChildren();
  host.importErrorEl.textContent = '';
  host.importDialog.classList.remove('hidden');
  host.importFilesInput.focus?.();
}

export function closeImportDialog(host: ImportDialogHost): void {
  const active = typeof document !== 'undefined' ? document.activeElement : null;
  if (
    active &&
    typeof (active as HTMLElement).blur === 'function' &&
    typeof host.importDialog.contains === 'function' &&
    host.importDialog.contains(active)
  ) {
    (active as HTMLElement).blur();
  }
  host.importDialog.classList.add('hidden');
}

export function previewImportFiles(host: ImportDialogHost): void {
  const files = [...(host.importFilesInput.files ?? [])];
  host.state.files = files;
  if (files.length === 0) {
    host.state.sets = [];
    renderImportSets(host);
    return;
  }
  const detected = detectTextureSets(files.map((file) => file.name));
  const defaultCategory =
    host.activeCategory === ALL_CATEGORY || host.activeCategory === COLORS_CATEGORY
      ? DEFAULT_TEXTURE_CATEGORY
      : host.activeCategory;
  host.state.sets = detected.map((set) => ({
    name: set.name,
    category: defaultCategory,
    maps: { ...set.maps },
    tileWidth: host.defaultTileWidth,
    tileHeight: host.defaultTileHeight,
    lockTile: Math.abs(host.defaultTileWidth - host.defaultTileHeight) < 1e-6,
    unit: defaultTileUnitForSystem(host.unitSystem),
  }));
  host.importErrorEl.textContent = '';
  renderImportSets(host);
  const firstName = host.importSetsEl.querySelector?.('.import-name') as
    | HTMLInputElement
    | null
    | undefined;
  firstName?.focus?.();
}

export function renderImportSets(host: ImportDialogHost): void {
  const importFiles = host.state.files;
  const importSets = host.state.sets;
  host.importSetsEl.replaceChildren();
  const option = (value: string, label: string): HTMLOptionElement => {
    const el = document.createElement('option');
    el.value = value;
    el.textContent = label;
    return el;
  };
  if (importSets.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'import-empty';
    empty.textContent = 'Choose image files to detect texture maps.';
    host.importSetsEl.appendChild(empty);
    return;
  }
  importSets.forEach((state, index) => {
    const card = document.createElement('div');
    card.className = 'import-set';
    const head = document.createElement('div');
    head.className = 'import-set-head';
    const nameInput = document.createElement('input');
    nameInput.type = 'text';
    nameInput.className = 'import-name';
    nameInput.value = state.name;
    nameInput.placeholder = `Texture ${index + 1}`;
    nameInput.setAttribute('aria-label', 'Texture name');
    nameInput.addEventListener('input', () => {
      state.name = nameInput.value;
    });
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'import-remove';
    remove.textContent = 'Remove';
    remove.addEventListener('click', () => {
      importSets.splice(index, 1);
      renderImportSets(host);
    });
    head.append(nameInput, remove);
    card.appendChild(head);

    const tileRow = document.createElement('div');
    tileRow.className = 'import-tile-row';
    const widthLabel = document.createElement('label');
    const widthCaption = document.createElement('span');
    widthCaption.textContent = `Width (${tileUnitSuffix(state.unit)})`;
    const widthInput = document.createElement('input');
    widthInput.type = 'number';
    applyTileUnitInput(widthInput, state.unit);
    widthInput.value = formatTileSize(state.tileWidth, state.unit);
    widthLabel.append(widthCaption, widthInput);
    const heightLabel = document.createElement('label');
    const heightCaption = document.createElement('span');
    heightCaption.textContent = `Height (${tileUnitSuffix(state.unit)})`;
    const heightInput = document.createElement('input');
    heightInput.type = 'number';
    applyTileUnitInput(heightInput, state.unit);
    heightInput.value = formatTileSize(state.tileHeight, state.unit);
    heightLabel.append(heightCaption, heightInput);
    const unitLabel = document.createElement('label');
    unitLabel.textContent = 'Units';
    const unitSelect = document.createElement('select');
    const unitChoices = tileUnitsForSystem(host.unitSystem);
    if (!unitChoices.includes(state.unit)) {
      state.unit = defaultTileUnitForSystem(host.unitSystem);
      widthInput.value = formatTileSize(state.tileWidth, state.unit);
      heightInput.value = formatTileSize(state.tileHeight, state.unit);
      widthCaption.textContent = `Width (${tileUnitSuffix(state.unit)})`;
      heightCaption.textContent = `Height (${tileUnitSuffix(state.unit)})`;
      applyTileUnitInput(widthInput, state.unit);
      applyTileUnitInput(heightInput, state.unit);
    }
    for (const unit of unitChoices) unitSelect.appendChild(option(unit, tileUnitLabel(unit)));
    unitSelect.value = state.unit;
    unitLabel.appendChild(unitSelect);
    const lockLabel = document.createElement('label');
    lockLabel.className = 'import-lock';
    const lockInput = document.createElement('input');
    lockInput.type = 'checkbox';
    lockInput.checked = state.lockTile;
    lockLabel.append(lockInput, document.createTextNode(' Lock'));
    widthInput.addEventListener('input', () => {
      const value = clampTileSize(
        fromDisplayTileSize(widthInput.valueAsNumber, state.unit),
        state.tileWidth,
      );
      state.tileWidth = value;
      if (state.lockTile) {
        state.tileHeight = value;
        heightInput.value = formatTileSize(value, state.unit);
      }
    });
    heightInput.addEventListener('input', () => {
      const value = clampTileSize(
        fromDisplayTileSize(heightInput.valueAsNumber, state.unit),
        state.tileHeight,
      );
      state.tileHeight = value;
      if (state.lockTile) {
        state.tileWidth = value;
        widthInput.value = formatTileSize(value, state.unit);
      }
    });
    lockInput.addEventListener('change', () => {
      state.lockTile = lockInput.checked;
      if (state.lockTile) {
        state.tileHeight = state.tileWidth;
        heightInput.value = formatTileSize(state.tileWidth, state.unit);
      }
    });
    unitSelect.addEventListener('change', () => {
      const next = unitChoices.find((unit) => unit === unitSelect.value);
      if (!next) return;
      state.unit = next;
      widthInput.value = formatTileSize(state.tileWidth, state.unit);
      heightInput.value = formatTileSize(state.tileHeight, state.unit);
      widthCaption.textContent = `Width (${tileUnitSuffix(state.unit)})`;
      heightCaption.textContent = `Height (${tileUnitSuffix(state.unit)})`;
      applyTileUnitInput(widthInput, state.unit);
      applyTileUnitInput(heightInput, state.unit);
    });
    tileRow.append(widthLabel, heightLabel, unitLabel, lockLabel);
    card.appendChild(tileRow);

    const categoryField = document.createElement('div');
    categoryField.className = 'import-category';
    const categoryCaption = document.createElement('span');
    categoryCaption.textContent = 'Category';
    const categoryControl = document.createElement('div');
    categoryControl.className = 'import-category-control';
    const categoryInput = document.createElement('input');
    categoryInput.type = 'text';
    categoryInput.className = 'import-category-input';
    categoryInput.autocomplete = 'off';
    categoryInput.value = state.category;
    categoryInput.placeholder = DEFAULT_TEXTURE_CATEGORY;
    categoryInput.setAttribute('role', 'combobox');
    categoryInput.setAttribute('aria-autocomplete', 'list');
    categoryInput.setAttribute('aria-expanded', 'false');
    categoryInput.setAttribute('aria-label', 'Category');
    const categoryToggle = document.createElement('button');
    categoryToggle.type = 'button';
    categoryToggle.className = 'import-category-toggle';
    categoryToggle.textContent = '▾';
    categoryToggle.setAttribute('aria-label', 'Show categories');
    const categoryMenu = document.createElement('div');
    categoryMenu.className = 'import-category-menu';
    categoryMenu.classList.add('hidden');
    categoryMenu.setAttribute('role', 'listbox');
    const categories = [...new Set(host.categories())];
    const closeMenu = () => {
      categoryMenu.classList.add('hidden');
      categoryInput.setAttribute('aria-expanded', 'false');
    };
    const openMenu = (filter = '') => {
      const query = filter.trim().toLowerCase();
      const matches = query
        ? categories.filter((category) => category.toLowerCase().includes(query))
        : categories;
      categoryMenu.replaceChildren();
      for (const category of matches) {
        const categoryOption = document.createElement('button');
        categoryOption.type = 'button';
        categoryOption.className = 'import-category-option';
        categoryOption.textContent = category;
        categoryOption.setAttribute('role', 'option');
        categoryOption.setAttribute(
          'aria-selected',
          String(category.toLowerCase() === (state.category ?? '').trim().toLowerCase()),
        );
        categoryOption.addEventListener('mousedown', (event) => event.preventDefault());
        categoryOption.addEventListener('click', () => {
          state.category = category;
          categoryInput.value = category;
          closeMenu();
        });
        categoryMenu.appendChild(categoryOption);
      }
      if (matches.length === 0) {
        closeMenu();
        return;
      }
      categoryMenu.classList.remove('hidden');
      categoryInput.setAttribute('aria-expanded', 'true');
    };
    categoryInput.addEventListener('focus', () => openMenu());
    categoryInput.addEventListener('click', () => openMenu());
    categoryInput.addEventListener('input', () => {
      state.category = categoryInput.value;
      openMenu(categoryInput.value);
    });
    categoryInput.addEventListener('keydown', (event) => {
      if (event.key !== 'Escape') return;
      event.preventDefault();
      event.stopPropagation();
      closeMenu();
    });
    categoryInput.addEventListener('blur', closeMenu);
    categoryToggle.addEventListener('mousedown', (event) => event.preventDefault());
    categoryToggle.addEventListener('click', () => {
      if (categoryMenu.classList.contains('hidden')) openMenu();
      else closeMenu();
    });
    categoryControl.append(categoryInput, categoryToggle, categoryMenu);
    categoryField.append(categoryCaption, categoryControl);
    card.appendChild(categoryField);

    const mapsGrid = document.createElement('div');
    mapsGrid.className = 'import-maps';
    for (const key of TEXTURE_MAP_KEYS) {
      const label = document.createElement('label');
      label.textContent = `${TEXTURE_MAP_LABELS[key]}${key === 'baseColor' ? ' *' : ''}`;
      const select = document.createElement('select');
      select.appendChild(option('', 'None'));
      importFiles.forEach((file, fileIndex) => {
        select.appendChild(option(String(fileIndex), file.name));
      });
      const current = state.maps[key];
      select.value = current === undefined ? '' : String(current);
      select.addEventListener('change', () => {
        if (select.value === '') delete state.maps[key];
        else state.maps[key] = Number(select.value);
      });
      label.appendChild(select);
      mapsGrid.appendChild(label);
    }
    card.appendChild(mapsGrid);
    host.importSetsEl.appendChild(card);
  });
}

export function confirmImportDialog(host: ImportDialogHost): void {
  const importSets = host.state.sets;
  const importFiles = host.state.files;
  if (importSets.length === 0) {
    host.importErrorEl.textContent = 'Choose one or more texture images first.';
    return;
  }
  const missingBase = importSets.find((state) => {
    const index = state.maps.baseColor;
    return index === undefined || !importFiles[index];
  });
  if (missingBase) {
    host.importErrorEl.textContent = `Choose a base color image for "${missingBase.name || 'texture'}".`;
    return;
  }
  const created: string[] = [];
  const createdCategories = new Set<string>();
  for (const state of importSets) {
    const files: Partial<Record<TextureMapKey, Blob>> = {};
    const urls = {} as TextureUrls;
    for (const key of TEXTURE_MAP_KEYS) {
      const fileIndex = state.maps[key];
      if (fileIndex === undefined) continue;
      const file = importFiles[fileIndex];
      if (!file) continue;
      files[key] = file;
      urls[key] = URL.createObjectURL(file);
    }
    if (!files.baseColor || !urls.baseColor) continue;
    const id = newTextureId();
    const name = state.name.trim() || 'Texture';
    const category = host.ensureCustomCategory(state.category);
    const tileWidth = clampTileSize(state.tileWidth, host.defaultTileWidth);
    const tileHeight = state.lockTile
      ? tileWidth
      : clampTileSize(state.tileHeight, host.defaultTileHeight);
    const entry = host.palette.addTexture({
      kind: 'texture',
      id,
      name,
      category,
      tileWidth,
      tileHeight,
      lockTile: state.lockTile,
      urls,
      files: files as TextureFiles,
    });
    created.push(id);
    createdCategories.add(category);
    host.persistTextureEntry(entry);
  }
  if (created.length === 0) return;
  host.setActiveMaterialId(created[created.length - 1]);
  host.setActiveCategory(
    createdCategories.size === 1 ? [...createdCategories][0] : ALL_CATEGORY,
  );
  closeImportDialog(host);
  host.updateTexturePaletteUI();
  host.rebuild();
  host.setTexturePanelOpen(true);
}

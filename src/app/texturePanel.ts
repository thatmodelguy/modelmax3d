import type { UnitSystem } from '../core/units';
import {
  TEXTURE_MAP_KEYS,
  type ColorEntry,
  type TextureEntry,
  type TexturePalette,
} from '../view/textures';
import { formatTileMeta } from './textureUnits';

export const ALL_CATEGORY = 'All';
export const COLORS_CATEGORY = 'Colors';
export const DEFAULT_TEXTURE_CATEGORY = 'Textures';

/** Data and actions the texture palette renderer needs from the app. */
export interface TexturePanelHost {
  palette: TexturePalette;
  unitSystem: UnitSystem;
  customCategories: readonly string[];
  activeCategory: string;
  activeMaterialId: string | null;
  textureCategoriesEl: HTMLElement;
  textureList: HTMLElement;
  setActiveCategory(category: string): void;
  selectMaterial(id: string | null): void;
  openTextureEdit(id: string): void;
  removeTexture(id: string): void;
  updateCategoryOptions(): void;
  refresh(): void;
}

/** Rebuild the category chips and material cards in the texture panel. */
export function renderTexturePalette(host: TexturePanelHost): void {
  const textures: TextureEntry[] = [];
  const colors: ColorEntry[] = [];
  for (const entry of host.palette.entries.values()) {
    if (entry.kind === 'texture') textures.push(entry);
    else colors.push(entry);
  }
  const tabs = [ALL_CATEGORY, COLORS_CATEGORY, DEFAULT_TEXTURE_CATEGORY, ...host.customCategories];
  let activeCategory = host.activeCategory;
  if (!tabs.includes(activeCategory)) {
    activeCategory = ALL_CATEGORY;
    host.setActiveCategory(activeCategory);
  }
  const textureCounts = new Map<string, number>();
  for (const entry of textures) {
    textureCounts.set(entry.category, (textureCounts.get(entry.category) ?? 0) + 1);
  }
  const countFor = (category: string): number => {
    if (category === ALL_CATEGORY) return textures.length + colors.length + 1;
    if (category === COLORS_CATEGORY) return colors.length;
    return textureCounts.get(category) ?? 0;
  };

  host.textureCategoriesEl.replaceChildren();
  for (const category of tabs) {
    const tab = document.createElement('button');
    tab.type = 'button';
    tab.className = `category-chip${activeCategory === category ? ' active' : ''}`;
    tab.textContent = `${category} (${countFor(category)})`;
    tab.setAttribute('aria-pressed', String(activeCategory === category));
    tab.addEventListener('click', () => {
      host.setActiveCategory(category);
      host.refresh();
    });
    host.textureCategoriesEl.appendChild(tab);
  }

  host.textureList.replaceChildren();
  let shown = 0;
  const addCard = (opts: {
    id: string | null;
    name: string;
    meta: string;
    kind: 'default' | 'texture' | 'color';
    imageUrl?: string;
    color?: string;
    category?: string;
  }): void => {
    const card = document.createElement('div');
    card.className = `texture-card${host.activeMaterialId === opts.id ? ' active' : ''}`;
    if (opts.kind === 'texture') {
      const category = opts.category ?? DEFAULT_TEXTURE_CATEGORY;
      card.dataset.category = category;
      card.title = `Category: ${category}. Right-click to edit name, tile size, category, and maps.`;
    }
    const select = document.createElement('button');
    select.type = 'button';
    select.className = 'texture-select';
    select.title =
      opts.kind === 'default'
        ? 'Paint with the default surface'
        : opts.kind === 'texture'
          ? `Paint with ${opts.name} (${opts.category ?? DEFAULT_TEXTURE_CATEGORY}). Right-click to edit name, tile size, category, and maps.`
          : `Paint with ${opts.name}`;
    if (opts.imageUrl) {
      const img = document.createElement('img');
      img.className = 'texture-swatch';
      img.src = opts.imageUrl;
      img.alt = '';
      select.appendChild(img);
    } else {
      const swatch = document.createElement('span');
      swatch.className = `texture-swatch${opts.color ? ' color' : ' default'}`;
      if (opts.color) swatch.style.background = opts.color;
      select.appendChild(swatch);
    }
    const nameEl = document.createElement('span');
    nameEl.className = 'texture-name';
    nameEl.textContent = opts.name;
    const metaEl = document.createElement('span');
    metaEl.className = 'texture-meta';
    metaEl.textContent = opts.meta;
    select.append(nameEl, metaEl);
    select.addEventListener('click', () => host.selectMaterial(opts.id));
    card.appendChild(select);
    if (opts.kind === 'texture' && opts.id) {
      const id = opts.id;
      card.addEventListener('contextmenu', (e) => {
        e.preventDefault();
        host.openTextureEdit(id);
      });
      const del = document.createElement('button');
      del.type = 'button';
      del.className = 'texture-delete';
      del.title = `Remove ${opts.name}`;
      del.setAttribute('aria-label', `Remove ${opts.name}`);
      del.textContent = '×';
      del.addEventListener('click', (e) => {
        e.stopPropagation();
        host.removeTexture(id);
      });
      card.appendChild(del);
    }
    host.textureList.appendChild(card);
    shown++;
  };

  if (activeCategory === ALL_CATEGORY) {
    addCard({ id: null, name: 'Default', meta: 'No material', kind: 'default' });
  }
  const visibleTextures = textures.filter((entry) => {
    if (activeCategory === ALL_CATEGORY) return true;
    if (activeCategory === COLORS_CATEGORY) return false;
    return entry.category === activeCategory;
  });
  for (const entry of visibleTextures) {
    const extra = TEXTURE_MAP_KEYS.filter((key) => key !== 'baseColor' && entry.textures[key]).length;
    const size = formatTileMeta(entry.tileWidth, entry.tileHeight, host.unitSystem);
    addCard({
      id: entry.id,
      name: entry.name,
      meta: `${size} tile${extra > 0 ? ' · PBR' : ''}`,
      kind: 'texture',
      imageUrl: entry.urls.baseColor,
      category: entry.category,
    });
  }
  const showColors = activeCategory === ALL_CATEGORY || activeCategory === COLORS_CATEGORY;
  if (showColors && colors.length > 0) {
    if (shown > 0) {
      const separator = document.createElement('span');
      separator.className = 'texture-separator';
      separator.setAttribute('aria-hidden', 'true');
      host.textureList.appendChild(separator);
    }
    for (const entry of colors) {
      addCard({
        id: entry.id,
        name: entry.name,
        meta: 'Color',
        kind: 'color',
        color: entry.color,
      });
    }
  }
  if (shown === 0) {
    const empty = document.createElement('p');
    empty.className = 'texture-empty';
    empty.textContent = 'No materials in this category.';
    host.textureList.appendChild(empty);
  }
  host.updateCategoryOptions();
}

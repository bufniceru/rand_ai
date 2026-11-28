import { computed, ref } from "vue";
import type { AppearanceMode, ColorTemplate, HexColor } from "../types";
import {
  beginColorTemplatePreview, cancelColorTemplatePreview, cloneColorTemplate,
  commitColorTemplatePreview, contrastRatio, createDefaultColorTemplate, previewColorTemplate,
  setActiveColorTemplate, validateColorTemplate,
} from "./colorTemplates";

const mode = ref<AppearanceMode>("light");
let customTemplate: ColorTemplate | null = null;
let previewMode: AppearanceMode | null = null;
export const appearanceMode = computed(() => mode.value);

export function isAppearanceMode(value: unknown): value is AppearanceMode {
  return value === "light" || value === "dark" || value === "custom";
}

/** Domain tokens remain the source of truth for both Plotly and UI primitives. */
export function createBuiltinTemplate(preset: "light" | "dark"): ColorTemplate {
  const dark = preset === "dark";
  const template = createDefaultColorTemplate();
  const bg = dark ? "#171717" : "#FAFAFA";
  const surface = dark ? "#1F1F1F" : "#FFFFFF";
  const muted = dark ? "#262626" : "#F5F5F5";
  const border = dark ? "#404040" : "#E5E5E5";
  const text = dark ? "#FAFAFA" : "#171717";
  const subtle = dark ? "#A3A3A3" : "#666666";
  const primary = dark ? "#FAFAFA" : "#171717";
  const inverse = dark ? "#171717" : "#FAFAFA";
  const blue = dark ? "#7DD3FC" : "#0369A1";
  const green = dark ? "#86EFAC" : "#166534";
  const amber = dark ? "#FCD34D" : "#92400E";
  const red = dark ? "#FCA5A5" : "#B91C1C";
  const purple = dark ? "#C4B5FD" : "#6D28D9";
  const overrides: Record<string, HexColor> = {
    "application.background": bg, "application.workspaceBackground": bg,
    "application.backgroundAccent": "#00000000",
    "application.toolbarStart": surface, "application.toolbarMiddle": surface,
    "application.toolbarEnd": surface, "application.toolbarText": text,
    "application.brandStart": primary, "application.brandEnd": primary,
    "application.brandText": inverse, "application.navigation": surface,
    "application.navigationRaised": muted, "application.accent": blue,
    "surfaces.primary": surface, "surfaces.muted": muted, "surfaces.raised": muted,
    "surfaces.border": border, "surfaces.overlay": "#00000080", "surfaces.shadow": "#0000000D",
    "text.primary": text, "text.muted": subtle, "text.inverse": inverse,
    "text.link": blue, "text.disabled": subtle,
    "controls.primary": primary, "controls.primaryHover": dark ? "#D4D4D4" : "#404040",
    "controls.secondary": surface, "controls.secondaryHover": muted,
    "controls.border": border, "controls.focus": subtle, "controls.disabled": muted,
    "tables.header": muted, "tables.headerText": subtle, "tables.row": surface,
    "tables.alternate": muted, "tables.hover": muted, "tables.selected": muted,
    "numbers.normal": surface, "numbers.selected": blue,
    "numbers.predicted": dark ? "#0C4A6E" : "#E0F2FE",
    "numbers.actual": dark ? "#713F12" : "#FEF3C7",
    "numbers.matched": dark ? "#14532D" : "#DCFCE7",
    "numbers.missed": dark ? "#7F1D1D" : "#FEE2E2",
    "numbers.unavailable": muted, "numbers.excluded": muted, "numbers.excludedText": subtle,
    "numbers.selectionGreen": dark ? "#86EFAC" : "#BBF7D0",
    "numbers.selectionGreenText": "#14532D", "numbers.selectionRing": green,
    "numbers.candidate": dark ? "#713F12" : "#FEF3C7",
    "numbers.candidateBorder": amber, "numbers.candidateText": dark ? "#FDE68A" : "#713F12",
    "numbers.fixed": blue, "numbers.fixedBorder": blue,
    "numbers.fixedText": dark ? "#082F49" : "#FFFFFF",
    "status.success": green, "status.warning": amber, "status.error": red,
    "status.info": blue, "status.experimental": purple,
    "charts.paper": surface, "charts.plot": surface, "charts.title": text,
    "charts.text": subtle, "charts.grid": border, "charts.zeroLine": subtle,
    "charts.hoverBackground": surface, "charts.hoverBorder": border,
    "charts.series1": blue, "charts.series2": red, "charts.series3": green,
    "charts.series4": amber, "charts.series5": purple,
    "charts.series6": dark ? "#FDBA74" : "#C2410C",
    "charts.heatLow": muted, "charts.heatMidLow": purple,
    "charts.heatMid": blue,
  };
  const colors = { ...template.colors, ...overrides };
  if (!dark) {
    // Keep strategy hues distinct while making their labels legible on white.
    for (const id of Object.keys(colors).filter(id => id.startsWith("strategy."))) {
      let color = colors[id];
      while (contrastRatio(color, surface) < 4.5) {
        color = `#${[1, 3, 5].map(offset => Math.floor(parseInt(color.slice(offset, offset + 2), 16) * .85).toString(16).padStart(2, "0")).join("")}`.toUpperCase() as HexColor;
      }
      colors[id] = color;
    }
  }
  return { ...template, name: `Rand AI ${dark ? "Dark" : "Light"}`, colors };
}

function applyMode(next: AppearanceMode): void {
  mode.value = next;
  const template = next === "custom" ? customTemplate ?? createBuiltinTemplate("light") : createBuiltinTemplate(next);
  setActiveColorTemplate(template);
}

function browserStorage(): Storage | undefined {
  try { return typeof window === "undefined" ? undefined : window.localStorage; } catch { return undefined; }
}

export async function initializeAppearance(): Promise<void> {
  const api = window.randAiDesktop;
  let storedMode: unknown;
  try {
    const [stored, preference] = api
      ? await Promise.all([api.getColorTemplate(), api.getAppearanceMode()])
      : [JSON.parse(browserStorage()?.getItem("rand-ai-custom-template") ?? "null"), browserStorage()?.getItem("rand-ai-appearance")];
    customTemplate = stored ? validateColorTemplate(stored).template : null;
    storedMode = preference;
  } catch (error) {
    console.warn("Could not restore appearance:", error);
  }
  applyMode(isAppearanceMode(storedMode) ? storedMode : customTemplate ? "custom" : "light");
}

export async function setAppearanceMode(next: AppearanceMode): Promise<void> {
  if (!isAppearanceMode(next)) throw new Error("Unknown appearance mode.");
  if (window.randAiDesktop) await window.randAiDesktop.setAppearanceMode(next);
  else browserStorage()?.setItem("rand-ai-appearance", next);
  applyMode(next);
}

export function beginAppearancePreview(): ColorTemplate {
  previewMode = mode.value;
  return beginColorTemplatePreview();
}

export function previewAppearance(template: ColorTemplate): void {
  mode.value = "custom";
  previewColorTemplate(template);
}

export function cancelAppearancePreview(): void {
  mode.value = previewMode ?? mode.value;
  cancelColorTemplatePreview();
  previewMode = null;
}

export function commitAppearancePreview(template: ColorTemplate): void {
  customTemplate = cloneColorTemplate(template);
  mode.value = "custom";
  previewMode = null;
  commitColorTemplatePreview(template);
  if (!window.randAiDesktop) {
    browserStorage()?.setItem("rand-ai-custom-template", JSON.stringify(template));
    browserStorage()?.setItem("rand-ai-appearance", "custom");
  }
}

// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  appearanceMode, beginAppearancePreview, cancelAppearancePreview,
  commitAppearancePreview, createBuiltinTemplate, initializeAppearance,
  previewAppearance, setAppearanceMode,
} from "./appearance";
import { activeColorTemplate, contrastRatio, createDefaultColorTemplate, themeColor } from "./colorTemplates";
import type { DesktopApi } from "../types";

beforeEach(() => { localStorage.clear(); delete window.randAiDesktop; });
afterEach(() => { delete window.randAiDesktop; });

describe("appearance preferences", () => {
  it("defaults to light and restores a saved dark choice before mounting", async () => {
    await initializeAppearance();
    expect(appearanceMode.value).toBe("light");
    expect(themeColor("application.background")).toBe("#FAFAFA");
    await setAppearanceMode("dark");
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(document.documentElement.style.getPropertyValue("--foreground")).toBe("#FAFAFA");
    await initializeAppearance();
    expect(appearanceMode.value).toBe("dark");
  });

  it("migrates a legacy custom template without losing it when switching presets", async () => {
    const custom = createDefaultColorTemplate();
    custom.colors["application.accent"] = "#123456";
    const stored = JSON.stringify(custom);
    localStorage.setItem("rand-ai-custom-template", stored);
    await initializeAppearance();
    expect(appearanceMode.value).toBe("custom");
    expect(themeColor("application.accent")).toBe("#123456");
    await setAppearanceMode("dark");
    await setAppearanceMode("light");
    expect(localStorage.getItem("rand-ai-custom-template")).toBe(stored);
    await setAppearanceMode("custom");
    expect(themeColor("application.accent")).toBe("#123456");
  });

  it("restores both mode and colors when canceling a built-in preset edit", async () => {
    await initializeAppearance();
    await setAppearanceMode("dark");
    const draft = beginAppearancePreview();
    draft.colors["application.background"] = "#FFFFFF";
    previewAppearance(draft);
    expect(appearanceMode.value).toBe("custom");
    expect(document.documentElement.classList.contains("dark")).toBe(false);
    cancelAppearancePreview();
    expect(appearanceMode.value).toBe("dark");
    expect(themeColor("application.background")).toBe("#171717");
    expect(localStorage.getItem("rand-ai-appearance")).toBe("dark");
  });

  it("commits an edited preset as Custom and restores it on restart", async () => {
    await initializeAppearance();
    const draft = beginAppearancePreview();
    draft.name = "My theme";
    draft.colors["controls.primary"] = "#123456";
    commitAppearancePreview(draft);
    await initializeAppearance();
    expect(appearanceMode.value).toBe("custom");
    expect(activeColorTemplate.value.name).toBe("My theme");
    expect(themeColor("controls.primary")).toBe("#123456");
  });

  it("keeps the current theme when desktop persistence fails", async () => {
    await initializeAppearance();
    window.randAiDesktop = { setAppearanceMode: vi.fn().mockRejectedValue(new Error("disk full")) } as unknown as DesktopApi;
    await expect(setAppearanceMode("dark")).rejects.toThrow("disk full");
    expect(appearanceMode.value).toBe("light");
  });

  it.each(["light", "dark"] as const)("provides readable %s text, controls, and chart labels", preset => {
    const { colors } = createBuiltinTemplate(preset);
    for (const [fg, bg] of [["text.primary", "surfaces.primary"], ["text.muted", "surfaces.primary"],
      ["text.inverse", "controls.primary"], ["charts.text", "charts.paper"]]) {
      expect(contrastRatio(colors[fg], colors[bg])).toBeGreaterThanOrEqual(4.5);
    }
    expect(colors["numbers.matched"]).not.toBe(colors["numbers.missed"]);
  });
});

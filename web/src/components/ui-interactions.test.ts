// @vitest-environment jsdom
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { defineComponent, h, nextTick, ref } from "vue";
import { flushPromises, mount, type VueWrapper } from "@vue/test-utils";
import DataTable from "./DataTable.vue";
import AppDialog from "./AppDialog.vue";
import AppSidebar from "./AppSidebar.vue";
import CommandPalette from "./CommandPalette.vue";
import { SidebarProvider } from "./ui/sidebar";
import { NativeSelect } from "./ui/native-select";
import { Input } from "./ui/input";
import { applicationCommands } from "../lib/commands";

const mounted: VueWrapper[] = [];
function render(component: Parameters<typeof mount>[0], options = {}) {
  const wrapper = mount(component, { attachTo: document.body, ...options });
  mounted.push(wrapper);
  return wrapper;
}
beforeAll(() => {
  window.matchMedia = vi.fn().mockImplementation(query => ({ matches: false, media: query,
    addEventListener: vi.fn(), removeEventListener: vi.fn(), addListener: vi.fn(), removeListener: vi.fn() }));
  Element.prototype.scrollIntoView = vi.fn();
  globalThis.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
});
afterEach(() => { mounted.splice(0).forEach(w => w.unmount()); document.body.innerHTML = ""; });

describe("migrated controls", () => {
  it("filters, paginates, resets the page, and retains value formatting", async () => {
    const wrapper = render(DataTable, { props: { pageSize: 2, table: { columns: ["Name", "Value"],
      rows: [{ Name: "Alpha", Value: true }, { Name: "Beta", Value: null }, { Name: "Gamma", Value: 3 }] } } });
    expect(wrapper.text()).toContain("Yes");
    expect(wrapper.text()).toContain("—");
    const next = wrapper.findAll("button").find(b => b.text() === "Next")!;
    await next.trigger("click");
    expect(wrapper.text()).toContain("Gamma");
    await wrapper.get('input[type="search"]').setValue("Alpha");
    expect(wrapper.text()).toContain("Page 1 of 1");
    expect(wrapper.text()).not.toContain("Gamma");
    await wrapper.get('input[type="search"]').setValue("missing");
    expect(wrapper.text()).toContain("No matching rows.");
  });

  it("preserves numeric and null select values across the component boundary", async () => {
    const chosen = ref<number | null>(null);
    const wrapper = render(defineComponent({ setup: () => () => h(NativeSelect,
      { modelValue: chosen.value, "onUpdate:modelValue": value => { chosen.value = value as number | null; } },
      { default: () => [h("option", { value: null }, "Automatic"), h("option", { value: 2 }, "Two")] }) }));
    await wrapper.get("select").setValue("2");
    expect(chosen.value).toBe(2);
    await wrapper.get("select").setValue("Automatic");
    expect(chosen.value).toBe(null);
  });

  it("preserves numeric input modifiers", async () => {
    const wrapper = render(defineComponent({ components: { Input }, setup: () => ({ amount: ref(7) }),
      template: '<Input v-model.number="amount" type="number" />' }));
    await wrapper.get("input").setValue("12");
    expect(wrapper.vm.amount).toBe(12);
  });

  it("filters commands with existing fuzzy search and blocks unavailable commands", async () => {
    const wrapper = render(CommandPalette, { props: { commands: applicationCommands, hasDataset: false } });
    await flushPromises();
    const input = document.querySelector('input[aria-label="Search commands"]') as HTMLInputElement;
    expect(input).not.toBeNull();
    input.value = "frequency";
    input.dispatchEvent(new Event("input", { bubbles: true }));
    await nextTick(); await flushPromises();
    const options = [...document.querySelectorAll('[data-slot="command-item"]')];
    expect(options.length).toBeGreaterThan(0);
    expect(options.every(el => el.hasAttribute("data-disabled"))).toBe(true);
    expect(wrapper.emitted("execute")).toBeUndefined();
  });

  it("executes an available command using the keyboard", async () => {
    const wrapper = render(CommandPalette, { props: { commands: applicationCommands, hasDataset: true } });
    await flushPromises();
    const input = document.querySelector('input[aria-label="Search commands"]') as HTMLInputElement;
    input.value = "number frequency";
    input.dispatchEvent(new Event("input", { bubbles: true }));
    await nextTick(); await flushPromises();
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }));
    await nextTick();
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    await flushPromises();
    expect(wrapper.emitted("execute")?.[0]).toEqual(["statistics.number-frequency"]);
  });

  it("exposes only supplied enabled navigation and expands Statistics from the icon rail", async () => {
    const open = ref(false);
    const onView = vi.fn();
    const wrapper = render(defineComponent({ setup: () => () => h(SidebarProvider,
      { open: open.value, "onUpdate:open": value => { open.value = value; } },
      { default: () => h(AppSidebar, { hasDataset: true, tabs: [{ id: "statistics", label: "Statistics" }],
        views: [{ id: "overview", label: "Overview" }], activeWorkspace: "statistics", activeView: "overview",
        loading: false, stale: false, onView }) }) }));
    expect(wrapper.text()).not.toContain("Predictions");
    const statistics = wrapper.findAll("button").find(b => b.text() === "Statistics")!;
    await statistics.trigger("click");
    expect(open.value).toBe(true);
    await wrapper.get('[data-slot="sidebar-menu-sub-button"]').trigger("click");
    expect(onView).toHaveBeenCalledWith("overview");
  });

  it("focuses dialogs and restores the opener after Escape", async () => {
    const opener = document.createElement("button"); document.body.append(opener); opener.focus();
    const visible = ref(true);
    const wrapper = render(defineComponent({ setup: () => () => visible.value
      ? h(AppDialog, { title: "Test dialog", onClose: () => { visible.value = false; } },
        { default: () => h("button", { id: "dialog-action" }, "Action") }) : null }));
    await flushPromises();
    expect(document.querySelector('[role="dialog"]')?.contains(document.activeElement)).toBe(true);
    document.activeElement?.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    await nextTick(); await flushPromises();
    expect(visible.value).toBe(false);
    wrapper.unmount();
    await flushPromises();
    expect(document.activeElement).toBe(opener);
  });
});

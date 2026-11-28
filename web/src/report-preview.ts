import { createApp, h, nextTick, ref } from "vue";
import LatestDrawComparisonView from "./views/LatestDrawComparisonView.vue";
import type { AnalysisPayload } from "./types";
import "./design-system.css";
import { initializeColorTemplateRuntime } from "./lib/colorTemplates";
import { initializeAppearance } from "./lib/appearance";

declare global {
  interface Window {
    renderDrawComparisonPreview?: (
      payload: AnalysisPayload,
    ) => Promise<void>;
  }
}

const analysis = ref<AnalysisPayload | null>(null);

window.renderDrawComparisonPreview = async (payload: AnalysisPayload) => {
  await rendererReady;
  analysis.value = payload;
  await nextTick();
  document.documentElement.dataset.reportReady = "true";
};

async function bootstrap() {
  initializeColorTemplateRuntime();
  await initializeAppearance();
  createApp({
  setup() {
    return () =>
      analysis.value
        ? h(LatestDrawComparisonView, { analysis: analysis.value })
        : h("p", "Preparing report preview...");
  },
}).mount("#app");
}
const rendererReady = bootstrap();

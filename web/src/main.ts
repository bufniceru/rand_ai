import { createApp } from "vue";
import App from "./App.vue";
import "./design-system.css";
import { initializeColorTemplateRuntime } from "./lib/colorTemplates";
import { initializeAppearance } from "./lib/appearance";

async function bootstrap(): Promise<void> {
  initializeColorTemplateRuntime();
  await initializeAppearance();
  createApp(App).mount("#app");
}

void bootstrap();

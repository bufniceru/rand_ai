<script setup lang="ts">
import { Tabs, TabsList, TabsTrigger, TabsContent } from "./components/ui/tabs";
import { Button as UiButton } from "@/components/ui/button";
import { Input as UiInput } from "@/components/ui/input";
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from "vue";
import type { DrawEditorData, DrawEditorEntry, PredictionAuditRecord, StrategyEfficacyRecord, StrategyId } from "./types";
import DrawNumberHitTooltip from "./components/DrawNumberHitTooltip.vue";
import { drawHistoryNumberHits } from "./lib/drawHistoryHits";

type EditorMode = "view" | "add" | "edit";
type DrawVisualization = "grid" | "circle";

interface CircularSpace {
  from: number;
  to: number;
  value: number;
  wraparound: boolean;
}

const props = withDefaults(defineProps<{
  embedded?: boolean;
  auditHistory?: PredictionAuditRecord[];
  efficacyHistory?: StrategyEfficacyRecord[];
  enabledStrategies?: StrategyId[];
  analysisStale?: boolean;
}>(), { auditHistory: () => [], efficacyHistory: () => [], enabledStrategies: () => [], analysisStale: false });
const emit = defineEmits<{ saved: [] }>();

const data = ref<DrawEditorData | null>(null);
const currentIndex = ref(0);
const mode = ref<EditorMode>("view");
const visualization = ref<DrawVisualization>("grid");
const editDate = ref("");
const editNumbers = ref<number[]>([]);
const originalDate = ref("");
const loading = ref(true);
const saving = ref(false);
const message = ref("");
const errorMessage = ref("");
const locallyStale = ref(false);
const hoveredNumber = ref<number | null>(null);
const hoverAnchor = shallowRef<HTMLElement | null>(null);
let hideTimer: ReturnType<typeof setTimeout> | undefined;

function keepHitsOpen() { clearTimeout(hideTimer); }
function closeHits() {
  keepHitsOpen();
  hoveredNumber.value = null;
  hoverAnchor.value = null;
}
function scheduleHitsClose() {
  keepHitsOpen();
  hideTimer = setTimeout(() => {
    if (hoverAnchor.value?.matches(':hover, :focus')
      || document.getElementById('draw-number-hit-tooltip')?.matches(':hover')) return;
    closeHits();
  }, 180);
}
function showHits(number: number, event: Event) {
  if (mode.value !== "view" || !displayedSet.value.has(number)) return;
  keepHitsOpen();
  hoveredNumber.value = number;
  hoverAnchor.value = event.currentTarget as HTMLElement;
}
const hoverResult = computed(() => currentDraw.value && hoveredNumber.value !== null
  ? drawHistoryNumberHits(currentDraw.value, hoveredNumber.value, props.auditHistory,
    props.enabledStrategies, props.analysisStale || locallyStale.value, props.efficacyHistory)
  : null);
watch([currentIndex, mode, visualization], closeHits);
watch(() => props.auditHistory, () => {
  locallyStale.value = false;
  closeHits();
});
onBeforeUnmount(closeHits);

const draws = computed(() => data.value?.draws ?? []);
const currentDraw = computed<DrawEditorEntry | null>(
  () => draws.value[currentIndex.value] ?? null,
);
const displayedNumbers = computed(() =>
  mode.value === "view" ? currentDraw.value?.numbers ?? [] : editNumbers.value,
);
const displayedSet = computed(() => new Set(displayedNumbers.value));
const displayedSpaces = computed<CircularSpace[]>(() => {
  if (displayedNumbers.value.length !== 6) return [];
  const ordered = [...displayedNumbers.value].sort((left, right) => left - right);
  const first = ordered[0]!;
  const last = ordered.at(-1)!;
  return [
    {
      from: last,
      to: first,
      value: (first - 1) + (49 - last),
      wraparound: true,
    },
    ...ordered.slice(0, -1).map((from, index) => {
      const to = ordered[index + 1]!;
      return { from, to, value: to - from - 1, wraparound: false };
    }),
  ];
});
const displayedSpaceTotal = computed(() =>
  displayedSpaces.value.reduce((total, space) => total + space.value, 0),
);
const canSave = computed(
  () => /^\d{4}-\d{2}-\d{2}$/.test(editDate.value) && editNumbers.value.length === 6,
);
const circleNumbers = Array.from({ length: 49 }, (_value, index) => {
  const number = index + 1;
  const angle = (index / 49) * Math.PI * 2 - Math.PI / 2;
  return {
    number,
    left: `${50 + Math.cos(angle) * 44}%`,
    top: `${50 + Math.sin(angle) * 44}%`,
  };
});

function navigate(index: number): void {
  if (!draws.value.length) return;
  currentIndex.value = Math.min(Math.max(Math.trunc(index), 0), draws.value.length - 1);
  mode.value = "view";
  message.value = "";
  errorMessage.value = "";
}

function beginAdd(): void {
  mode.value = "add";
  originalDate.value = "";
  editDate.value = new Date().toISOString().slice(0, 10);
  editNumbers.value = [];
  message.value = "";
  errorMessage.value = "";
}

function beginEdit(): void {
  if (!currentDraw.value) return;
  mode.value = "edit";
  originalDate.value = currentDraw.value.date;
  editDate.value = currentDraw.value.date;
  editNumbers.value = [...currentDraw.value.numbers];
  message.value = "";
  errorMessage.value = "";
}

function cancelEdit(): void {
  mode.value = "view";
  errorMessage.value = "";
}

function toggleNumber(number: number): void {
  if (mode.value === "view") return;
  if (displayedSet.value.has(number)) {
    editNumbers.value = editNumbers.value.filter((item) => item !== number);
  } else if (editNumbers.value.length < 6) {
    editNumbers.value = [...editNumbers.value, number].sort((left, right) => left - right);
  }
}

async function save(): Promise<void> {
  if (!window.randAiDesktop || !canSave.value) return;
  saving.value = true;
  message.value = "";
  errorMessage.value = "";
  try {
    const savedDate = editDate.value;
    data.value = await window.randAiDesktop.saveDraw({
      date: String(savedDate),
      numbers: [...editNumbers.value],
      ...(mode.value === "edit" ? { originalDate: originalDate.value } : {}),
    });
    locallyStale.value = true;
    currentIndex.value = Math.max(
      data.value.draws.findIndex((draw) => draw.date === savedDate),
      0,
    );
    mode.value = "view";
    message.value = "YAML saved first; the equivalent pickle was rebuilt. Reanalysis is ready in the main window.";
    emit("saved");
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : String(error);
  } finally {
    saving.value = false;
  }
}

onMounted(async () => {
  if (!window.randAiDesktop) {
    errorMessage.value = "Draw History is available inside the Electron application.";
    loading.value = false;
    return;
  }
  try {
    data.value = await window.randAiDesktop.getDrawEditorData();
    currentIndex.value = Math.max(data.value.draws.length - 1, 0);
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : String(error);
  } finally {
    loading.value = false;
  }
});
</script>

<template>
  <main class="draw-editor-shell" :class="{ 'embedded-draw-editor': embedded }">
    <section class="draw-editor-window">
      <header class="draw-editor-header">
        <div>
          <span>YAML-managed history</span>
          <h1>Draw History</h1>
          <p v-if="data">{{ data.yamlPath }}</p>
        </div>
        <div class="draw-editor-actions">
          <UiButton variant="domain" type="button" :disabled="loading || mode !== 'view'" @click="beginAdd">New draw</UiButton>
          <UiButton variant="domain" type="button" :disabled="!currentDraw || mode !== 'view'" @click="beginEdit">Edit draw</UiButton>
          <UiButton variant="domain" v-if="mode !== 'view'" type="button" @click="cancelEdit">Cancel</UiButton>
          <UiButton variant="domain" v-if="mode !== 'view'" class="primary" type="button" :disabled="!canSave || saving" @click="save">
            {{ saving ? "Saving…" : "Save draw" }}
          </UiButton>
        </div>
      </header>

      <nav class="draw-editor-navigation" aria-label="Draw navigation">
        <UiButton variant="domain" type="button" :disabled="currentIndex === 0 || mode !== 'view'" @click="navigate(0)">|&lt;</UiButton>
        <UiButton variant="domain" type="button" :disabled="currentIndex === 0 || mode !== 'view'" @click="navigate(currentIndex - 1)">&lt;</UiButton>
        <label>
          <span>Draw</span>
          <UiInput
            :model-value="currentIndex + 1"
            type="number"
            min="1"
            :max="draws.length"
            :disabled="mode !== 'view'"
            @change="navigate(Number(($event.target as HTMLInputElement).value) - 1)" />
          <small>of {{ draws.length }}</small>
        </label>
        <UiButton variant="domain" type="button" :disabled="currentIndex >= draws.length - 1 || mode !== 'view'" @click="navigate(currentIndex + 1)">&gt;</UiButton>
        <UiButton variant="domain" type="button" :disabled="currentIndex >= draws.length - 1 || mode !== 'view'" @click="navigate(draws.length - 1)">&gt;|</UiButton>
        <label class="draw-date-field">
          <span>Date</span>
          <UiInput v-if="mode !== 'view'" v-model="editDate" type="date" />
          <strong v-else>{{ currentDraw?.date ?? "—" }}</strong>
        </label>
        <div class="draw-selection-count">
          <span>Selected</span>
          <strong>{{ displayedNumbers.length }} / 6</strong>
        </div>
      </nav>

      <Tabs :model-value="visualization" @update:model-value="visualization = $event as DrawVisualization">
        <TabsList class="draw-editor-view-tabs" aria-label="Draw visualization">
          <TabsTrigger value="grid">7×7 Grid</TabsTrigger>
          <TabsTrigger value="circle">PyLotto Circle</TabsTrigger>
        </TabsList>
        <TabsContent :value="visualization">
      <section v-if="!loading && data" class="draw-editor-content">
        <div
          v-if="visualization === 'grid'"
          class="draw-editor-grid"
          role="grid"
          aria-label="Draw numbers in a 7 by 7 grid"
        >
          <UiButton variant="domain"
            v-for="number in 49"
            :key="number"
            type="button"
            role="gridcell"
            :class="{ selected: displayedSet.has(number), editable: mode !== 'view' }"
            :aria-pressed="displayedSet.has(number)"
            :aria-describedby="hoveredNumber === number ? 'draw-number-hit-tooltip' : undefined"
            @mouseenter="showHits(number, $event)"
            @mouseleave="scheduleHitsClose"
            @focus="showHits(number, $event)"
            @blur="scheduleHitsClose"
            @click="toggleNumber(number)"
          >
            {{ number }}
          </UiButton>
        </div>
        <div
          v-else
          class="draw-editor-circle"
          role="group"
          aria-label="Draw numbers arranged around a PyLotto circle"
        >
          <div class="draw-editor-circle-rings" aria-hidden="true" />
          <div class="draw-editor-circle-center" aria-hidden="true">
            <span>Draw</span>
            <strong>{{ currentIndex + 1 }}</strong>
            <small>{{ displayedNumbers.length }} / 6 selected</small>
          </div>
          <UiButton variant="domain"
            v-for="entry in circleNumbers"
            :key="entry.number"
            type="button"
            :class="{
              selected: displayedSet.has(entry.number),
              editable: mode !== 'view',
            }"
            :style="{ left: entry.left, top: entry.top }"
            :aria-pressed="displayedSet.has(entry.number)"
            :aria-describedby="hoveredNumber === entry.number ? 'draw-number-hit-tooltip' : undefined"
            @mouseenter="showHits(entry.number, $event)"
            @mouseleave="scheduleHitsClose"
            @focus="showHits(entry.number, $event)"
            @blur="scheduleHitsClose"
            @click="toggleNumber(entry.number)"
          >
            {{ entry.number }}
          </UiButton>
        </div>
        <div class="draw-editor-summary">
          <span v-if="mode !== 'view'">{{ mode === "add" ? "New draw" : "Editing draw" }}</span>
          <div v-if="mode !== 'view'">
            <strong v-for="number in displayedNumbers" :key="number">{{ number }}</strong>
            <i v-for="slot in 6 - displayedNumbers.length" :key="`empty-${slot}`">—</i>
          </div>
          <p v-if="mode !== 'view'">Select exactly six numbers, set the date, then save.</p>
          <p v-else>Use the navigation controls to browse the complete YAML draw history.</p>
          <section
            v-if="visualization === 'circle'"
            class="draw-editor-space-report"
            aria-label="Six circular spaces"
          >
            <header>
              <span>Circular spaces</span>
              <strong v-if="displayedSpaces.length">
                Total {{ displayedSpaceTotal }} / 43
              </strong>
            </header>
            <ol v-if="displayedSpaces.length">
              <li
                v-for="space in displayedSpaces"
                :key="`${space.from}-${space.to}`"
                :class="{ wraparound: space.wraparound }"
              >
                <span>{{ space.from }} → {{ space.to }}</span>
                <strong>{{ space.value }}</strong>
                <small>{{ space.wraparound ? "wraparound" : "between" }}</small>
              </li>
            </ol>
            <p v-else>Select six numbers to calculate all circular spaces.</p>
          </section>
        </div>
      </section>

      <section v-else-if="loading" class="dialog-empty-state">
        <strong>Loading draw history…</strong>
      </section>
        </TabsContent>
      </Tabs>
      <p v-if="message" class="draw-editor-status success">{{ message }}</p>
      <p v-if="errorMessage" class="draw-editor-status error">{{ errorMessage }}</p>
    </section>
    <DrawNumberHitTooltip v-if="hoveredNumber !== null && hoverAnchor && currentDraw && hoverResult"
      :anchor="hoverAnchor" :draw="currentDraw" :number="hoveredNumber" :result="hoverResult"
      @enter="keepHitsOpen" @leave="scheduleHitsClose" @dismiss="closeHits" />
  </main>
</template>

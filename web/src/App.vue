<script setup lang="ts">
import { Card as UiCard } from "@/components/ui/card";
import { Button as UiButton } from "@/components/ui/button";
import { Input as UiInput } from "@/components/ui/input";
import { NativeSelect as UiSelect } from "@/components/ui/native-select";
import { computed, nextTick, onBeforeUnmount, onMounted, reactive, ref, watch } from "vue";
import CommandPalette from "./components/CommandPalette.vue";
import CommandResultOverlay from "./components/CommandResultOverlay.vue";
import SettingsDialog from "./components/SettingsDialog.vue";
import AppearanceDialog from "./components/AppearanceDialog.vue";
import TrustDialog from "./components/TrustDialog.vue";
import DrawEditorDialogApp from "./DrawEditorDialogApp.vue";
import { buildFigures } from "./lib/figureBuilders";
import {
  beginAppearancePreview as beginColorTemplatePreview,
  cancelAppearancePreview as cancelColorTemplatePreview,
  commitAppearancePreview as commitColorTemplatePreview,
  previewAppearance as previewColorTemplate,
  appearanceMode, setAppearanceMode,
} from "./lib/appearance";
import { themeRevision } from "./lib/colorTemplates";
import AppSidebar from "./components/AppSidebar.vue";
import { SidebarProvider, SidebarTrigger } from "./components/ui/sidebar";
import { Button } from "./components/ui/button";
import { NativeSelect } from "./components/ui/native-select";
import { Collapsible, CollapsibleTrigger, CollapsibleContent } from "./components/ui/collapsible";
import { Progress } from "./components/ui/progress";
import { Alert, AlertTitle, AlertDescription } from "./components/ui/alert";
import { ChevronDown, Settings, Search, SlidersHorizontal } from "@lucide/vue";
import { configurePossibleDrawContext } from "./lib/possibleDrawPlans";
import {
  applicationCommands,
  type CommandExecutionContext,
  type CommandResultOverlayState,
} from "./lib/commands";
import PossibleDrawDialogApp from "./PossibleDrawDialogApp.vue";
import FirstNumberDirectionView from "./views/FirstNumberDirectionView.vue";
import AutocorrelationView from "./views/AutocorrelationView.vue";
import CoOccurrenceView from "./views/CoOccurrenceView.vue";
import CircleNumberSelectorView from "./views/CircleNumberSelectorView.vue";
import CombinedPredictionGridView from "./views/CombinedPredictionGridView.vue";
import DrawPortfolioView from "./views/DrawPortfolioView.vue";
import ExportView from "./views/ExportView.vue";
import GapsView from "./views/GapsView.vue";
import LastSeenGapHighlightView from "./views/LastSeenGapHighlightView.vue";
import LastSeenHighlightView from "./views/LastSeenHighlightView.vue";
import LastSeenSpaceHighlightView from "./views/LastSeenSpaceHighlightView.vue";
import LatestDrawComparisonView from "./views/LatestDrawComparisonView.vue";
import NumbersView from "./views/NumbersView.vue";
import NonlinearDynamicsView from "./views/NonlinearDynamicsView.vue";
import OverviewView from "./views/OverviewView.vue";
import PredictionAuditView from "./views/PredictionAuditView.vue";
import RandomnessView from "./views/RandomnessView.vue";
import RelationshipsView from "./views/RelationshipsView.vue";
import SpacesView from "./views/SpacesView.vue";
import SpaceGroupsView from "./views/SpaceGroupsView.vue";
import StrategyEffectivenessView from "./views/StrategyEffectivenessView.vue";
import StrategyHitStatisticsView from "./views/StrategyHitStatisticsView.vue";
import type {
  AnalysisOptions,
  AnalysisPayload,
  AnalysisProgress,
  ColorTemplate,
  CombinedPredictionDialogData,
  DatasetSelection,
  MenuAction,
  RecentDataset,
  ReportId,
  ReportPluginState,
  StrategyId,
  StrategyPlugin,
  StrategyPluginState,
  ViewId,
  WorkspaceTabId,
} from "./types";

const views: { id: ViewId; label: string; shortLabel: string }[] = [
  { id: "overview", label: "Overview", shortLabel: "Overview" },
  { id: "numbers", label: "Numbers", shortLabel: "Numbers" },
  { id: "spaces", label: "Spaces", shortLabel: "Spaces" },
  { id: "space-groups", label: "Border Groups", shortLabel: "Border Groups" },
  { id: "relationships", label: "Relationships", shortLabel: "Relationships" },
  { id: "randomness", label: "Randomness", shortLabel: "Randomness" },
  {
    id: "nonlinear-dynamics",
    label: "Nonlinear Dynamics",
    shortLabel: "Nonlinear Dynamics",
  },
  {
    id: "autocorrelation",
    label: "Autocorrelation",
    shortLabel: "Autocorrelation",
  },
  { id: "first-number-direction", label: "Number Directions", shortLabel: "Number Directions" },
  {
    id: "co-occurrence",
    label: "Co-occurrence",
    shortLabel: "Co-occurrence",
  },
  {
    id: "prediction-audit",
    label: "Prediction Audit",
    shortLabel: "Prediction Audit",
  },
  {
    id: "draw-comparison",
    label: "Latest Draw vs Predictions",
    shortLabel: "Draw vs Predictions",
  },
  {
    id: "strategy-effectiveness",
    label: "Strategy Effectiveness",
    shortLabel: "Effectiveness",
  },
  { id: "strategy-hit-statistics", label: "Strategy Hit Statistics", shortLabel: "Strategy Hits" },
  { id: "gaps", label: "Gaps", shortLabel: "Gaps" },
  { id: "export", label: "Export", shortLabel: "Export" },
];

const workspaceTabs: {
  id: WorkspaceTabId;
  label: string;
  reportId?: ReportId;
}[] = [
  { id: "statistics", label: "Statistics" },
  { id: "last-seen", label: "Last seen", reportId: "last-seen" },
  { id: "circle", label: "Circle" },
  {
    id: "last-seen-gap",
    label: "Last seen gaps",
    reportId: "last-seen-gap",
  },
  {
    id: "last-seen-space",
    label: "Last seen spaces",
    reportId: "last-seen-space",
  },
  { id: "predictions", label: "Predictions", reportId: "predictions" },
  {
    id: "draw-portfolio",
    label: "Draw Portfolio",
    reportId: "draw-portfolio",
  },
  {
    id: "possible-draw",
    label: "Possible Draw",
    reportId: "possible-draw",
  },
  { id: "draw-history", label: "Draw History" },
];

const sidebarOpen = ref(window.localStorage.getItem("rand-ai-sidebar-open") !== "false");
const filtersOpen = ref(false);
const savingTheme = ref(false);
watch(sidebarOpen, value => window.localStorage.setItem("rand-ai-sidebar-open", String(value)));
async function changeTheme(value: unknown): Promise<void> {
  if (savingTheme.value) return;
  savingTheme.value = true;
  try { await setAppearanceMode(value as "light" | "dark" | "custom"); }
  catch (error) { errorMessage.value = error instanceof Error ? error.message : String(error); }
  finally { savingTheme.value = false; }
}

const activeView = ref<ViewId>("overview");
const activeWorkspaceTab = ref<WorkspaceTabId>("statistics");
const visitedWorkspaceTabs = ref<Set<WorkspaceTabId>>(new Set(["statistics"]));
const enabledReportIds = ref<ReportId[]>([]);
const enabledStrategyIds = ref<StrategyId[]>([]);
const strategyPlugins = ref<StrategyPlugin[]>([]);
const recentDatasets = ref<RecentDataset[]>([]);
const commandPaletteOpen = ref(false);
const commandResultState = ref<CommandResultOverlayState | null>(null);
const settingsOpen = ref(false);
const savingSettings = ref(false);
const appearanceOpen = ref(false);
const savingAppearance = ref(false);
const appearanceStartingTemplate = ref<ColorTemplate | null>(null);
const appearanceError = ref("");
const updatingStrategySelection = ref(false);
const lastSeenDrawCountStorageKey = "rand-ai-last-seen-draw-count";
const borderSpaceStorageKey = "rand-ai-border-space";
const targetGroupCountStorageKey = "rand-ai-target-group-count";
const storedLastSeenDrawCount = Number(
  window.localStorage.getItem(lastSeenDrawCountStorageKey) ?? "50",
);
const lastSeenDrawCount = ref(
  Number.isFinite(storedLastSeenDrawCount)
    ? Math.max(1, Math.trunc(storedLastSeenDrawCount))
    : 50,
);
const storedBorderSpace = Number(
  window.localStorage.getItem(borderSpaceStorageKey) ?? "7",
);
const initialBorderSpace = Number.isFinite(storedBorderSpace)
  ? Math.min(Math.max(Math.trunc(storedBorderSpace), 0), 43)
  : 7;
const storedTargetGroupCount = Number(
  window.localStorage.getItem(targetGroupCountStorageKey),
);
const initialTargetGroupCount = (
  Number.isInteger(storedTargetGroupCount) &&
  storedTargetGroupCount >= 1 &&
  storedTargetGroupCount <= 6 &&
  (storedTargetGroupCount === 1 ||
    storedTargetGroupCount * (initialBorderSpace + 1) <= 43)
) ? storedTargetGroupCount : null;
const lastSeenReferenceOffset = ref(0);
const pendingDataset = ref<DatasetSelection | null>(null);
const activeDataset = ref<DatasetSelection | null>(null);
const analysis = ref<AnalysisPayload | null>(null);
const analysisStale = ref(false);
const loading = ref(false);
const loadingDataset = ref<DatasetSelection | null>(null);
const loadingProgress = ref(0);
const loadingExplanation = ref("Preparing the analysis request");
const exporting = ref(false);
const errorMessage = ref("");
const exportMessage = ref("");
const statusMessage = ref("Waiting for a trusted dataset");
const options = reactive<AnalysisOptions>({
  selectedNumbers: [1, 2, 3, 4, 5, 6],
  trendBins: 100,
  correlationMethod: "pearson",
  borderSpace: initialBorderSpace,
  targetGroupCount: initialTargetGroupCount,
  enabledReports: [],
  enabledStrategies: [],
});
let unsubscribeMenu: (() => void) | null = null;
let unsubscribeAnalysisProgress: (() => void) | null = null;
let progressTimer: ReturnType<typeof setInterval> | null = null;
let loadingProgressTarget = 1;
let progressCompletionResolver: (() => void) | null = null;
let reportRefreshPending = false;
let commandExecutionToken = 0;
let commandReturnFocus: HTMLElement | null = null;

const figures = computed(() => {
  themeRevision.value;
  return analysis.value ? buildFigures(analysis.value) : {};
});
const enabledViews = computed(() =>
  views.filter(
    (view) =>
      view.id === "export" ||
      enabledReportIds.value.includes(view.id as ReportId),
  ),
);
const enabledWorkspaceTabs = computed(() =>
  workspaceTabs.filter(
    (tab) => !tab.reportId || enabledReportIds.value.includes(tab.reportId),
  ),
);
const activeViewLabel = computed(
  () => views.find((view) => view.id === activeView.value)?.label ?? "Overview",
);
const activeWorkspaceLabel = computed(() => {
  if (activeWorkspaceTab.value === "statistics") {
    return `Statistics · ${activeViewLabel.value}`;
  }
  return (
    workspaceTabs.find((tab) => tab.id === activeWorkspaceTab.value)?.label ??
    "Statistics"
  );
});
const combinedPredictionData = computed<CombinedPredictionDialogData | null>(
  () =>
    analysis.value
      ? {
          dataset: analysis.value.dataset,
          predictions: analysis.value.combinedPredictions,
          predictionSuites: analysis.value.predictionSuites,
          strategyEfficacyHistory: analysis.value.strategyEfficacyHistory,
          history: analysis.value.history,
          possibleDraw: analysis.value.possibleDraw,
        }
      : null,
);
const latestTargetDrawNumber = computed(() => {
  const latest = analysis.value?.history.at(-1);
  return latest ? latest.drawNumber + 1 : null;
});
watch(
  combinedPredictionData,
  (data) => {
    const latestSuite = data?.predictionSuites.at(-1);
    const targetDrawNumber = latestSuite?.targetDrawNumber ?? latestTargetDrawNumber.value;
    if (!data || targetDrawNumber === null) return;
    configurePossibleDrawContext({
      datasetId: data.dataset.path,
      targetDrawId: String(targetDrawNumber),
    });
  },
  { immediate: true },
);
const maxLastSeenDrawCount = computed(() =>
  Math.max(1, analysis.value?.history.length ?? 250),
);
const visibleLastSeenDrawCount = computed(() =>
  Math.min(lastSeenDrawCount.value, maxLastSeenDrawCount.value),
);

function isReportEnabled(reportId: ReportId): boolean {
  return enabledReportIds.value.includes(reportId);
}

function ensureActiveView(): void {
  if (enabledViews.value.some((view) => view.id === activeView.value)) return;
  activeView.value = enabledViews.value[0]?.id ?? "export";
}

function ensureActiveWorkspaceTab(): void {
  if (
    enabledWorkspaceTabs.value.some(
      (tab) => tab.id === activeWorkspaceTab.value,
    )
  ) {
    return;
  }
  selectWorkspaceTab("statistics");
}

function selectWorkspaceTab(tabId: WorkspaceTabId): void {
  if (!enabledWorkspaceTabs.value.some((tab) => tab.id === tabId)) return;
  activeWorkspaceTab.value = tabId;
  if (!visitedWorkspaceTabs.value.has(tabId)) {
    visitedWorkspaceTabs.value = new Set([
      ...visitedWorkspaceTabs.value,
      tabId,
    ]);
  }
}

function acceptReportPluginState(state: ReportPluginState): void {
  enabledReportIds.value = [...state.enabledReports];
  options.enabledReports = [...state.enabledReports];
  ensureActiveView();
  ensureActiveWorkspaceTab();
}

function acceptStrategyPluginState(state: StrategyPluginState): void {
  strategyPlugins.value = state.plugins.map((plugin) => ({ ...plugin }));
  enabledStrategyIds.value = [...state.enabledStrategies];
  options.enabledStrategies = [...state.enabledStrategies];
}

function strategySelectionChanged(strategyIds: readonly StrategyId[]): boolean {
  return (
    strategyIds.length !== enabledStrategyIds.value.length ||
    strategyIds.some(
      (strategyId, index) => strategyId !== enabledStrategyIds.value[index],
    )
  );
}

async function updateStrategySelection(
  strategyIds: StrategyId[],
  afterPersist?: () => void,
): Promise<boolean> {
  if (!window.randAiDesktop || !strategySelectionChanged(strategyIds)) {
    return false;
  }

  updatingStrategySelection.value = true;
  try {
    const state = await window.randAiDesktop.setStrategyPlugins(strategyIds);
    acceptStrategyPluginState(state);
    afterPersist?.();
    if (activeDataset.value) {
      if (loading.value) reportRefreshPending = true;
      else await analyzeDataset(activeDataset.value, normalizeOptions());
    }
    return true;
  } finally {
    updatingStrategySelection.value = false;
  }
}

async function applyPredictionStrategySelection(
  strategyIds: StrategyId[],
): Promise<void> {
  errorMessage.value = "";
  try {
    await updateStrategySelection(strategyIds);
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : String(error);
  }
}

async function openSettings(): Promise<void> {
  if (!window.randAiDesktop) {
    settingsOpen.value = true;
    return;
  }
  errorMessage.value = "";
  try {
    acceptStrategyPluginState(
      await window.randAiDesktop.getStrategyPlugins(),
    );
    settingsOpen.value = true;
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : String(error);
  }
}

function commandAvailabilityContext(): { hasDataset: boolean } {
  return { hasDataset: Boolean(analysis.value) };
}

function openCommandPalette(): void {
  if (
    commandPaletteOpen.value ||
    commandResultState.value ||
    loading.value ||
    settingsOpen.value ||
    appearanceOpen.value ||
    pendingDataset.value
  ) return;
  commandReturnFocus = document.activeElement instanceof HTMLElement
    ? document.activeElement
    : null;
  commandPaletteOpen.value = true;
}

function restoreCommandFocus(): void {
  const target = commandReturnFocus;
  commandReturnFocus = null;
  void nextTick(() => target?.focus());
}

function closeCommandPalette(): void {
  commandPaletteOpen.value = false;
  restoreCommandFocus();
}

function closeCommandResult(): void {
  commandExecutionToken += 1;
  commandResultState.value = null;
  restoreCommandFocus();
}

async function executeAppCommand(commandId: string): Promise<void> {
  const command = applicationCommands.find((entry) => entry.id === commandId);
  if (!command || command.disabledReason(commandAvailabilityContext())) return;
  const api = window.randAiDesktop;
  commandPaletteOpen.value = false;
  const token = ++commandExecutionToken;
  commandResultState.value = { status: "loading", title: `${command.category}: ${command.title}` };
  try {
    if (!api) throw new Error("Statistics commands require the Electron desktop application.");
    const context: CommandExecutionContext = {
      ...commandAvailabilityContext(),
      borderSpace: options.borderSpace,
      runStatisticsCommand: (request) => api.runStatisticsCommand(request),
    };
    const result = await command.execute(context);
    if (token === commandExecutionToken) {
      commandResultState.value = { status: "ready", result };
    }
  } catch (error) {
    if (token === commandExecutionToken) {
      commandResultState.value = {
        status: "error",
        title: `${command.category}: ${command.title}`,
        message: error instanceof Error ? error.message : String(error),
      };
    }
  }
}

function openAppearance(): void {
  appearanceStartingTemplate.value = beginColorTemplatePreview();
  appearanceError.value = "";
  settingsOpen.value = false;
  appearanceOpen.value = true;
}

function cancelAppearance(): void {
  cancelColorTemplatePreview();
  appearanceOpen.value = false;
  appearanceStartingTemplate.value = null;
  appearanceError.value = "";
}

async function applyAppearance(template: ColorTemplate): Promise<void> {
  savingAppearance.value = true;
  appearanceError.value = "";
  try {
    const saved = window.randAiDesktop
      ? await window.randAiDesktop.applyColorTemplate(template)
      : template;
    commitColorTemplatePreview(saved);
    appearanceOpen.value = false;
    appearanceStartingTemplate.value = null;
  } catch (error) {
    appearanceError.value = error instanceof Error ? error.message : String(error);
  } finally {
    savingAppearance.value = false;
  }
}

async function saveSettings(
  strategyIds: StrategyId[],
  requestedLastSeenDrawCount: number,
  requestedBorderSpace: number,
  requestedTargetGroupCount: number | null,
): Promise<void> {
  if (!window.randAiDesktop) return;
  savingSettings.value = true;
  errorMessage.value = "";
  try {
    const nextLastSeenDrawCount = Math.min(
      Math.max(Math.trunc(requestedLastSeenDrawCount || 1), 1),
      maxLastSeenDrawCount.value,
    );
    lastSeenDrawCount.value = nextLastSeenDrawCount;
    lastSeenReferenceOffset.value = Math.min(
      lastSeenReferenceOffset.value,
      nextLastSeenDrawCount - 1,
    );
    window.localStorage.setItem(
      lastSeenDrawCountStorageKey,
      String(nextLastSeenDrawCount),
    );
    const nextBorderSpace = Math.min(
      Math.max(Math.trunc(requestedBorderSpace || 0), 0),
      43,
    );
    const borderSpaceChanged = nextBorderSpace !== options.borderSpace;
    const requestedTarget = Number(requestedTargetGroupCount);
    const nextTargetGroupCount = (
      requestedTargetGroupCount !== null &&
      Number.isInteger(requestedTarget) &&
      requestedTarget >= 1 &&
      requestedTarget <= 6 &&
      (requestedTarget === 1 || requestedTarget * (nextBorderSpace + 1) <= 43)
    ) ? requestedTarget : null;
    const targetGroupCountChanged =
      nextTargetGroupCount !== options.targetGroupCount;
    options.borderSpace = nextBorderSpace;
    options.targetGroupCount = nextTargetGroupCount;
    window.localStorage.setItem(borderSpaceStorageKey, String(nextBorderSpace));
    window.localStorage.setItem(
      targetGroupCountStorageKey,
      nextTargetGroupCount === null ? "automatic" : String(nextTargetGroupCount),
    );
    if (strategySelectionChanged(strategyIds)) {
      await updateStrategySelection(strategyIds, () => {
        settingsOpen.value = false;
      });
    } else {
      settingsOpen.value = false;
      if ((borderSpaceChanged || targetGroupCountChanged) && activeDataset.value) {
        if (loading.value) reportRefreshPending = true;
        else await analyzeDataset(activeDataset.value, normalizeOptions());
      }
    }
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : String(error);
  } finally {
    savingSettings.value = false;
  }
}

function normalizeOptions(): AnalysisOptions {
  let selectedNumbers = [...new Set(options.selectedNumbers)]
    .filter((number) => Number.isInteger(number) && number >= 1 && number <= 49)
    .sort((left, right) => left - right);
  if (selectedNumbers.length === 0 && isReportEnabled("numbers")) {
    throw new Error("Select at least one number for the trend chart.");
  }
  if (selectedNumbers.length === 0) selectedNumbers = [1];
  const maximumBins = Math.min(500, analysis.value?.dataset.drawCount ?? 500);
  return {
    selectedNumbers,
    trendBins: Math.min(Math.max(Math.trunc(options.trendBins), 1), maximumBins),
    correlationMethod: options.correlationMethod,
    borderSpace: Math.min(Math.max(Math.trunc(options.borderSpace), 0), 43),
    targetGroupCount: options.targetGroupCount,
    enabledReports: [...enabledReportIds.value],
    enabledStrategies: [...enabledStrategyIds.value],
  };
}

async function chooseDataset(): Promise<void> {
  errorMessage.value = "";
  if (!window.randAiDesktop) {
    errorMessage.value = "Dataset access is available in the Electron desktop application.";
    return;
  }
  try {
    const dataset = await window.randAiDesktop.openDataset();
    if (dataset) stageDataset(dataset);
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : String(error);
  }
}

function recentDatasetKind(dataset: RecentDataset): string {
  return /\.ya?ml$/i.test(dataset.path) ? "YAML" : "Pickle";
}

async function chooseRecentDataset(dataset: RecentDataset): Promise<void> {
  errorMessage.value = "";
  if (!window.randAiDesktop) {
    errorMessage.value = "Dataset access is available in the Electron desktop application.";
    return;
  }
  try {
    stageDataset(await window.randAiDesktop.openRecentDataset(dataset.path));
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : String(error);
    try {
      recentDatasets.value = await window.randAiDesktop.getRecentDatasets();
    } catch {
      // Keep the existing list if refreshing it also fails.
    }
  }
}

function stageDataset(dataset: DatasetSelection): void {
  errorMessage.value = "";
  if (dataset.requiresTrust === false) {
    pendingDataset.value = null;
    statusMessage.value = `Opening ${dataset.name}; preparing managed pickle…`;
    void analyzeDataset(dataset, normalizeOptions());
    return;
  }
  pendingDataset.value = dataset;
}

async function analyzeDataset(
  dataset: DatasetSelection,
  requestedOptions: AnalysisOptions,
  forceReanalysis = false,
): Promise<void> {
  if (!window.randAiDesktop) {
    errorMessage.value = "The Python bridge is only available inside Electron.";
    return;
  }
  loading.value = true;
  loadingDataset.value = dataset;
  loadingProgress.value = 1;
  loadingProgressTarget = 1;
  loadingExplanation.value =
    dataset.requiresTrust === false
      ? "Preparing the YAML dataset and managed pickle"
      : "Preparing the trusted dataset for the Python engine";
  errorMessage.value = "";
  exportMessage.value = "";
  statusMessage.value = `${loadingExplanation.value} · 1%`;
  if (progressTimer !== null) clearInterval(progressTimer);
  progressTimer = setInterval(() => {
    if (loadingProgress.value >= loadingProgressTarget) return;
    loadingProgress.value += 1;
    statusMessage.value = `${loadingExplanation.value} · ${loadingProgress.value}%`;
    if (loadingProgress.value === 100 && progressCompletionResolver) {
      progressCompletionResolver();
      progressCompletionResolver = null;
    }
  }, 35);
  try {
    const payload = await window.randAiDesktop.analyzeDataset({
      path: dataset.path,
      options: requestedOptions,
      forceReanalysis,
    });
    const datasetChanged = activeDataset.value?.path !== dataset.path;
    activeDataset.value = dataset;
    analysis.value = payload;
    analysisStale.value = false;
    if (datasetChanged) {
      lastSeenReferenceOffset.value = 0;
      selectWorkspaceTab("statistics");
    }
    options.selectedNumbers = [...payload.options.selectedNumbers];
    options.trendBins = payload.options.trendBins;
    options.correlationMethod = payload.options.correlationMethod;
    options.borderSpace = payload.options.borderSpace;
    options.targetGroupCount = payload.options.targetGroupCount;
    ensureActiveView();
    pendingDataset.value = null;
    loadingProgressTarget = 100;
    loadingExplanation.value = "Analysis ready";
    await new Promise<void>((resolve) => {
      if (loadingProgress.value === 100) {
        resolve();
      } else {
        progressCompletionResolver = resolve;
      }
    });
    statusMessage.value = "Ready";
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : String(error);
    statusMessage.value = "Analysis failed";
  } finally {
    if (progressTimer !== null) clearInterval(progressTimer);
    progressTimer = null;
    progressCompletionResolver = null;
    loading.value = false;
    loadingDataset.value = null;
    if (reportRefreshPending && activeDataset.value) {
      reportRefreshPending = false;
      void analyzeDataset(activeDataset.value, normalizeOptions());
    }
  }
}

async function confirmTrust(): Promise<void> {
  if (!pendingDataset.value) return;
  const dataset = pendingDataset.value;
  pendingDataset.value = null;
  try {
    await analyzeDataset(dataset, normalizeOptions());
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : String(error);
    statusMessage.value = "Analysis failed";
  }
}

function handleAnalysisProgress(progress: AnalysisProgress): void {
  if (!loading.value) return;
  const percent = Math.min(Math.max(Math.trunc(progress.percent), 0), 100);
  loadingProgressTarget = Math.max(loadingProgressTarget, percent);
  loadingExplanation.value = progress.message;
  statusMessage.value = `${progress.message} · ${loadingProgress.value}%`;
}

async function applyOptions(forceReanalysis = false): Promise<void> {
  if (!activeDataset.value) return;
  try {
    await analyzeDataset(
      activeDataset.value,
      normalizeOptions(),
      forceReanalysis,
    );
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : String(error);
  }
}

async function exportAnalysis(): Promise<void> {
  if (!window.randAiDesktop || !analysis.value) return;
  exporting.value = true;
  exportMessage.value = "";
  statusMessage.value = "Exporting analysis…";
  try {
    const result = await window.randAiDesktop.exportAnalysis({
      options: normalizeOptions(),
    });
    exportMessage.value = result.canceled
      ? "Export canceled."
      : `Saved analysis to ${result.path}.`;
    statusMessage.value = result.canceled ? "Ready" : "Export complete";
  } catch (error) {
    exportMessage.value = error instanceof Error ? error.message : String(error);
    statusMessage.value = "Export failed";
  } finally {
    exporting.value = false;
  }
}

function handleDrawHistorySaved(): void {
  analysisStale.value = true;
  statusMessage.value =
    "Draw history saved · Statistics need Analyze → Reanalyze";
}

function handleWorkspaceShortcut(event: KeyboardEvent): void {
  if (commandResultState.value) {
    if (event.key === "Escape") {
      event.preventDefault();
      closeCommandResult();
    }
    return;
  }
  if (commandPaletteOpen.value) return;
  const paletteShortcut =
    event.key === "F1" ||
    ((event.ctrlKey || event.metaKey) && !event.shiftKey && !event.altKey && event.key.toLowerCase() === "k") ||
    ((event.ctrlKey || event.metaKey) &&
      event.shiftKey &&
      !event.altKey &&
      event.key.toLowerCase() === "p");
  if (paletteShortcut) {
    event.preventDefault();
    openCommandPalette();
    return;
  }
  if (
    !event.altKey &&
    !event.ctrlKey &&
    !event.metaKey &&
    !event.shiftKey &&
    !settingsOpen.value &&
    !loading.value &&
    ["last-seen", "last-seen-gap", "last-seen-space"].includes(
      activeWorkspaceTab.value,
    ) &&
    (event.key === "ArrowDown" || event.key === "ArrowUp")
  ) {
    const maximumOffset = Math.max(0, visibleLastSeenDrawCount.value - 1);
    const nextOffset =
      event.key === "ArrowDown"
        ? Math.min(lastSeenReferenceOffset.value + 1, maximumOffset)
        : Math.max(lastSeenReferenceOffset.value - 1, 0);
    if (nextOffset !== lastSeenReferenceOffset.value) {
      lastSeenReferenceOffset.value = nextOffset;
    }
    event.preventDefault();
    return;
  }
  if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  const tabId = {
    Digit1: "predictions",
    Digit2: "possible-draw",
    Digit3: "draw-history",
    Digit4: "draw-portfolio",
  }[event.code] as WorkspaceTabId | undefined;
  if (!tabId) return;
  event.preventDefault();
  selectWorkspaceTab(tabId);
}

function handleMenuAction(message: MenuAction): void {
  if (message.action === "datasetSelected") {
    stageDataset(message.dataset);
    return;
  }
  if (message.action === "openView") {
    selectWorkspaceTab("statistics");
    activeView.value = message.view;
    return;
  }
  if (message.action === "openWorkspaceTab") {
    selectWorkspaceTab(message.tab);
    return;
  }
  if (message.action === "openSettings") {
    void openSettings();
    return;
  }
  if (message.action === "openCommandPalette") {
    openCommandPalette();
    return;
  }
  if (message.action === "reanalyze") {
    if (activeDataset.value && !loading.value) void applyOptions(true);
    return;
  }
  if (message.action === "reportPluginsChanged") {
    acceptReportPluginState(message);
    if (activeDataset.value) {
      if (loading.value) reportRefreshPending = true;
      else void analyzeDataset(activeDataset.value, normalizeOptions());
    }
    return;
  }
  if (message.action === "strategyPluginsChanged") {
    acceptStrategyPluginState(message);
    if (activeDataset.value) {
      if (loading.value) reportRefreshPending = true;
      else void analyzeDataset(activeDataset.value, normalizeOptions());
    }
    return;
  }
  if (message.action === "export") void exportAnalysis();
}

onMounted(async () => {
  window.addEventListener("keydown", handleWorkspaceShortcut);
  unsubscribeMenu = window.randAiDesktop?.onMenuAction(handleMenuAction) ?? null;
  unsubscribeAnalysisProgress =
    window.randAiDesktop?.onAnalysisProgress(handleAnalysisProgress) ?? null;
  if (window.randAiDesktop) {
    try {
      const [reportState, strategyState, recentDatasetState] = await Promise.all([
        window.randAiDesktop.getReportPlugins(),
        window.randAiDesktop.getStrategyPlugins(),
        window.randAiDesktop.getRecentDatasets(),
      ]);
      acceptReportPluginState(reportState);
      acceptStrategyPluginState(strategyState);
      recentDatasets.value = recentDatasetState;
    } catch (error) {
      errorMessage.value = error instanceof Error ? error.message : String(error);
    }
  }
});

onBeforeUnmount(() => {
  window.removeEventListener("keydown", handleWorkspaceShortcut);
  if (progressTimer !== null) clearInterval(progressTimer);
  unsubscribeMenu?.();
  unsubscribeAnalysisProgress?.();
});
</script>

<template>
  <SidebarProvider v-model:open="sidebarOpen" class="app-shell">
    <AppSidebar :has-dataset="Boolean(analysis)" :tabs="enabledWorkspaceTabs" :views="enabledViews"
      :active-workspace="activeWorkspaceTab" :active-view="activeView" :loading="loading"
      :stale="analysisStale" :dataset-name="analysis?.dataset.name"
      @workspace="selectWorkspaceTab" @view="activeView = $event; selectWorkspaceTab('statistics')"
      @open-dataset="chooseDataset" />
    <div class="app-main">
    <header class="app-toolbar">
      <SidebarTrigger aria-label="Toggle navigation sidebar" />
      <div class="workspace-heading">
        <span class="eyebrow">{{ analysis ? 'Workspace' : 'Welcome' }}</span>
        <strong>{{ analysis ? activeWorkspaceLabel : 'Rand AI' }}</strong>
      </div>
      <div v-show="activeWorkspaceTab === 'predictions'" id="prediction-toolbar-navigation" class="prediction-toolbar-navigation-slot"></div>
      <div class="header-actions">
        <Button variant="outline" size="sm" aria-label="Open command palette" @click="openCommandPalette"><Search class="size-4" /><span>Commands</span><kbd>Ctrl K</kbd></Button>
        <NativeSelect :model-value="appearanceMode" aria-label="Appearance theme" :disabled="appearanceOpen || savingAppearance || savingTheme" @update:model-value="changeTheme">
          <option value="light">Light</option><option value="dark">Dark</option><option value="custom">Custom</option>
        </NativeSelect>
        <Button variant="ghost" size="icon-sm" :disabled="loading" aria-label="Open application settings" @click="openSettings"><Settings class="size-4" /></Button>
      </div>
    </header>

    <div
      v-if="analysis"
      v-show="activeWorkspaceTab === 'statistics'"
      class="dashboard-layout"
    >
      <Collapsible v-model:open="filtersOpen" class="control-panel">
        <CollapsibleTrigger as-child>
          <Button variant="ghost" class="filter-toggle"><SlidersHorizontal class="size-4" /><span>Analysis controls</span><ChevronDown class="size-4" :class="{ 'rotate-180': filtersOpen }" /></Button>
        </CollapsibleTrigger>
        <CollapsibleContent class="analysis-filter-fields">
        <label v-if="isReportEnabled('numbers')" class="field-group">
          <span>Trend bins</span>
          <UiInput
            v-model.number="options.trendBins"
            :max="Math.min(500, analysis.dataset.drawCount)"
            min="1"
            type="number" />
        </label>
        <label v-if="isReportEnabled('relationships')" class="field-group">
          <span>Correlation method</span>
          <UiSelect v-model="options.correlationMethod">
            <option value="pearson">Pearson</option>
            <option value="spearman">Spearman</option>
          </UiSelect>
        </label>
        <fieldset v-if="isReportEnabled('numbers')" class="number-filter">
          <legend>Trend numbers</legend>
          <div>
            <label v-for="number in 49" :key="number">
              <input v-model="options.selectedNumbers" :value="number" type="checkbox">
              <span>{{ number }}</span>
            </label>
          </div>
        </fieldset>
        <UiButton variant="domain" class="button primary apply-button" :disabled="loading" type="button" @click="applyOptions()">
          Apply controls
        </UiButton>
        <dl class="dataset-facts">
          <div><dt>Dataset</dt><dd :title="analysis.dataset.path">{{ analysis.dataset.name }}</dd></div>
          <div><dt>Draws</dt><dd>{{ analysis.dataset.drawCount.toLocaleString() }}</dd></div>
          <div><dt>Observations</dt><dd>{{ analysis.dataset.numberObservations.toLocaleString() }}</dd></div>
          <div><dt>Sample</dt><dd>{{ analysis.dataset.sampleSize.toLocaleString() }}</dd></div>
        </dl>
        </CollapsibleContent>
      </Collapsible>

      <main class="workspace">
        <OverviewView
          v-if="activeView === 'overview' && analysis.options.enabledReports.includes('overview')"
          :analysis="analysis"
          :figures="figures"
        />
        <NumbersView
          v-else-if="activeView === 'numbers' && analysis.options.enabledReports.includes('numbers')"
          :analysis="analysis"
          :figures="figures"
        />
        <SpacesView
          v-else-if="activeView === 'spaces' && analysis.options.enabledReports.includes('spaces')"
          :analysis="analysis"
          :figures="figures"
        />
        <SpaceGroupsView
          v-else-if="activeView === 'space-groups' && analysis.options.enabledReports.includes('space-groups')"
          :analysis="analysis"
          :figures="figures"
        />
        <RelationshipsView
          v-else-if="activeView === 'relationships' && analysis.options.enabledReports.includes('relationships')"
          :analysis="analysis"
          :figures="figures"
        />
        <RandomnessView
          v-else-if="activeView === 'randomness' && analysis.options.enabledReports.includes('randomness')"
          :analysis="analysis"
          :figures="figures"
        />
        <NonlinearDynamicsView
          v-else-if="activeView === 'nonlinear-dynamics' && analysis.options.enabledReports.includes('nonlinear-dynamics')"
          :analysis="analysis"
        />
        <FirstNumberDirectionView
          v-else-if="activeView === 'first-number-direction' && analysis.options.enabledReports.includes('first-number-direction')"
          :analysis="analysis"
        />
        <AutocorrelationView
          v-else-if="activeView === 'autocorrelation' && analysis.options.enabledReports.includes('autocorrelation')"
          :analysis="analysis"
        />
        <CoOccurrenceView
          v-else-if="activeView === 'co-occurrence' && analysis.options.enabledReports.includes('co-occurrence')"
          :analysis="analysis"
        />
        <PredictionAuditView
          v-else-if="activeView === 'prediction-audit' && analysis.options.enabledReports.includes('prediction-audit')"
          :analysis="analysis"
        />
        <LatestDrawComparisonView
          v-else-if="activeView === 'draw-comparison' && analysis.options.enabledReports.includes('draw-comparison')"
          :analysis="analysis"
        />
        <StrategyEffectivenessView
          v-else-if="activeView === 'strategy-effectiveness' && analysis.options.enabledReports.includes('strategy-effectiveness')"
          :analysis="analysis"
        />
        <StrategyHitStatisticsView
          v-else-if="activeView === 'strategy-hit-statistics' && analysis.options.enabledReports.includes('strategy-hit-statistics')"
          :analysis="analysis"
        />
        <GapsView
          v-else-if="activeView === 'gaps' && analysis.options.enabledReports.includes('gaps')"
          :table="analysis.tables.freshness_gap_distribution"
          :figures="figures"
        />
        <ExportView
          v-else
          :analysis="analysis"
          :export-message="exportMessage"
          :exporting="exporting"
          @export="exportAnalysis"
        />
      </main>
    </div>

    <main
      v-if="analysis && visitedWorkspaceTabs.has('last-seen')"
      v-show="activeWorkspaceTab === 'last-seen'"
      class="workspace-tab-panel last-seen-dialog-shell embedded-workspace-panel"
      role="region"
      aria-label="Last seen"
    >
      <LastSeenHighlightView
        :history="analysis.history"
        :draw-count="lastSeenDrawCount"
        :reference-draw-offset="lastSeenReferenceOffset"
      />
    </main>

    <main
      v-if="analysis && visitedWorkspaceTabs.has('circle')"
      v-show="activeWorkspaceTab === 'circle'"
      class="workspace-tab-panel embedded-workspace-panel"
      role="region" aria-label="Circle">
      <CircleNumberSelectorView :history="analysis.history" :target-draw-number="latestTargetDrawNumber" />
    </main>

    <main
      v-if="analysis && visitedWorkspaceTabs.has('last-seen-gap')"
      v-show="activeWorkspaceTab === 'last-seen-gap'"
      class="workspace-tab-panel last-seen-dialog-shell embedded-workspace-panel"
      role="region"
      aria-label="Last seen gaps"
    >
      <LastSeenGapHighlightView
        :history="analysis.history"
        :draw-count="lastSeenDrawCount"
        :reference-draw-offset="lastSeenReferenceOffset"
      />
    </main>

    <main
      v-if="analysis && visitedWorkspaceTabs.has('last-seen-space')"
      v-show="activeWorkspaceTab === 'last-seen-space'"
      class="workspace-tab-panel last-seen-dialog-shell embedded-workspace-panel"
      role="region"
      aria-label="Last seen spaces"
    >
      <LastSeenSpaceHighlightView
        :history="analysis.history"
        :draw-count="lastSeenDrawCount"
        :reference-draw-offset="lastSeenReferenceOffset"
      />
    </main>

    <main
      v-if="analysis && visitedWorkspaceTabs.has('predictions')"
      v-show="activeWorkspaceTab === 'predictions'"
      class="workspace-tab-panel combined-prediction-dialog-shell embedded-workspace-panel"
      role="region"
      aria-label="Predictions"
    >
      <CombinedPredictionGridView
        :prediction-suites="analysis.predictionSuites"
        :efficacy-history="analysis.strategyEfficacyHistory"
        :strategy-plugins="strategyPlugins"
        :enabled-strategy-ids="enabledStrategyIds"
        :strategy-selection-busy="updatingStrategySelection || loading"
        embedded
        @apply-strategies="applyPredictionStrategySelection"
      />
    </main>

    <section
      v-if="analysis && visitedWorkspaceTabs.has('draw-portfolio')"
      v-show="activeWorkspaceTab === 'draw-portfolio'"
      class="workspace-tab-panel embedded-workspace-panel"
      role="region"
      aria-label="Draw Portfolio"
    >
      <DrawPortfolioView
        :dataset-id="analysis.dataset.path"
        :prediction-suites="analysis.predictionSuites"
        :relationship-edges="analysis.possibleDraw.relationshipEdges"
        :border-space="analysis.options.borderSpace"
        :target-group-count="analysis.options.targetGroupCount"
        :space-group-analysis="analysis.spaceGroups"
      />
    </section>

    <section
      v-if="combinedPredictionData && visitedWorkspaceTabs.has('possible-draw')"
      v-show="activeWorkspaceTab === 'possible-draw'"
      class="workspace-tab-panel embedded-workspace-panel"
      role="region"
      aria-label="Possible Draw"
    >
      <PossibleDrawDialogApp
        :dialog-data="combinedPredictionData"
        embedded
      />
    </section>

    <section
      v-if="analysis && visitedWorkspaceTabs.has('draw-history')"
      v-show="activeWorkspaceTab === 'draw-history'"
      class="workspace-tab-panel embedded-workspace-panel"
      role="region"
      aria-label="Draw History"
    >
      <DrawEditorDialogApp
        :key="analysis.dataset.path"
        embedded
        :audit-history="analysis.predictionAuditHistory"
        :efficacy-history="analysis.strategyEfficacyHistory"
        :enabled-strategies="analysis.options.enabledStrategies"
        :analysis-stale="analysisStale"
        @saved="handleDrawHistorySaved"
      />
    </section>

    <main v-if="!analysis" class="welcome-screen">
      <UiCard as="section" class="welcome-card">
        <p class="eyebrow">Rand AI · Draw intelligence</p>
        <h1>Your draw history,
          a clearer perspective.</h1>
        <p>
          Open a Draws YAML file to generate its managed pickle and start the
          analysis automatically. You can also open an existing trusted pickle.
        </p>
        <UiButton variant="domain" class="button primary large" type="button" @click="chooseDataset">
          Open YAML or trusted pickle
        </UiButton>
        <small>YAML imports start immediately. Existing pickle files require a trust confirmation.</small>
      </UiCard>
      <div class="welcome-sidebar">
        <UiCard as="section" class="welcome-recents" aria-label="Recent dataset files">
          <header>
            <div>
              <p class="eyebrow">Open again</p>
              <h2>Recent files</h2>
            </div>
            <span>{{ recentDatasets.length }}/10</span>
          </header>
          <ul v-if="recentDatasets.length > 0">
            <li v-for="dataset in recentDatasets" :key="dataset.path">
              <UiButton variant="domain"
                type="button"
                :disabled="loading"
                :title="dataset.path"
                @click="chooseRecentDataset(dataset)"
              >
                <span>
                  <strong>{{ dataset.name }}</strong>
                  <small>{{ dataset.path }}</small>
                </span>
                <b>{{ recentDatasetKind(dataset) }}</b>
              </UiButton>
            </li>
          </ul>
          <p v-else>
            YAML and trusted pickle files you open will appear here.
          </p>
        </UiCard>
        <section class="welcome-features">
          <article><strong>21</strong><span>Interactive statistics charts</span></article>
          <article><strong>49</strong><span>Number-level frequency positions</span></article>
          <article><strong>250</strong><span>Draws in the last-seen workspace</span></article>
        </section>
      </div>
    </main>

    <Alert v-if="errorMessage" variant="destructive" class="error-banner">
      <AlertTitle>Something went wrong</AlertTitle>
      <AlertDescription>{{ errorMessage }}</AlertDescription>
      <UiButton variant="domain" type="button" @click="errorMessage = ''">Dismiss</UiButton>
    </Alert>

    <div v-if="loading" class="loading-backdrop">
      <div class="loading-card">
        <div class="loading-card-heading">
          <span class="spinner" />
          <div>
            <strong>Loading {{ loadingDataset?.name ?? "dataset" }}</strong>
            <span>{{ loadingProgress }}%</span>
          </div>
        </div>
        <Progress :model-value="loadingProgress" aria-label="Dataset analysis progress" />
        <p>{{ loadingExplanation }}</p>
      </div>
    </div>

    <TrustDialog
      v-if="pendingDataset"
      :dataset="pendingDataset"
      @cancel="pendingDataset = null"
      @confirm="confirmTrust"
    />

    <SettingsDialog
      v-if="settingsOpen"
      :plugins="strategyPlugins"
      :enabled-strategy-ids="enabledStrategyIds"
      :last-seen-draw-count="lastSeenDrawCount"
      :max-last-seen-draw-count="maxLastSeenDrawCount"
      :border-space="options.borderSpace"
      :target-group-count="options.targetGroupCount"
      :saving="savingSettings"
      @cancel="settingsOpen = false"
      @appearance="openAppearance"
      @save="saveSettings"
    />

    <AppearanceDialog
      v-if="appearanceOpen && appearanceStartingTemplate"
      :active-template="appearanceStartingTemplate"
      :saving="savingAppearance"
      :external-error="appearanceError"
      @cancel="cancelAppearance"
      @preview="previewColorTemplate"
      @apply="applyAppearance"
    />

    <CommandPalette
      v-if="commandPaletteOpen"
      :commands="applicationCommands"
      :has-dataset="Boolean(analysis)"
      @cancel="closeCommandPalette"
      @execute="executeAppCommand"
    />

    <CommandResultOverlay
      v-if="commandResultState"
      :state="commandResultState"
      @close="closeCommandResult"
    />

    <footer class="status-bar">
      <span :class="{ ready: Boolean(analysis) && !loading }">{{ statusMessage }}</span>
      <span>Dataset: {{ loadingDataset?.name ?? analysis?.dataset.name ?? activeDataset?.name ?? "none" }}</span>
      <span>Draws: {{ analysis?.dataset.drawCount.toLocaleString() ?? "—" }}</span>
      <span>View: {{ analysis ? activeWorkspaceLabel : "Welcome" }}</span>
      <span>Rand AI</span>
    </footer>
    </div>
  </SidebarProvider>
</template>

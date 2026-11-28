<script setup lang="ts">
import { Card as UiCard } from "@/components/ui/card";
import DataTable from "../components/DataTable.vue";
import PlotlyChart from "../components/PlotlyChart.vue";
import type { AnalysisPayload, FigureSpec } from "../types";

defineProps<{
  analysis: AnalysisPayload;
  figures: Record<string, FigureSpec>;
}>();
</script>

<template>
  <section class="workspace-view">
    <header class="view-header">
      <div><p class="eyebrow">Number analysis</p><h2>Positions and relationships</h2></div>
      <p>Historical positions, pair co-occurrence, and trends. Predictive usefulness requires a separate comparison of future number hits.</p>
    </header>
    <div class="chart-grid">
      <UiCard as="article" class="chart-card"><PlotlyChart :figure="figures.position_frequencies" /></UiCard>
      <UiCard as="article" class="chart-card"><PlotlyChart :figure="figures.pair_cooccurrence" /></UiCard>
    </div>
    <UiCard as="article" class="chart-card wide"><PlotlyChart :figure="figures.number_trends" /></UiCard>
    <details class="table-card">
      <summary>Descriptive statistics</summary>
      <DataTable :table="analysis.tables.number_descriptive" :searchable="false" />
    </details>
  </section>
</template>

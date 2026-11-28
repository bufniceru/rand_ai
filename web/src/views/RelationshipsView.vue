<script setup lang="ts">
import { Card as UiCard } from "@/components/ui/card";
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
      <div><p class="eyebrow">Relationships</p><h2>Correlation matrices</h2></div>
      <p>
        {{ analysis.options.correlationMethod === "spearman"
          ? `Spearman uses a deterministic sample of ${analysis.dataset.sampleSize.toLocaleString()} draws.`
          : "Pearson uses the complete dataset." }}
      </p>
    </header>
    <UiCard as="article" class="chart-card wide"><PlotlyChart :figure="figures.number_correlations" /></UiCard>
    <div class="chart-grid">
      <UiCard as="article" class="chart-card"><PlotlyChart :figure="figures.space_correlations" /></UiCard>
      <UiCard as="article" class="chart-card"><PlotlyChart :figure="figures.number_space_correlations" /></UiCard>
    </div>
  </section>
</template>

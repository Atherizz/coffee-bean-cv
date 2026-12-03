<script lang="ts">
  import type { BenchmarkModel } from '../lib/types';

  interface Props {
    models: BenchmarkModel[];
    selectedVariantKey?: string;
    onSelectModel?: (model: BenchmarkModel) => void;
  }

  let { models, selectedVariantKey, onSelectModel }: Props = $props();

  type MetricKey = 'test_accuracy' | 'macro_f1' | 'roc_auc';
  let metric = $state<MetricKey>('test_accuracy');

  const metricLabel = $derived(
    metric === 'test_accuracy'
      ? 'Test Accuracy'
      : metric === 'macro_f1'
        ? 'Macro-F1'
        : 'ROC-AUC',
  );

  // Group models by algorithm name so All Features & PCA sit side by side
  const grouped = $derived.by(() => {
    const names = Array.from(new Set(models.map((m) => m.name)));
    return names.map((name) => {
      const allFeat = models.find((m) => m.name === name && !m.uses_pca) ?? null;
      const pcaFeat = models.find((m) => m.name === name && m.uses_pca) ?? null;
      return { name, allFeat, pcaFeat };
    });
  });

  const bestModel = $derived.by(() => {
    if (models.length === 0) return null;
    return [...models].sort((a, b) => b[metric] - a[metric])[0];
  });

  const chartHeight = 195;
  const paddingTop = 20;
  const paddingBottom = 28;
  const plotHeight = chartHeight - paddingTop - paddingBottom;
  const yTicks = [0.7, 0.8, 0.9, 1.0];
  const minVal = 0.7;

  function toY(value: number): number {
    const clamped = Math.max(minVal, Math.min(1.0, value));
    const ratio = (clamped - minVal) / (1.0 - minVal);
    return paddingTop + plotHeight * (1 - ratio);
  }

  function barHeight(value: number): number {
    return paddingTop + plotHeight - toY(value);
  }

  function modelKey(m: BenchmarkModel): string {
    return `${m.name}::${m.variant}`;
  }
</script>

<section aria-labelledby="model-cmp-heading" class="flex flex-col gap-4 rounded-[8px] border border-border bg-sheet p-5">
  <div class="flex flex-wrap items-start justify-between gap-3">
    <div class="prose-measure">
      <h2 id="model-cmp-heading" class="text-base font-semibold text-ink">
        Perbandingan 4 Model Klasik: All Features vs PCA
      </h2>
      {#if bestModel}
        <p class="mt-0.5 text-sm text-muted">
          <strong>{bestModel.name} ({bestModel.variant})</strong> memimpin pada metrik {metricLabel} dengan skor
          <span class="font-medium tabular-nums text-ink">
            {(bestModel[metric] * 100).toFixed(1)}%
          </span>
          menggunakan <span class="tabular-nums">{bestModel.n_features}</span> dimensi fitur.
        </p>
      {/if}
    </div>

    <div
      role="tablist"
      aria-label="Metrik evaluasi benchmark"
      class="inline-flex rounded-[6px] border border-border bg-raised p-0.5"
    >
      {#each [
        { id: 'test_accuracy', label: 'Test Acc' },
        { id: 'macro_f1', label: 'Macro-F1' },
        { id: 'roc_auc', label: 'ROC-AUC' },
      ] as tab (tab.id)}
        {@const active = metric === tab.id}
        <button
          type="button"
          role="tab"
          aria-selected={active}
          onclick={() => (metric = tab.id as MetricKey)}
          class="min-h-[44px] md:min-h-[32px] rounded-[4px] px-2.5 text-xs font-medium transition-colors {active
            ? 'bg-sheet text-ink border border-border'
            : 'text-muted hover:text-ink border border-transparent'}"
        >
          {tab.label}
        </button>
      {/each}
    </div>
  </div>

  <!-- Legend -->
  <div class="flex flex-wrap items-center gap-5 text-xs text-muted">
    <div class="flex items-center gap-2">
      <span class="inline-block h-2.5 w-2.5 rounded-[2px] bg-roast" aria-hidden="true"></span>
      <span>All Features (49 fitur)</span>
    </div>
    <div class="flex items-center gap-2">
      <span class="inline-block h-2.5 w-2.5 rounded-[2px] bg-[#C5B19D]" aria-hidden="true"></span>
      <span>Reduksi PCA</span>
    </div>
    <span class="text-[11px]">Skala sumbu Y dimulai dari 70% · Klik batang untuk detail Confusion Matrix</span>
  </div>

  <!-- SVG Grouped Bar Chart -->
  <div class="w-full overflow-x-auto">
    <svg
      viewBox="0 0 920 {chartHeight}"
      class="h-auto max-h-[240px] min-w-[540px] w-full"
      role="img"
      aria-label={`Grafik perbandingan ${metricLabel} antara All Features dan PCA untuk 4 model ML`}
    >
      <!-- Hairline horizontal gridlines -->
      {#each yTicks as tick (tick)}
        {@const y = toY(tick)}
        <line x1="48" x2="900" y1={y} y2={y} stroke="#EFE8DF" stroke-width="1" />
        <text
          x="40"
          y={y + 4}
          text-anchor="end"
          fill="#5E554D"
          font-family="IBM Plex Sans, sans-serif"
          font-size="12"
        >
          {Math.round(tick * 100)}%
        </text>
      {/each}

      <!-- Model Groups -->
      {#each grouped as grp, idx (grp.name)}
        {@const groupCenter = 160 + idx * 212}
        {@const barW = 48}
        {@const gap = 10}

        {#if grp.allFeat}
          {@const val = grp.allFeat[metric]}
          {@const y = toY(val)}
          {@const h = barHeight(val)}
          {@const x = groupCenter - barW - gap / 2}
          {@const isSelected = selectedVariantKey === modelKey(grp.allFeat)}
          <g
            role="button"
            tabindex="0"
            aria-label={`${grp.name} All Features: ${(val * 100).toFixed(1)}%`}
            onclick={() => grp.allFeat && onSelectModel?.(grp.allFeat)}
            onkeydown={(e) => {
              if ((e.key === 'Enter' || e.key === ' ') && grp.allFeat) {
                e.preventDefault();
                onSelectModel?.(grp.allFeat);
              }
            }}
            class="cursor-pointer focus:outline-none"
          >
            <rect
              {x}
              {y}
              width={barW}
              height={Math.max(4, h)}
              rx="4"
              fill="#7A4420"
              stroke={isSelected ? '#221C18' : 'none'}
              stroke-width={isSelected ? '2' : '0'}
            />
            <text
              x={x + barW / 2}
              y={y - 6}
              text-anchor="middle"
              fill="#221C18"
              font-family="IBM Plex Sans, sans-serif"
              font-size="12"
              font-weight="600"
            >
              {(val * 100).toFixed(1)}
            </text>
          </g>
        {/if}

        {#if grp.pcaFeat}
          {@const val = grp.pcaFeat[metric]}
          {@const y = toY(val)}
          {@const h = barHeight(val)}
          {@const x = groupCenter + gap / 2}
          {@const isSelected = selectedVariantKey === modelKey(grp.pcaFeat)}
          <g
            role="button"
            tabindex="0"
            aria-label={`${grp.name} PCA: ${(val * 100).toFixed(1)}%`}
            onclick={() => grp.pcaFeat && onSelectModel?.(grp.pcaFeat)}
            onkeydown={(e) => {
              if ((e.key === 'Enter' || e.key === ' ') && grp.pcaFeat) {
                e.preventDefault();
                onSelectModel?.(grp.pcaFeat);
              }
            }}
            class="cursor-pointer focus:outline-none"
          >
            <rect
              {x}
              {y}
              width={barW}
              height={Math.max(4, h)}
              rx="4"
              fill="#C5B19D"
              stroke={isSelected ? '#221C18' : 'none'}
              stroke-width={isSelected ? '2' : '0'}
            />
            <text
              x={x + barW / 2}
              y={y - 6}
              text-anchor="middle"
              fill="#5E554D"
              font-family="IBM Plex Sans, sans-serif"
              font-size="12"
              font-weight="500"
            >
              {(val * 100).toFixed(1)}
            </text>
          </g>
        {/if}

        <text
          x={groupCenter}
          y={chartHeight - 6}
          text-anchor="middle"
          fill="#221C18"
          font-family="IBM Plex Sans, sans-serif"
          font-size="13"
          font-weight="500"
        >
          {grp.name}
        </text>
      {/each}
    </svg>
  </div>
</section>

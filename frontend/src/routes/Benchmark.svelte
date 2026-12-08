<script lang="ts">
  import { onMount } from 'svelte';
  import ConfusionMatrix from '../components/ConfusionMatrix.svelte';
  import Icon from '../components/Icon.svelte';
  import MdiChart from '../components/MdiChart.svelte';
  import ModelComparisonChart from '../components/ModelComparisonChart.svelte';
  import { fetchBenchmark } from '../lib/api';
  import type { BenchmarkModel, BenchmarkReport } from '../lib/types';

  let report = $state<BenchmarkReport | null>(null);
  let loading = $state(true);
  let errorMsg = $state<string | null>(null);
  let selectedModel = $state<BenchmarkModel | null>(null);

  type SortCol = 'name' | 'n_features' | 'cv_accuracy' | 'val_accuracy' | 'test_accuracy' | 'macro_f1' | 'roc_auc';
  let sortBy = $state<SortCol>('test_accuracy');
  let sortDir = $state<'asc' | 'desc'>('desc');

  async function loadBenchmark() {
    loading = true;
    errorMsg = null;
    try {
      const data = await fetchBenchmark();
      report = data;
      const winnerMatch =
        data.models.find(
          (m) => `${m.name} + ${m.variant}` === data.winner.name ||
            (m.name.includes('SVM') && m.uses_pca === data.winner.uses_pca),
        ) ?? data.models[0];
      selectedModel = winnerMatch ?? null;
    } catch (err) {
      errorMsg = err instanceof Error ? err.message : 'Gagal memuat laporan benchmark.';
    } finally {
      loading = false;
    }
  }

  onMount(() => {
    loadBenchmark();
  });

  function toggleSort(col: SortCol) {
    if (sortBy === col) {
      sortDir = sortDir === 'asc' ? 'desc' : 'asc';
    } else {
      sortBy = col;
      sortDir = col === 'name' ? 'asc' : 'desc';
    }
  }

  const sortedModels = $derived.by(() => {
    if (!report) return [];
    const copy = [...report.models];
    const factor = sortDir === 'asc' ? 1 : -1;
    return copy.sort((a, b) => {
      if (sortBy === 'name') {
        return factor * `${a.name} ${a.variant}`.localeCompare(`${b.name} ${b.variant}`);
      }
      return factor * (Number(a[sortBy]) - Number(b[sortBy]));
    });
  });

  const selectedKey = $derived(
    selectedModel ? `${selectedModel.name}::${selectedModel.variant}` : undefined,
  );
</script>

<div class="flex flex-col gap-6">
  <header class="flex flex-wrap items-end justify-between gap-3 border-b border-rule pb-4">
    <div class="prose-measure">
      <h1 class="text-xl font-semibold tracking-tight text-ink sm:text-[22px]">
        Benchmark Klasifikasi Non-Neural Network
      </h1>
      <p class="mt-1 text-sm text-muted">
        Evaluasi 4 algoritma klasik (<span class="font-medium text-ink">SVM RBF, Random Forest, KNN, LDA</span>) pada skenario All Features vs PCA, Uji Ablasi, dan MDI Feature Importance.
      </p>
    </div>

    <button
      type="button"
      onclick={loadBenchmark}
      class="inline-flex min-h-[44px] md:min-h-[36px] items-center gap-1.5 rounded-[6px] border border-border bg-raised px-3 text-xs font-medium text-ink transition-colors hover:border-control hover:bg-hover-pill"
    >
      <Icon name="refresh-cw" size={16} />
      <span>Muat Ulang</span>
    </button>
  </header>

  {#if loading}
    <div class="grid grid-cols-2 gap-4 sm:grid-cols-4">
      {#each [1, 2, 3, 4] as idx (idx)}
        <div class="h-20 rounded-[8px] skeleton-shimmer"></div>
      {/each}
    </div>
    <div class="h-72 rounded-[8px] skeleton-shimmer"></div>
  {:else if errorMsg}
    <div class="flex flex-col items-start gap-3 rounded-[8px] border border-defect/30 bg-defect-bg p-4 text-xs text-defect-ink">
      <div class="flex items-center gap-2 font-semibold">
        <Icon name="alert-circle" size={20} />
        <span>Gagal memuat benchmark_report.json</span>
      </div>
      <p>{errorMsg}</p>
      <button
        type="button"
        onclick={loadBenchmark}
        class="inline-flex min-h-[40px] items-center gap-1.5 rounded-[6px] border border-defect/40 bg-sheet px-3 font-medium text-ink"
      >
        <Icon name="refresh-cw" size={16} />
        <span>Coba Lagi</span>
      </button>
    </div>
  {:else if report}
    <!-- Banner status Mock vs Real Model -->
    {#if report.source === 'local-preview' || report.is_mock}
      <div
        role="status"
        class="flex flex-wrap items-center justify-between gap-3 rounded-[8px] border border-peaberry/45 bg-peaberry-bg px-4 py-3 text-xs text-peaberry-ink"
      >
        <div class="flex items-center gap-2.5">
          <Icon name="alert-triangle" size={20} />
          <div>
            <span class="font-semibold">
              {report.source === 'local-preview'
                ? 'Mode Preview Lokal (Backend FastAPI belum aktif)'
                : 'Mock Artifacts Aktif (is_mock: true)'}
            </span>
            <p class="mt-0.5 opacity-90">
              {report.source === 'local-preview'
                ? 'Menampilkan laporan benchmark simulasi sesuai kontrak benchmark_report.json. Data otomatis beralih saat FastAPI berjalan.'
                : report.note ??
                  'Metrik belum diukur. Jalankan ml/train.py untuk menghasilkan ml/artifacts/benchmark_report.json.'}
            </p>
          </div>
        </div>
      </div>
    {:else}
      <div
        role="status"
        class="flex items-center gap-2.5 rounded-[8px] border border-premium/40 bg-premium-bg px-4 py-3 text-xs text-premium-ink"
      >
        <Icon name="circle-check" size={20} />
        <span>
          <strong>Model Terlatih Asli (is_mock: false)</strong>: Metrik berasal langsung dari evaluasi dataset {report.dataset_summary.name}.
        </span>
      </div>
    {/if}

    <!-- KPI Strip (flat pitch, no boxes around each metric per framed-sheet analytics pattern) -->
    <section
      aria-label="Ringkasan pemenang dan dataset"
      class="grid grid-cols-2 gap-6 border-b border-rule pb-5 lg:grid-cols-4"
    >
      <div>
        <div class="flex items-center gap-1.5 text-xs text-muted">
          <Icon name="award" size={16} class="text-roast" />
          <span>Model Pemenang</span>
        </div>
        <div class="mt-1 text-lg font-semibold text-ink">
          {report.winner.name}
        </div>
        <div class="text-xs text-muted">
          {report.winner.uses_pca ? 'Dengan reduksi PCA' : 'Full 49 fitur tanpa PCA'}
        </div>
      </div>

      <div>
        <div class="text-xs text-muted">Test Accuracy</div>
        <div class="mt-1 text-[28px] font-normal leading-tight tabular-nums text-ink">
          {(report.winner.test_accuracy * 100).toFixed(1)}%
        </div>
        <div class="text-xs text-muted">Set uji independen</div>
      </div>

      <div>
        <div class="text-xs text-muted">Macro-F1</div>
        <div class="mt-1 text-[28px] font-normal leading-tight tabular-nums text-ink">
          {report.winner.macro_f1.toFixed(3)}
        </div>
        <div class="text-xs text-muted">Seimbang 3 kelas</div>
      </div>

      <div>
        <div class="text-xs text-muted">Total Dataset ({report.dataset_summary.name})</div>
        <div class="mt-1 text-[28px] font-normal leading-tight tabular-nums text-ink">
          {report.dataset_summary.total_samples.toLocaleString('en-US')}
        </div>
        <div class="text-xs tabular-nums text-muted">
          Train {report.dataset_summary.split.train} · Val {report.dataset_summary.split.val} · Test {report.dataset_summary.split.test}
        </div>
      </div>
    </section>

    <!-- Grouped Bar Chart -->
    <ModelComparisonChart
      models={report.models}
      selectedVariantKey={selectedKey}
      onSelectModel={(m) => (selectedModel = m)}
    />

    <!-- Confusion Matrix -->
    {#if selectedModel}
      <ConfusionMatrix
        models={report.models}
        {selectedModel}
        onSelectModel={(m) => (selectedModel = m)}
      />
    {/if}

    <!-- MDI & Uji Ablasi -->
    <MdiChart mdiFeatures={report.mdi_feature_importance} ablation={report.ablation} />

    <!-- Tabel Ringkasan Seluruh Varian Model (Sortable Table Pattern) -->
    <section aria-labelledby="all-models-table-heading" class="flex flex-col gap-3">
      <div>
        <h2 id="all-models-table-heading" class="text-base font-semibold text-ink">
          Matriks Lengkap Seluruh Skenario Evaluasi
        </h2>
        <p class="text-xs text-muted">
          Klik kolom untuk mengurutkan atau klik baris untuk membuka Confusion Matrix model tersebut.
        </p>
      </div>

      <div
        role="region"
        aria-labelledby="all-models-table-heading"
        class="overflow-x-auto border-y border-border bg-sheet"
      >
        <table class="min-w-[740px] w-full border-collapse text-left text-[13px]">
          <caption class="sr-only">Perbandingan metrik seluruh model benchmark</caption>
          <thead class="bg-raised text-xs font-medium text-muted">
            <tr class="border-b border-border">
              <th scope="col" aria-sort={sortBy === 'name' ? (sortDir === 'asc' ? 'ascending' : 'descending') : undefined}>
                <button
                  type="button"
                  title="Urutkan berdasarkan nama model"
                  onclick={() => toggleSort('name')}
                  class="flex min-h-[40px] w-full items-center gap-1 px-3 py-2 text-left font-medium hover:text-ink"
                >
                  <span>Model &amp; Varian</span>
                  <Icon
                    name={sortBy === 'name' ? (sortDir === 'asc' ? 'arrow-up' : 'arrow-down') : 'arrow-up-down'}
                    size={16}
                  />
                </button>
              </th>
              <th scope="col" aria-sort={sortBy === 'n_features' ? (sortDir === 'asc' ? 'ascending' : 'descending') : undefined}>
                <button
                  type="button"
                  title="Urutkan berdasarkan jumlah fitur"
                  onclick={() => toggleSort('n_features')}
                  class="flex min-h-[40px] w-full items-center justify-end gap-1 px-3 py-2 font-medium hover:text-ink"
                >
                  <span>Fitur</span>
                  <Icon
                    name={sortBy === 'n_features' ? (sortDir === 'asc' ? 'arrow-up' : 'arrow-down') : 'arrow-up-down'}
                    size={16}
                  />
                </button>
              </th>
              <th scope="col" aria-sort={sortBy === 'cv_accuracy' ? (sortDir === 'asc' ? 'ascending' : 'descending') : undefined}>
                <button
                  type="button"
                  title="Urutkan berdasarkan CV Accuracy"
                  onclick={() => toggleSort('cv_accuracy')}
                  class="flex min-h-[40px] w-full items-center justify-end gap-1 px-3 py-2 font-medium hover:text-ink"
                >
                  <span>CV Acc</span>
                  <Icon
                    name={sortBy === 'cv_accuracy' ? (sortDir === 'asc' ? 'arrow-up' : 'arrow-down') : 'arrow-up-down'}
                    size={16}
                  />
                </button>
              </th>
              <th scope="col" aria-sort={sortBy === 'val_accuracy' ? (sortDir === 'asc' ? 'ascending' : 'descending') : undefined}>
                <button
                  type="button"
                  title="Urutkan berdasarkan Validation Accuracy"
                  onclick={() => toggleSort('val_accuracy')}
                  class="flex min-h-[40px] w-full items-center justify-end gap-1 px-3 py-2 font-medium hover:text-ink"
                >
                  <span>Val Acc</span>
                  <Icon
                    name={sortBy === 'val_accuracy' ? (sortDir === 'asc' ? 'arrow-up' : 'arrow-down') : 'arrow-up-down'}
                    size={16}
                  />
                </button>
              </th>
              <th scope="col" aria-sort={sortBy === 'test_accuracy' ? (sortDir === 'asc' ? 'ascending' : 'descending') : undefined}>
                <button
                  type="button"
                  title="Urutkan berdasarkan Test Accuracy"
                  onclick={() => toggleSort('test_accuracy')}
                  class="flex min-h-[40px] w-full items-center justify-end gap-1 px-3 py-2 font-medium hover:text-ink"
                >
                  <span>Test Acc</span>
                  <Icon
                    name={sortBy === 'test_accuracy' ? (sortDir === 'asc' ? 'arrow-up' : 'arrow-down') : 'arrow-up-down'}
                    size={16}
                  />
                </button>
              </th>
              <th scope="col" aria-sort={sortBy === 'macro_f1' ? (sortDir === 'asc' ? 'ascending' : 'descending') : undefined}>
                <button
                  type="button"
                  title="Urutkan berdasarkan Macro-F1"
                  onclick={() => toggleSort('macro_f1')}
                  class="flex min-h-[40px] w-full items-center justify-end gap-1 px-3 py-2 font-medium hover:text-ink"
                >
                  <span>Macro-F1</span>
                  <Icon
                    name={sortBy === 'macro_f1' ? (sortDir === 'asc' ? 'arrow-up' : 'arrow-down') : 'arrow-up-down'}
                    size={16}
                  />
                </button>
              </th>
              <th scope="col" aria-sort={sortBy === 'roc_auc' ? (sortDir === 'asc' ? 'ascending' : 'descending') : undefined}>
                <button
                  type="button"
                  title="Urutkan berdasarkan ROC-AUC"
                  onclick={() => toggleSort('roc_auc')}
                  class="flex min-h-[40px] w-full items-center justify-end gap-1 px-3 py-2 font-medium hover:text-ink"
                >
                  <span>ROC-AUC</span>
                  <Icon
                    name={sortBy === 'roc_auc' ? (sortDir === 'asc' ? 'arrow-up' : 'arrow-down') : 'arrow-up-down'}
                    size={16}
                  />
                </button>
              </th>
            </tr>
          </thead>
          <tbody class="divide-y divide-rule">
            {#each sortedModels as m (`${m.name}::${m.variant}`)}
              {@const isRowSelected = selectedKey === `${m.name}::${m.variant}`}
              <tr
                onclick={() => (selectedModel = m)}
                class="cursor-pointer transition-colors {isRowSelected
                  ? 'bg-active-pill/55 font-medium'
                  : 'hover:bg-raised/65'}"
              >
                <td class="px-3 py-3 text-ink">
                  <span class="font-medium">{m.name}</span>
                  <span class="ml-2 rounded bg-raised px-1.5 py-0.5 text-xs text-muted">
                    {m.variant}
                  </span>
                </td>
                <td class="px-3 py-3 text-right tabular-nums text-muted">{m.n_features}</td>
                <td class="px-3 py-3 text-right tabular-nums text-ink">{(m.cv_accuracy * 100).toFixed(1)}%</td>
                <td class="px-3 py-3 text-right tabular-nums text-ink">{(m.val_accuracy * 100).toFixed(1)}%</td>
                <td class="px-3 py-3 text-right font-semibold tabular-nums text-ink">{(m.test_accuracy * 100).toFixed(1)}%</td>
                <td class="px-3 py-3 text-right tabular-nums text-ink">{m.macro_f1.toFixed(3)}</td>
                <td class="px-3 py-3 text-right tabular-nums text-ink">{m.roc_auc.toFixed(3)}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    </section>
  {/if}
</div>

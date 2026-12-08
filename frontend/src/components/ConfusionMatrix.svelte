<script lang="ts">
  import { CLASS_NAMES } from '../lib/featureMeta';
  import type { BenchmarkModel } from '../lib/types';

  interface Props {
    models: BenchmarkModel[];
    selectedModel: BenchmarkModel;
    onSelectModel: (model: BenchmarkModel) => void;
  }

  let { models, selectedModel, onSelectModel }: Props = $props();

  let activeCell = $state<{ r: number; c: number } | null>(null);

  const rowSums = $derived(
    selectedModel.confusion_matrix.map((row) => row.reduce((acc, v) => acc + v, 0)),
  );

  const maxOffDiag = $derived.by(() => {
    let max = 1;
    selectedModel.confusion_matrix.forEach((row, r) => {
      row.forEach((v, c) => {
        if (r !== c && v > max) max = v;
      });
    });
    return max;
  });

  const cellNote = $derived.by(() => {
    if (!activeCell) {
      return 'Arahkan kursor atau klik salah satu sel matriks untuk melihat diagnosis prediksi kelas.';
    }
    const { r, c } = activeCell;
    const count = selectedModel.confusion_matrix[r]?.[c] ?? 0;
    const totalRow = Math.max(1, rowSums[r] ?? 1);
    const pct = ((count / totalRow) * 100).toFixed(1);
    const actualName = CLASS_NAMES[r];
    const predName = CLASS_NAMES[c];

    if (r === c) {
      return `${count} dari ${totalRow} sampel ${actualName} (${pct}%) diprediksi tepat sebagai ${predName}.`;
    }
    return `${count} sampel aktual ${actualName} (${pct}%) keliru diklasifikasikan sebagai ${predName}.`;
  });

  function cellColors(r: number, c: number, value: number): string {
    const total = Math.max(1, rowSums[r] ?? 1);
    if (r === c) {
      const ratio = value / total;
      const bg = ratio >= 0.9 ? '#E0F5E8' : '#ECF8F1';
      return `background-color: ${bg}; color: #116431; border-color: #B7E8CA;`;
    }
    if (value === 0) {
      return 'background-color: #FCFBF8; color: #5E554D; border-color: #EFE8DF;';
    }
    const errRatio = value / maxOffDiag;
    const bg = errRatio > 0.5 ? '#FDEAEA' : '#FEF4DC';
    const ink = errRatio > 0.5 ? '#991B1B' : '#92400E';
    return `background-color: ${bg}; color: ${ink}; border-color: #E6DDD2;`;
  }
</script>

<section aria-labelledby="cm-heading" class="flex flex-col gap-4 rounded-[8px] border border-border bg-sheet p-5">
  <div class="flex flex-wrap items-start justify-between gap-3">
    <div>
      <h2 id="cm-heading" class="text-base font-semibold text-ink">
        Confusion Matrix & Metrik Per-Kelas
      </h2>
      <p class="mt-0.5 text-xs text-muted">
        Evaluasi pada set uji ({selectedModel.name} · {selectedModel.variant}).
      </p>
    </div>

    <div class="w-full sm:w-auto">
      <label for="cm-model-select" class="sr-only">Pilih model untuk confusion matrix</label>
      <select
        id="cm-model-select"
        value={`${selectedModel.name}::${selectedModel.variant}`}
        onchange={(e) => {
          const val = (e.currentTarget as HTMLSelectElement).value;
          const found = models.find((m) => `${m.name}::${m.variant}` === val);
          if (found) {
            activeCell = null;
            onSelectModel(found);
          }
        }}
        class="min-h-[44px] md:min-h-[36px] w-full sm:w-64 rounded-[6px] border border-border bg-raised px-3 text-xs font-medium text-ink focus:border-ink focus:bg-sheet focus:outline-none"
      >
        {#each models as m (`${m.name}::${m.variant}`)}
          <option value={`${m.name}::${m.variant}`}>
            {m.name} · {m.variant} ({(m.test_accuracy * 100).toFixed(1)}%)
          </option>
        {/each}
      </select>
    </div>
  </div>

  <div class="grid grid-cols-1 gap-5 lg:grid-cols-[1.15fr_1fr]">
    <!-- 3x3 Matrix -->
    <div class="flex flex-col gap-2">
      <div class="grid grid-cols-[78px_repeat(3,minmax(0,1fr))] items-center gap-1.5 text-center text-xs font-medium text-muted">
        <div class="text-left text-[11px] font-semibold text-muted">Aktual \ Pred</div>
        {#each CLASS_NAMES as cls (cls)}
          <div class="py-1 font-semibold text-ink">{cls}</div>
        {/each}

        {#each selectedModel.confusion_matrix as row, r (r)}
          <div class="py-2 text-left text-xs font-semibold text-ink">{CLASS_NAMES[r]}</div>
          {#each row as value, c (c)}
            {@const total = Math.max(1, rowSums[r] ?? 1)}
            {@const isFocused = activeCell?.r === r && activeCell?.c === c}
            <button
              type="button"
              onmouseenter={() => (activeCell = { r, c })}
              onclick={() => (activeCell = { r, c })}
              class="flex min-h-[60px] flex-col items-center justify-center rounded-[6px] border p-2 transition-transform duration-100 {isFocused
                ? 'ring-2 ring-ink'
                : 'hover:ring-1 hover:ring-control'}"
              style={cellColors(r, c, value)}
              aria-label={`Aktual ${CLASS_NAMES[r]}, Prediksi ${CLASS_NAMES[c]}: ${value} sampel`}
            >
              <span class="text-base font-semibold tabular-nums">{value}</span>
              <span class="text-[11px] tabular-nums">
                {((value / total) * 100).toFixed(1)}%
              </span>
            </button>
          {/each}
        {/each}
      </div>

      <p class="rounded-[6px] bg-raised px-3 py-2 text-xs text-ink" aria-live="polite">
        {cellNote}
      </p>
    </div>

    <!-- Per-class breakdown + best params -->
    <div class="flex flex-col justify-between gap-4">
      <div class="overflow-x-auto border-y border-rule">
        <table class="w-full border-collapse text-xs">
          <caption class="sr-only">Metrik precision, recall, F1 per kelas</caption>
          <thead class="bg-raised text-xs font-medium text-muted">
            <tr class="border-b border-border">
              <th scope="col" class="px-2.5 py-2 text-left">Kelas</th>
              <th scope="col" class="px-2.5 py-2 text-right">Prec</th>
              <th scope="col" class="px-2.5 py-2 text-right">Recall</th>
              <th scope="col" class="px-2.5 py-2 text-right">F1</th>
              <th scope="col" class="px-2.5 py-2 text-right">N</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-rule">
            {#each CLASS_NAMES as cls (cls)}
              {@const m = selectedModel.per_class[cls]}
              <tr>
                <td class="px-2.5 py-2 font-medium text-ink">{cls}</td>
                <td class="px-2.5 py-2 text-right tabular-nums text-ink">
                  {(m.precision * 100).toFixed(1)}%
                </td>
                <td class="px-2.5 py-2 text-right tabular-nums text-ink">
                  {(m.recall * 100).toFixed(1)}%
                </td>
                <td class="px-2.5 py-2 text-right font-semibold tabular-nums text-ink">
                  {(m.f1 * 100).toFixed(1)}%
                </td>
                <td class="px-2.5 py-2 text-right tabular-nums text-muted">
                  {m.support}
                </td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>

      <div class="rounded-[6px] bg-raised px-3 py-2.5 text-xs">
        <div class="text-[11px] font-medium text-muted">Hyperparameter Terbaik (GridSearchCV)</div>
        <div class="mt-1 flex flex-wrap gap-1.5">
          {#each Object.entries(selectedModel.best_params ?? {}) as [paramKey, paramVal] (paramKey)}
            <span class="rounded bg-sheet px-2 py-0.5 font-mono text-[11px] text-ink border border-border">
              {paramKey}={paramVal === null ? 'None' : String(paramVal)}
            </span>
          {/each}
        </div>
      </div>
    </div>
  </div>
</section>

<script lang="ts">
  import type { AblationRow, MdiFeatureImportance } from '../lib/types';

  interface Props {
    mdiFeatures: MdiFeatureImportance[];
    ablation: AblationRow[];
  }

  let { mdiFeatures, ablation }: Props = $props();

  let showAllMdi = $state(false);

  const sortedMdi = $derived([...mdiFeatures].sort((a, b) => b.importance - a.importance));
  const topMdi = $derived(showAllMdi ? sortedMdi.slice(0, 15) : sortedMdi.slice(0, 7));

  const maxImportance = $derived(Math.max(0.01, sortedMdi[0]?.importance ?? 0.15));

  const groupStyle: Record<string, { label: string; bar: string; pillBg: string; pillInk: string }> = {
    Shape: {
      label: 'Bentuk',
      bar: '#7A4420',
      pillBg: '#F3E9DF',
      pillInk: '#7A4420',
    },
    Color: {
      label: 'Warna',
      bar: '#2E7D5B',
      pillBg: '#E8F7EE',
      pillInk: '#15803D',
    },
    Texture: {
      label: 'Tekstur',
      bar: '#B45309',
      pillBg: '#FEF4DC',
      pillInk: '#B45309',
    },
  };

  function getGroupMeta(group: string) {
    return (
      groupStyle[group] ?? {
        label: group,
        bar: '#5E554D',
        pillBg: '#F6F1EA',
        pillInk: '#5E554D',
      }
    );
  }
</script>

<div class="grid grid-cols-1 items-start gap-6 xl:grid-cols-2">
  <!-- MDI Feature Importance -->
  <section aria-labelledby="mdi-heading" class="flex flex-col gap-4 rounded-[8px] border border-border bg-sheet p-5">
    <div class="flex flex-wrap items-start justify-between gap-2">
      <div class="prose-measure">
        <h2 id="mdi-heading" class="text-base font-semibold text-ink">
          MDI Feature Importance (Top {topMdi.length})
        </h2>
        {#if sortedMdi.length > 0}
          <p class="mt-0.5 text-[13px] text-muted">
            Fitur paling dominan adalah <span class="font-mono font-medium text-ink">{sortedMdi[0].feature}</span>
            (kontribusi <span class="tabular-nums">{(sortedMdi[0].importance * 100).toFixed(1)}%</span>),
            menegaskan kontribusi gabungan bentuk, L*a*b*, dan GLCM.
          </p>
        {/if}
      </div>
      {#if sortedMdi.length > 7}
        <button
          type="button"
          onclick={() => (showAllMdi = !showAllMdi)}
          class="min-h-[34px] shrink-0 rounded-[6px] bg-raised px-2.5 text-xs font-medium text-ink hover:bg-hover-pill"
        >
          {showAllMdi ? 'Ringkas (7)' : `Lihat semua (${Math.min(15, sortedMdi.length)})`}
        </button>
      {/if}
    </div>

    <div class="flex flex-col gap-2.5">
      {#each topMdi as item (item.feature)}
        {@const gm = getGroupMeta(item.group)}
        {@const widthPct = (item.importance / maxImportance) * 100}
        <div class="grid grid-cols-[minmax(158px,212px)_1fr_54px] items-center gap-2.5 text-xs">
          <div class="flex items-center justify-between gap-1.5 min-w-0">
            <span class="truncate font-mono text-xs font-medium text-ink" title={item.feature}>
              {item.feature}
            </span>
            <span
              class="shrink-0 rounded px-1.5 py-0.5 text-[11px] font-medium"
              style="background-color: {gm.pillBg}; color: {gm.pillInk};"
            >
              {gm.label}
            </span>
          </div>

          <div class="h-2.5 overflow-hidden rounded-full bg-raised">
            <div
              class="h-full rounded-full"
              style="width: {Math.max(3, widthPct)}%; background-color: {gm.bar};"
            ></div>
          </div>

          <span class="text-right text-xs font-medium tabular-nums text-ink">
            {(item.importance * 100).toFixed(1)}%
          </span>
        </div>
      {/each}
    </div>
  </section>

  <!-- Uji Ablasi -->
  <section aria-labelledby="ablation-heading" class="flex flex-col gap-4 rounded-[8px] border border-border bg-sheet p-5">
    <div class="prose-measure">
      <h2 id="ablation-heading" class="text-base font-semibold text-ink">
        Uji Ablasi Kelompok Fitur
      </h2>
      <p class="mt-0.5 text-xs text-muted">
        Menggabungkan Warna + Tekstur GLCM + Bentuk meningkatkan akurasi uji secara konsisten dibanding menggunakan satu modalitas fitur saja.
      </p>
    </div>

    <div role="region" aria-label="Tabel uji ablasi" class="overflow-x-auto border-y border-rule">
      <table class="w-full border-collapse text-left text-xs">
        <caption class="sr-only">Perbandingan performa uji ablasi berdasarkan kelompok fitur</caption>
        <thead class="bg-raised text-xs font-medium text-muted">
          <tr class="border-b border-border">
            <th scope="col" class="px-3 py-2.5">Kelompok Fitur</th>
            <th scope="col" class="px-3 py-2.5 text-right">Dimensi</th>
            <th scope="col" class="px-3 py-2.5">Model Terbaik</th>
            <th scope="col" class="px-3 py-2.5 text-right">Test Acc</th>
            <th scope="col" class="px-3 py-2.5 text-right">Macro-F1</th>
          </tr>
        </thead>
        <tbody class="divide-y divide-rule">
          {#each ablation as row (row.group)}
            {@const isCombined = row.group.toLowerCase().includes('all')}
            <tr class={isCombined ? 'bg-roast-soft/65 font-medium' : 'hover:bg-raised/60'}>
              <td class="px-3 py-3 text-ink">{row.group}</td>
              <td class="px-3 py-3 text-right tabular-nums text-muted">{row.n_features}</td>
              <td class="px-3 py-3 text-ink">{row.best_model}</td>
              <td class="px-3 py-3 text-right font-semibold tabular-nums text-ink">
                {(row.test_accuracy * 100).toFixed(1)}%
              </td>
              <td class="px-3 py-3 text-right tabular-nums text-ink">
                {row.macro_f1.toFixed(3)}
              </td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
  </section>
</div>

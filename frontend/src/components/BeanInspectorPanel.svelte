<script lang="ts">
  import { CLASS_META, CLASS_NAMES } from '../lib/featureMeta';
  import type { BeanClass, InspectionResult } from '../lib/types';
  import ClassBadge from './ClassBadge.svelte';
  import FeatureTable from './FeatureTable.svelte';

  interface Props {
    result: InspectionResult;
    selectedBeanIndex: number;
    onSelectBean: (beanIndex: number) => void;
  }

  let { result, selectedBeanIndex, onSelectBean }: Props = $props();

  const selectedBean = $derived(
    result.beans.find((b) => b.bean_index === selectedBeanIndex) ?? result.beans[0] ?? null,
  );

  const orderedClasses: BeanClass[] = ['Premium', 'Peaberry', 'Defect'];
</script>

<div class="flex flex-col gap-5">
  <!-- Ringkasan Batch & Proporsi Mutu -->
  <section aria-labelledby="batch-summary-heading" class="rounded-[8px] border border-border bg-sheet p-4">
    <div class="flex flex-wrap items-baseline justify-between gap-2">
      <div>
        <h2 id="batch-summary-heading" class="text-base font-semibold text-ink">
          Ringkasan Mutu Batch
        </h2>
        <p class="text-xs text-muted">
          Mode <span class="font-medium text-ink">{result.mode_used}</span> ·
          <span class="tabular-nums">{result.total_beans}</span> biji terdeteksi ·
          <span class="tabular-nums">{result.inference_ms.toFixed(1)} ms</span>
        </p>
      </div>
      <span class="rounded bg-raised px-2 py-1 text-xs font-medium text-muted">
        {result.model_name}
      </span>
    </div>

    <!-- Stacked proportion bar -->
    <div class="mt-3 flex h-2.5 w-full overflow-hidden rounded-full bg-raised" aria-label="Proporsi kelas batch">
      {#each orderedClasses as cls (cls)}
        {@const pct = result.percentages[cls] ?? 0}
        {#if pct > 0}
          <div
            style="width: {pct}%; background-color: {CLASS_META[cls].hexRaw};"
            title={`${cls}: ${pct}%`}
          ></div>
        {/if}
      {/each}
    </div>

    <div class="mt-3 grid grid-cols-3 divide-x divide-rule rounded-[6px] bg-raised/65 py-2.5">
      {#each orderedClasses as cls (cls)}
        {@const count = result.counts[cls] ?? 0}
        {@const pct = result.percentages[cls] ?? 0}
        {@const meta = CLASS_META[cls]}
        <div class="px-3">
          <div class="flex items-center gap-1.5 text-xs font-medium" style="color: {meta.textHex};">
            <span class="h-2 w-2 rounded-full" style="background-color: {meta.hexRaw};" aria-hidden="true"></span>
            <span>{cls}</span>
          </div>
          <div class="mt-1 flex items-baseline justify-between gap-1">
            <span class="text-lg font-medium tabular-nums text-ink">{count}</span>
            <span class="text-xs tabular-nums text-muted">{pct.toFixed(1)}%</span>
          </div>
        </div>
      {/each}
    </div>
  </section>

  <!-- Selector & Detail Per-Biji -->
  {#if selectedBean}
    <section aria-labelledby="per-bean-heading" class="flex flex-col gap-4 rounded-[8px] border border-border bg-sheet p-4">
      <div class="flex flex-wrap items-center justify-between gap-2 border-b border-rule pb-3">
        <div>
          <h2 id="per-bean-heading" class="text-base font-semibold text-ink">
            Inspektor Per-Biji
          </h2>
          <p class="text-xs text-muted">
            BBox <span class="font-mono tabular-nums">[{selectedBean.bbox.join(', ')}]</span>
          </p>
        </div>
        <ClassBadge label={selectedBean.predicted_class} confidence={selectedBean.confidence} />
      </div>

      {#if result.beans.length > 1}
        <div class="flex flex-wrap gap-1.5" role="group" aria-label="Pilih objek biji">
          {#each result.beans as b (b.bean_index)}
            {@const active = b.bean_index === selectedBean.bean_index}
            {@const meta = CLASS_META[b.predicted_class]}
            <button
              type="button"
              onclick={() => onSelectBean(b.bean_index)}
              class="inline-flex min-h-[44px] md:min-h-[34px] items-center gap-1.5 rounded-[6px] px-2.5 py-1 text-xs font-medium transition-colors duration-150 {active
                ? 'bg-active-pill text-ink ring-1 ring-ink'
                : 'bg-raised text-muted hover:bg-hover-pill hover:text-ink'}"
            >
              <span
                class="h-2 w-2 rounded-full"
                style="background-color: {meta.hexRaw};"
                aria-hidden="true"
              ></span>
              <span class="tabular-nums">#{b.bean_index}</span>
              <span>{b.predicted_class}</span>
            </button>
          {/each}
        </div>
      {/if}

      <!-- Probabilities per class -->
      <div class="flex flex-col gap-2">
        <div class="text-xs font-medium text-muted">Distribusi Probabilitas Kelas</div>
        <div class="flex flex-col gap-2">
          {#each CLASS_NAMES as cls (cls)}
            {@const prob = selectedBean.probabilities[cls] ?? 0}
            {@const meta = CLASS_META[cls]}
            <div class="grid grid-cols-[78px_1fr_54px] items-center gap-2 text-xs">
              <span class="font-medium" style="color: {meta.textHex};">{cls}</span>
              <div class="h-2 overflow-hidden rounded-full bg-raised">
                <div
                  class="h-full rounded-full transition-[width] duration-200"
                  style="width: {Math.max(2, prob * 100)}%; background-color: {meta.hexRaw};"
                ></div>
              </div>
              <span class="text-right tabular-nums text-ink">
                {(prob * 100).toFixed(1)}%
              </span>
            </div>
          {/each}
        </div>
      </div>

      <div class="border-t border-rule pt-3">
        <FeatureTable features={selectedBean.features} beanIndex={selectedBean.bean_index} />
      </div>
    </section>
  {/if}
</div>

<script lang="ts">
  import {
    ALL_49_FEATURE_NAMES,
    COLOR_FEATURE_NAMES,
    SHAPE_FEATURE_NAMES,
    TEXTURE_FEATURE_NAMES,
    describeFeature,
    normalizeGroupedFeatures,
  } from '../lib/featureMeta';
  import type { GroupedFeatures } from '../lib/types';
  import Icon from './Icon.svelte';

  interface Props {
    features: GroupedFeatures | Record<string, number>;
    beanIndex: number;
  }

  let { features, beanIndex }: Props = $props();

  type GroupTab = 'all' | 'color' | 'texture' | 'shape';
  let activeTab = $state<GroupTab>('all');
  let query = $state('');

  const grouped = $derived(normalizeGroupedFeatures(features));

  const flatEntries = $derived.by(() => {
    const map: Record<string, number> = {
      ...grouped.color,
      ...grouped.texture,
      ...grouped.shape,
    };

    const keys =
      activeTab === 'color'
        ? [...COLOR_FEATURE_NAMES]
        : activeTab === 'texture'
          ? TEXTURE_FEATURE_NAMES
          : activeTab === 'shape'
            ? [...SHAPE_FEATURE_NAMES]
            : ALL_49_FEATURE_NAMES;

    const q = query.trim().toLowerCase();

    return keys
      .filter((key) => key in map)
      .map((key) => {
        const desc = describeFeature(key);
        return {
          ...desc,
          value: map[key],
        };
      })
      .filter((item) => {
        if (!q) return true;
        return (
          item.key.toLowerCase().includes(q) ||
          item.label.toLowerCase().includes(q) ||
          item.formulaHint.toLowerCase().includes(q)
        );
      });
  });

  // Counts come from the payload, not from the 49-feature contract: until Track 2
  // lands only the 5 shape descriptors exist, and a hardcoded "(49)" would claim
  // values the table cannot show.
  const tabs = $derived.by(() => {
    const color = Object.keys(grouped.color).length;
    const texture = Object.keys(grouped.texture).length;
    const shape = Object.keys(grouped.shape).length;
    return [
      { id: 'all' as GroupTab, label: 'Semua', count: color + texture + shape },
      { id: 'color' as GroupTab, label: 'Warna', count: color },
      { id: 'texture' as GroupTab, label: 'Tekstur GLCM', count: texture },
      { id: 'shape' as GroupTab, label: 'Bentuk', count: shape },
    ];
  });

  const totalFeatures = $derived(tabs[0].count);

  function formatNumber(val: number, decimals: number): string {
    if (!Number.isFinite(val)) return '—';
    return val.toLocaleString('en-US', {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });
  }
</script>

<div class="flex flex-col gap-3">
  <div>
    <h3 class="text-sm font-semibold text-ink">
      Matriks {totalFeatures} Fitur Ekstraksi · Biji #{beanIndex}
    </h3>
    <p class="text-xs text-muted">
      Warna (RGB/HSV/L*a*b* pada mask) + Tekstur GLCM (d=1, 4 sudut) + Morfologi kontur.
    </p>
  </div>

  <div class="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
    <div
      role="tablist"
      aria-label="Kelompok fitur ekstraksi"
      class="flex gap-1 overflow-x-auto border-b border-rule pb-1.5"
    >
      {#each tabs as tab (tab.id)}
        {@const selected = activeTab === tab.id}
        <button
          type="button"
          role="tab"
          aria-selected={selected}
          onclick={() => (activeTab = tab.id)}
          class="relative min-h-[44px] md:min-h-[34px] shrink-0 whitespace-nowrap rounded-[6px] px-2.5 py-1.5 text-xs font-medium transition-colors duration-150 {selected
            ? 'bg-active-pill text-ink'
            : 'text-muted hover:bg-raised hover:text-ink'}"
        >
          <span>{tab.label}</span>
          <span class="ml-1 text-[11px] tabular-nums opacity-75">({tab.count})</span>
          {#if selected}
            <span
              class="absolute inset-x-2 -bottom-1.5 h-[2px] rounded-full bg-ink"
              aria-hidden="true"
            ></span>
          {/if}
        </button>
      {/each}
    </div>

    <div class="relative w-full sm:w-56">
      <Icon
        name="search"
        size={16}
        class="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-muted"
      />
      <input
        type="search"
        bind:value={query}
        placeholder="Cari fitur (mis. circularity)"
        aria-label="Cari nama fitur"
        class="min-h-[44px] md:min-h-[36px] w-full rounded-[6px] border border-border bg-raised pl-8 pr-3 text-xs text-ink placeholder:text-muted focus:border-ink focus:bg-sheet focus:outline-none"
      />
    </div>
  </div>

  <div
    role="region"
    aria-label="Tabel nilai {totalFeatures} fitur"
    class="max-h-[340px] overflow-auto border-y border-rule"
  >
    <table class="w-full border-collapse text-left text-[13px]">
      <caption class="sr-only">
        Daftar nilai {totalFeatures} fitur ekstraksi citra untuk biji #{beanIndex}
      </caption>
      <thead class="sticky top-0 z-10 bg-raised text-xs font-medium text-muted">
        <tr class="border-b border-border">
          <th scope="col" class="px-3 py-2.5">Fitur / Deskripsi</th>
          <th scope="col" class="px-3 py-2.5">Kelompok</th>
          <th scope="col" class="px-3 py-2.5 text-right">Nilai</th>
        </tr>
      </thead>
      <tbody class="divide-y divide-rule">
        {#if flatEntries.length === 0}
          <tr>
            <td colspan="3" class="px-3 py-6 text-center text-xs text-muted">
              {#if query}
                Tidak ada fitur yang cocok dengan kata kunci "{query}".
              {:else if activeTab === 'color' || activeTab === 'texture'}
                Kelompok fitur ini belum diekstraksi. Menunggu Track 2
                (`ml.cv.features.extract_features`).
              {:else}
                Belum ada nilai fitur pada hasil inspeksi ini.
              {/if}
            </td>
          </tr>
        {:else}
          {#each flatEntries as row (row.key)}
            <tr class="transition-colors hover:bg-raised/60">
              <td class="px-3 py-2">
                <div class="font-mono text-xs font-medium text-ink">{row.key}</div>
                <div class="text-xs text-muted" title={row.formulaHint}>
                  {row.label}
                </div>
              </td>
              <td class="px-3 py-2">
                <span class="inline-block rounded bg-raised px-2 py-0.5 text-xs font-medium text-muted">
                  {row.group === 'color' ? 'Warna' : row.group === 'texture' ? 'Tekstur' : 'Bentuk'}
                </span>
              </td>
              <td class="px-3 py-2 text-right text-[13px] font-medium tabular-nums text-ink">
                {formatNumber(row.value, row.decimals)}
              </td>
            </tr>
          {/each}
        {/if}
      </tbody>
    </table>
  </div>
</div>

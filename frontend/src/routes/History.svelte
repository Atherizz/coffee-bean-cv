<script lang="ts">
  import { onMount } from 'svelte';
  import ClassBadge from '../components/ClassBadge.svelte';
  import Icon from '../components/Icon.svelte';
  import InspectionModal from '../components/InspectionModal.svelte';
  import { deleteHistoryRecord, fetchHistory, fetchHistoryDetail } from '../lib/api';
  import { getDominantClass } from '../lib/mockPreview';
  import type { BeanClass, HistorySummary, InspectionResult } from '../lib/types';

  interface Props {
    onNavigateInspector?: () => void;
  }

  let { onNavigateInspector }: Props = $props();

  let items = $state<HistorySummary[]>([]);
  let sourceMode = $state<'api' | 'local-preview'>('api');
  let loading = $state(true);
  let errorMsg = $state<string | null>(null);

  let searchQuery = $state('');
  let modeFilter = $state<'all' | 'single' | 'batch'>('all');
  let labelFilter = $state<'all' | BeanClass>('all');

  type SortCol = 'created_at' | 'filename' | 'total_beans' | 'inference_ms';
  let sortBy = $state<SortCol>('created_at');
  let sortDir = $state<'asc' | 'desc'>('desc');

  let detailOpen = $state(false);
  let detailLoading = $state(false);
  let detailError = $state<string | null>(null);
  let detailInspection = $state<InspectionResult | null>(null);
  let activeDetailId = $state<string | number | null>(null);

  let pendingDeleteRow = $state<HistorySummary | null>(null);
  let deleteDialog = $state<HTMLDialogElement | null>(null);
  let cancelDeleteBtn = $state<HTMLButtonElement | null>(null);
  let deleting = $state(false);

  async function loadHistory() {
    loading = true;
    errorMsg = null;
    try {
      const res = await fetchHistory({
        mode: modeFilter === 'all' ? undefined : modeFilter,
        label: labelFilter === 'all' ? undefined : labelFilter,
      });
      items = res.items;
      sourceMode = res.source;
    } catch (err) {
      errorMsg = err instanceof Error ? err.message : 'Gagal memuat riwayat SQLite.';
    } finally {
      loading = false;
    }
  }

  onMount(() => {
    loadHistory();
  });

  function toggleSort(col: SortCol) {
    if (sortBy === col) {
      sortDir = sortDir === 'asc' ? 'desc' : 'asc';
    } else {
      sortBy = col;
      sortDir = col === 'filename' ? 'asc' : 'desc';
    }
  }

  const filteredAndSorted = $derived.by(() => {
    const q = searchQuery.trim().toLowerCase();
    const factor = sortDir === 'asc' ? 1 : -1;

    return items
      .filter((row) => {
        if (modeFilter !== 'all' && row.mode_used !== modeFilter) return false;
        if (labelFilter !== 'all' && getDominantClass(row) !== labelFilter) return false;
        if (q) {
          return (
            row.filename.toLowerCase().includes(q) ||
            row.model_name.toLowerCase().includes(q) ||
            String(row.id).toLowerCase().includes(q)
          );
        }
        return true;
      })
      .sort((a, b) => {
        if (sortBy === 'filename') return factor * a.filename.localeCompare(b.filename);
        if (sortBy === 'created_at') return factor * a.created_at.localeCompare(b.created_at);
        return factor * (Number(a[sortBy]) - Number(b[sortBy]));
      });
  });

  async function openDetail(id: string | number) {
    activeDetailId = id;
    detailOpen = true;
    detailLoading = true;
    detailError = null;
    detailInspection = null;
    try {
      detailInspection = await fetchHistoryDetail(id);
    } catch (err) {
      detailError = err instanceof Error ? err.message : 'Gagal memuat detail inspeksi.';
    } finally {
      detailLoading = false;
    }
  }

  function requestDelete(row: HistorySummary) {
    pendingDeleteRow = row;
    queueMicrotask(() => {
      deleteDialog?.showModal();
      cancelDeleteBtn?.focus();
    });
  }

  function cancelDelete() {
    deleteDialog?.close();
    pendingDeleteRow = null;
  }

  async function confirmDelete() {
    if (!pendingDeleteRow) return;
    deleting = true;
    try {
      await deleteHistoryRecord(pendingDeleteRow.id);
      items = items.filter((it) => String(it.id) !== String(pendingDeleteRow?.id));
      cancelDelete();
    } finally {
      deleting = false;
    }
  }

  function formatDate(iso: string): string {
    try {
      return new Intl.DateTimeFormat('id-ID', {
        day: '2-digit',
        month: 'short',
        year: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      }).format(new Date(iso));
    } catch {
      return iso;
    }
  }
</script>

<div class="flex flex-col gap-5">
  <header class="flex flex-wrap items-end justify-between gap-3 border-b border-rule pb-4">
    <div class="prose-measure">
      <h1 class="text-xl font-semibold tracking-tight text-ink sm:text-[22px]">
        Riwayat Inspeksi
      </h1>
      <p class="mt-1 text-sm text-muted">
        Log hasil klasifikasi yang tersimpan pada basis data SQLite ({sourceMode === 'local-preview' ? 'simulasi lokal' : 'backend FastAPI'}), lengkap dengan detail per-biji.
      </p>
    </div>

    <div class="flex items-center gap-2 text-xs text-muted">
      <span class="rounded bg-raised px-2.5 py-1 tabular-nums text-ink">
        {filteredAndSorted.length} entri
      </span>
      <button
        type="button"
        onclick={loadHistory}
        class="inline-flex min-h-[44px] md:min-h-[36px] items-center gap-1.5 rounded-[6px] border border-border bg-sheet px-3 font-medium text-ink transition-colors hover:border-control hover:bg-raised"
      >
        <Icon name="refresh-cw" size={16} />
        <span>Segarkan</span>
      </button>
    </div>
  </header>

  <!-- Filter toolbar (channels uploaded reference table toolbar) -->
  <div class="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
    <div class="relative w-full sm:max-w-xs">
      <Icon
        name="search"
        size={16}
        class="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted"
      />
      <input
        type="search"
        bind:value={searchQuery}
        placeholder="Cari berkas, model, atau ID..."
        aria-label="Cari riwayat inspeksi"
        class="min-h-[44px] md:min-h-[36px] w-full rounded-[6px] border border-border bg-raised pl-9 pr-3 text-xs text-ink placeholder:text-muted focus:border-ink focus:bg-sheet focus:outline-none"
      />
    </div>

    <div class="flex flex-wrap items-center gap-2">
      <label for="filter-mode" class="sr-only">Filter mode segmentasi</label>
      <select
        id="filter-mode"
        bind:value={modeFilter}
        onchange={loadHistory}
        class="min-h-[44px] md:min-h-[36px] rounded-[6px] border border-border bg-raised px-3 text-xs font-medium text-ink focus:border-ink focus:bg-sheet focus:outline-none"
      >
        <option value="all">Semua Mode</option>
        <option value="single">Single (Lab+Dilasi)</option>
        <option value="batch">Batch (Watershed)</option>
      </select>

      <label for="filter-label" class="sr-only">Filter kelas dominan</label>
      <select
        id="filter-label"
        bind:value={labelFilter}
        onchange={loadHistory}
        class="min-h-[44px] md:min-h-[36px] rounded-[6px] border border-border bg-raised px-3 text-xs font-medium text-ink focus:border-ink focus:bg-sheet focus:outline-none"
      >
        <option value="all">Semua Kelas Dominan</option>
        <option value="Premium">Premium</option>
        <option value="Peaberry">Peaberry</option>
        <option value="Defect">Defect</option>
      </select>
    </div>
  </div>

  <!-- Table / Loading / Empty -->
  {#if loading}
    <div class="flex flex-col gap-2">
      {#each [1, 2, 3, 4] as r (r)}
        <div class="h-12 rounded-[6px] skeleton-shimmer"></div>
      {/each}
    </div>
  {:else if errorMsg}
    <div class="flex flex-col items-start gap-3 rounded-[8px] border border-defect/30 bg-defect-bg p-4 text-xs text-defect-ink">
      <div class="flex items-center gap-2 font-semibold">
        <Icon name="alert-circle" size={20} />
        <span>Gagal memuat daftar riwayat</span>
      </div>
      <p>{errorMsg}</p>
      <button
        type="button"
        onclick={loadHistory}
        class="inline-flex min-h-[40px] items-center gap-1.5 rounded-[6px] border border-defect/40 bg-sheet px-3 font-medium text-ink"
      >
        <Icon name="refresh-cw" size={16} />
        <span>Coba Lagi</span>
      </button>
    </div>
  {:else if filteredAndSorted.length === 0}
    <div class="flex flex-col items-center justify-center px-6 py-12 text-center">
      <Icon name="history" size={32} class="text-muted" />
      <h2 class="mt-4 text-base font-semibold text-ink">
        Tidak ada catatan riwayat ditemukan
      </h2>
      <p class="prose-measure mt-1 text-sm text-muted">
        {searchQuery || modeFilter !== 'all' || labelFilter !== 'all'
          ? 'Coba ubah filter mode, kelas dominan, atau kata kunci pencarian.'
          : 'Jalankan inspeksi pertama di halaman Inspector untuk menyimpan rekaman di SQLite.'}
      </p>
      <div class="mt-5 flex gap-2">
        {#if searchQuery || modeFilter !== 'all' || labelFilter !== 'all'}
          <button
            type="button"
            onclick={() => {
              searchQuery = '';
              modeFilter = 'all';
              labelFilter = 'all';
              loadHistory();
            }}
            class="inline-flex min-h-[44px] items-center gap-1.5 rounded-[6px] border border-border bg-sheet px-4 text-xs font-medium text-ink hover:bg-raised"
          >
            <span>Reset Filter</span>
          </button>
        {:else if onNavigateInspector}
          <button
            type="button"
            onclick={onNavigateInspector}
            class="inline-flex min-h-[44px] items-center gap-1.5 rounded-[6px] bg-ink px-4 text-xs font-medium text-sheet hover:opacity-90"
          >
            <Icon name="scan-search" size={16} />
            <span>Buka Inspector</span>
          </button>
        {/if}
      </div>
    </div>
  {:else}
    <div
      role="region"
      aria-label="Tabel riwayat inspeksi biji kopi"
      class="overflow-x-auto border-y border-border bg-sheet"
    >
      <table class="min-w-[820px] w-full border-collapse text-left text-[13px]">
        <caption class="sr-only">Daftar riwayat inspeksi mutu biji kopi</caption>
        <thead class="bg-raised text-xs font-medium text-muted">
          <tr class="border-b border-border">
            <th scope="col" aria-sort={sortBy === 'filename' ? (sortDir === 'asc' ? 'ascending' : 'descending') : undefined}>
              <button
                type="button"
                title="Urutkan berdasarkan nama berkas"
                onclick={() => toggleSort('filename')}
                class="flex min-h-[42px] w-full items-center gap-1 px-3 py-2 text-left font-medium hover:text-ink"
              >
                <span>Berkas Citra</span>
                <Icon
                  name={sortBy === 'filename' ? (sortDir === 'asc' ? 'arrow-up' : 'arrow-down') : 'arrow-up-down'}
                  size={16}
                />
              </button>
            </th>
            <th scope="col" aria-sort={sortBy === 'created_at' ? (sortDir === 'asc' ? 'ascending' : 'descending') : undefined}>
              <button
                type="button"
                title="Urutkan berdasarkan waktu"
                onclick={() => toggleSort('created_at')}
                class="flex min-h-[42px] w-full items-center gap-1 px-3 py-2 text-left font-medium hover:text-ink"
              >
                <span>Waktu</span>
                <Icon
                  name={sortBy === 'created_at' ? (sortDir === 'asc' ? 'arrow-up' : 'arrow-down') : 'arrow-up-down'}
                  size={16}
                />
              </button>
            </th>
            <th scope="col" class="px-3 py-2 font-medium">Mode</th>
            <th scope="col" aria-sort={sortBy === 'total_beans' ? (sortDir === 'asc' ? 'ascending' : 'descending') : undefined}>
              <button
                type="button"
                title="Urutkan berdasarkan jumlah biji"
                onclick={() => toggleSort('total_beans')}
                class="flex min-h-[42px] w-full items-center justify-end gap-1 px-3 py-2 font-medium hover:text-ink"
              >
                <span>Biji</span>
                <Icon
                  name={sortBy === 'total_beans' ? (sortDir === 'asc' ? 'arrow-up' : 'arrow-down') : 'arrow-up-down'}
                  size={16}
                />
              </button>
            </th>
            <th scope="col" class="px-3 py-2 font-medium">Komposisi (P / Pb / D)</th>
            <th scope="col" class="px-3 py-2 font-medium">Dominan</th>
            <th scope="col" aria-sort={sortBy === 'inference_ms' ? (sortDir === 'asc' ? 'ascending' : 'descending') : undefined}>
              <button
                type="button"
                title="Urutkan berdasarkan latensi inferensi"
                onclick={() => toggleSort('inference_ms')}
                class="flex min-h-[42px] w-full items-center justify-end gap-1 px-3 py-2 font-medium hover:text-ink"
              >
                <span>Latensi</span>
                <Icon
                  name={sortBy === 'inference_ms' ? (sortDir === 'asc' ? 'arrow-up' : 'arrow-down') : 'arrow-up-down'}
                  size={16}
                />
              </button>
            </th>
            <th scope="col" class="px-3 py-2 text-right font-medium">Aksi</th>
          </tr>
        </thead>

        <tbody class="divide-y divide-rule">
          {#each filteredAndSorted as row (row.id)}
            {@const dominant = getDominantClass(row)}
            <tr class="h-[52px] transition-colors hover:bg-raised/65">
              <td class="max-w-[220px] px-3 py-2.5">
                <div class="truncate font-mono text-xs font-medium text-ink" title={row.filename}>
                  {row.filename}
                </div>
                <div class="truncate text-xs text-muted" title={row.model_name}>
                  {row.model_name}
                </div>
              </td>

              <td class="whitespace-nowrap px-3 py-2.5 text-xs tabular-nums text-muted">
                {formatDate(row.created_at)}
              </td>

              <td class="px-3 py-2.5">
                <span class="rounded bg-raised px-2 py-0.5 text-xs capitalize text-ink">
                  {row.mode_used}
                </span>
              </td>

              <td class="px-3 py-2.5 text-right font-semibold tabular-nums text-ink">
                {row.total_beans}
              </td>

              <td class="whitespace-nowrap px-3 py-2.5 text-xs tabular-nums text-muted">
                <span class="text-premium-ink">{row.premium_count}</span>
                <span> / </span>
                <span class="text-peaberry-ink">{row.peaberry_count}</span>
                <span> / </span>
                <span class="text-defect-ink">{row.defect_count}</span>
              </td>

              <td class="px-3 py-2.5">
                <ClassBadge label={dominant} size="sm" />
              </td>

              <td class="whitespace-nowrap px-3 py-2.5 text-right tabular-nums text-ink">
                {row.inference_ms.toFixed(1)} ms
              </td>

              <td class="px-3 py-2.5 text-right">
                <div class="inline-flex items-center justify-end gap-1.5">
                  <button
                    type="button"
                    onclick={() => openDetail(row.id)}
                    class="inline-flex min-h-[38px] items-center gap-1 rounded-[6px] border border-border bg-sheet px-3 text-xs font-medium text-ink transition-colors hover:border-control hover:bg-raised"
                  >
                    <Icon name="eye" size={16} />
                    <span>Detail</span>
                  </button>
                  <button
                    type="button"
                    onclick={() => requestDelete(row)}
                    aria-label={`Hapus riwayat ${row.filename}`}
                    class="inline-flex min-h-[38px] items-center gap-1 rounded-[6px] px-2.5 text-xs font-medium text-muted transition-colors hover:bg-defect-bg hover:text-defect-ink"
                  >
                    <Icon name="trash-2" size={16} />
                    <span>Hapus</span>
                  </button>
                </div>
              </td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
  {/if}
</div>

<InspectionModal
  open={detailOpen}
  loading={detailLoading}
  error={detailError}
  inspection={detailInspection}
  onClose={() => (detailOpen = false)}
  onRetry={() => activeDetailId && openDetail(activeDetailId)}
/>

<!-- Konfirmasi Hapus Native Dialog -->
<dialog
  bind:this={deleteDialog}
  aria-labelledby="delete-confirm-title"
  onclose={() => (pendingDeleteRow = null)}
  class="m-auto w-[min(92vw,420px)] rounded-[12px] border border-border bg-sheet p-5 text-ink"
>
  <h1 id="delete-confirm-title" class="text-base font-semibold text-ink">
    Hapus catatan inspeksi?
  </h1>
  <p class="mt-2 text-xs text-muted">
    Rekaman <span class="font-mono font-medium text-ink">{pendingDeleteRow?.filename}</span> beserta citra tahapannya di penyimpanan akan dihapus permanen.
  </p>
  <div class="mt-5 flex justify-end gap-2">
    <button
      bind:this={cancelDeleteBtn}
      type="button"
      onclick={cancelDelete}
      class="inline-flex min-h-[40px] items-center rounded-[6px] border border-border bg-raised px-3.5 text-xs font-medium text-ink hover:bg-hover-pill"
    >
      Batal
    </button>
    <button
      type="button"
      disabled={deleting}
      onclick={confirmDelete}
      class="inline-flex min-h-[40px] items-center gap-1.5 rounded-[6px] bg-defect-ink px-3.5 text-xs font-medium text-white hover:opacity-90 disabled:opacity-50"
    >
      <Icon name="trash-2" size={16} />
      <span>{deleting ? 'Menghapus...' : 'Hapus Permanen'}</span>
    </button>
  </div>
</dialog>

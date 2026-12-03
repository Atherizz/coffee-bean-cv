<script lang="ts">
  import type { InspectionResult } from '../lib/types';
  import BeanInspectorPanel from './BeanInspectorPanel.svelte';
  import Icon from './Icon.svelte';
  import StepViewer from './StepViewer.svelte';

  interface Props {
    open: boolean;
    loading: boolean;
    error: string | null;
    inspection: InspectionResult | null;
    onClose: () => void;
    onRetry?: () => void;
  }

  let { open, loading, error, inspection, onClose, onRetry }: Props = $props();

  let dialogEl = $state<HTMLDialogElement | null>(null);
  let selectedBeanIndex = $state(1);

  $effect(() => {
    if (!dialogEl) return;
    if (open && !dialogEl.open) {
      dialogEl.showModal();
    } else if (!open && dialogEl.open) {
      dialogEl.close();
    }
  });

  $effect(() => {
    if (inspection && inspection.beans.length > 0) {
      selectedBeanIndex = inspection.beans[0].bean_index;
    }
  });

  function handleBackdropClick(e: MouseEvent) {
    if (!dialogEl) return;
    const rect = dialogEl.getBoundingClientRect();
    const outside =
      e.clientX < rect.left ||
      e.clientX > rect.right ||
      e.clientY < rect.top ||
      e.clientY > rect.bottom;
    if (outside) onClose();
  }

  function formatDate(iso: string): string {
    try {
      return new Intl.DateTimeFormat('id-ID', {
        dateStyle: 'medium',
        timeStyle: 'short',
      }).format(new Date(iso));
    } catch {
      return iso;
    }
  }
</script>

<dialog
  bind:this={dialogEl}
  aria-labelledby="history-modal-title"
  onclose={onClose}
  onclick={handleBackdropClick}
  class="m-auto max-h-[90dvh] w-[min(95vw,1120px)] overflow-y-auto rounded-[16px] border border-border bg-sheet p-5 text-ink"
>
  <div class="flex items-start justify-between gap-3 border-b border-rule pb-4">
    <div class="min-w-0">
      <h1 id="history-modal-title" class="truncate text-lg font-semibold text-ink">
        {inspection ? `Detail Inspeksi · ${inspection.filename}` : 'Memuat Detail Inspeksi'}
      </h1>
      {#if inspection}
        <p class="mt-0.5 text-xs text-muted">
          ID <span class="font-mono">{inspection.id}</span> · {formatDate(inspection.created_at)} ·
          Model <span class="font-medium text-ink">{inspection.model_name}</span>
        </p>
      {/if}
    </div>
    <button
      type="button"
      onclick={onClose}
      aria-label="Tutup modal detail"
      class="inline-flex min-h-[44px] min-w-[44px] md:min-h-[36px] md:min-w-[36px] items-center justify-center rounded-[6px] border border-border bg-raised text-ink transition-colors hover:bg-hover-pill"
    >
      <Icon name="x" size={20} />
    </button>
  </div>

  <div class="mt-5">
    {#if loading}
      <div class="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div class="aspect-square w-full rounded-[8px] skeleton-shimmer"></div>
        <div class="h-80 w-full rounded-[8px] skeleton-shimmer"></div>
      </div>
    {:else if error}
      <div class="flex flex-col items-start gap-3 rounded-[8px] border border-defect/30 bg-defect-bg p-4 text-xs text-defect-ink">
        <div class="flex items-center gap-2 font-semibold">
          <Icon name="alert-circle" size={20} />
          <span>Gagal memuat detail riwayat inspeksi</span>
        </div>
        <p>{error}</p>
        {#if onRetry}
          <button
            type="button"
            onclick={onRetry}
            class="inline-flex min-h-[40px] items-center gap-1.5 rounded-[6px] border border-defect/40 bg-sheet px-3 font-medium text-ink hover:bg-raised"
          >
            <Icon name="refresh-cw" size={16} />
            <span>Coba Lagi</span>
          </button>
        {/if}
      </div>
    {:else if inspection}
      <div class="grid grid-cols-1 gap-6 lg:grid-cols-[1.15fr_1fr]">
        <StepViewer
          visuals={inspection.visuals}
          beans={inspection.beans}
          {selectedBeanIndex}
          onSelectBean={(idx) => (selectedBeanIndex = idx)}
        />
        <BeanInspectorPanel
          result={inspection}
          {selectedBeanIndex}
          onSelectBean={(idx) => (selectedBeanIndex = idx)}
        />
      </div>
    {/if}
  </div>
</dialog>

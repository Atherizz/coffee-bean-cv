<script lang="ts">
  import { onMount } from 'svelte';
  import BeanInspectorPanel from '../components/BeanInspectorPanel.svelte';
  import ClassBadge from '../components/ClassBadge.svelte';
  import Icon from '../components/Icon.svelte';
  import StepViewer from '../components/StepViewer.svelte';
  import { fetchSamples, inspectCoffeeImage } from '../lib/api';
  import type { InspectMode, InspectionResult, SampleItem } from '../lib/types';

  interface Props {
    onStatusRefresh?: () => void;
  }

  let { onStatusRefresh }: Props = $props();

  let samples = $state<SampleItem[]>([]);
  let samplesLoading = $state(true);
  let selectedMode = $state<InspectMode>('single');
  let selectedFile = $state<File | null>(null);
  let selectedFilePreview = $state<string | null>(null);
  let activeSampleId = $state<string | null>(null);
  let dragOver = $state(false);

  let inspecting = $state(false);
  let errorMsg = $state<string | null>(null);
  let result = $state<InspectionResult | null>(null);
  let selectedBeanIndex = $state(1);

  let fileInputEl = $state<HTMLInputElement | null>(null);

  const MODE_OPTIONS: Array<{
    id: InspectMode;
    label: string;
    hint: string;
    icon: 'focus' | 'layers';
  }> = [
    {
      id: 'single',
      label: 'Single',
      hint: 'Satu biji per foto · L*a*b* K-means + Dilasi',
      icon: 'focus',
    },
    {
      id: 'batch',
      label: 'Batch',
      hint: 'Banyak biji dalam satu foto · Watershed',
      icon: 'layers',
    },
  ];

  onMount(async () => {
    try {
      const res = await fetchSamples();
      samples = res.items;
    } finally {
      samplesLoading = false;
    }
  });

  function setUploadedFile(file: File | null) {
    if (selectedFilePreview) {
      URL.revokeObjectURL(selectedFilePreview);
      selectedFilePreview = null;
    }
    if (!file) {
      selectedFile = null;
      return;
    }
    if (!file.type.startsWith('image/')) {
      errorMsg = 'Berkas harus berupa citra (JPG, PNG, atau WebP).';
      return;
    }
    if (file.size > 15 * 1024 * 1024) {
      errorMsg = 'Ukuran berkas melebihi batas 15 MB.';
      return;
    }

    errorMsg = null;
    activeSampleId = null;
    selectedFile = file;
    selectedFilePreview = URL.createObjectURL(file);
  }

  function handleFileChange(e: Event) {
    const input = e.currentTarget as HTMLInputElement;
    const file = input.files?.[0] ?? null;
    setUploadedFile(file);
  }

  function handleDrop(e: DragEvent) {
    e.preventDefault();
    dragOver = false;
    const file = e.dataTransfer?.files?.[0] ?? null;
    setUploadedFile(file);
  }

  async function runInspectionForFile() {
    if (!selectedFile) {
      errorMsg = 'Pilih foto biji kopi atau klik salah satu sampel bawaan terlebih dahulu.';
      return;
    }
    await executeInspect({ file: selectedFile, mode: selectedMode });
  }

  async function runSampleInspection(sample: SampleItem) {
    setUploadedFile(null);
    activeSampleId = sample.id;
    // A tray sample must be inspected in batch mode, otherwise the single-bean
    // path keeps only the largest component and silently drops the other beans.
    if (sample.mode_hint) selectedMode = sample.mode_hint;
    await executeInspect({ sampleId: sample.id, mode: selectedMode });
  }

  async function executeInspect(params: { file?: File; sampleId?: string; mode: InspectMode }) {
    inspecting = true;
    errorMsg = null;
    try {
      const res = await inspectCoffeeImage(params);
      result = res;
      selectedBeanIndex = res.beans[0]?.bean_index ?? 1;
      onStatusRefresh?.();
    } catch (err) {
      errorMsg =
        err instanceof Error
          ? err.message
          : 'Terjadi kesalahan saat memproses citra biji kopi.';
    } finally {
      inspecting = false;
    }
  }
</script>

<div class="flex flex-col gap-6">
  <!-- Header halaman -->
  <header class="flex flex-wrap items-end justify-between gap-3 pb-1">
    <div class="prose-measure">
      <h1 class="text-xl font-semibold tracking-tight text-ink sm:text-[22px]">
        Inspektor Mutu Biji Kopi
      </h1>
      <p class="mt-1 text-sm text-muted">
        Segmentasi <span class="font-medium text-ink">CIE L*a*b* + K-Means (K=2) + Dilasi</span> &amp; pemisahan multi-biji <span class="font-medium text-ink">Watershed</span> untuk ekstraksi 49 fitur klasik.
      </p>
    </div>

    {#if result}
      <div class="flex flex-wrap items-center gap-2 text-xs text-muted">
        <span class="rounded bg-raised px-2.5 py-1 font-mono text-ink">
          {result.filename}
        </span>
        {#if result.beans[0]}
          <ClassBadge
            label={result.beans[0].predicted_class}
            confidence={result.beans[0].confidence}
          />
        {/if}
      </div>
    {/if}
  </header>

  <!-- Flat Panel Kontrol (no nested cards inside cards) -->
  <section
    aria-label="Kontrol input citra dan mode segmentasi"
    class="grid grid-cols-1 gap-6 pb-2 lg:grid-cols-[1.15fr_1fr]"
  >
    <!-- Dropzone + Mode + Primary Action -->
    <div class="flex flex-col gap-3.5">
      <div
        role="region"
        aria-label="Area unggah citra biji kopi"
        ondragover={(e) => {
          e.preventDefault();
          dragOver = true;
        }}
        ondragleave={() => (dragOver = false)}
        ondrop={handleDrop}
        class="flex flex-col items-center justify-between gap-3 rounded-[8px] p-4 transition-colors duration-150 sm:flex-row {dragOver
          ? 'bg-roast-soft'
          : 'bg-raised'}"
      >
        <div class="flex min-w-0 items-center gap-3">
          {#if selectedFilePreview}
            <img
              src={selectedFilePreview}
              alt="Pratinjau citra unggahan"
              class="h-14 w-14 shrink-0 rounded-[6px] bg-white object-contain"
            />
          {:else}
            <Icon name="upload" size={24} class="shrink-0 text-muted" />
          {/if}

          <div class="min-w-0">
            <div class="truncate text-sm font-medium text-ink" title={selectedFile?.name ?? ''}>
              {selectedFile ? selectedFile.name : 'Seret & lepas foto biji kopi ke sini'}
            </div>
            <div class="text-xs text-muted">
              {selectedFile
                ? `${(selectedFile.size / 1024).toFixed(1)} KB · Siap diinspeksi`
                : 'Format JPG / PNG / WebP · Latar putih disarankan (USK-Coffee)'}
            </div>
          </div>
        </div>

        <div class="flex shrink-0 items-center gap-2">
          <input
            bind:this={fileInputEl}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onchange={handleFileChange}
            class="sr-only"
            id="coffee-file-input"
          />
          <button
            type="button"
            onclick={() => fileInputEl?.click()}
            class="inline-flex min-h-[44px] md:min-h-[38px] items-center gap-1.5 rounded-[6px] bg-sheet px-3.5 text-[13px] font-medium text-ink transition-colors hover:bg-active-pill"
          >
            <Icon name="images" size={16} />
            <span>{selectedFile ? 'Ganti File' : 'Pilih Berkas'}</span>
          </button>
        </div>
      </div>

      <!-- Selector Mode + Run Button -->
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div class="flex flex-col gap-1">
          <span class="text-xs font-medium text-muted">Mode Segmentasi</span>
          <div
            role="radiogroup"
            aria-label="Mode segmentasi biji kopi"
            class="inline-flex flex-wrap gap-1 rounded-[6px] bg-raised p-1"
          >
            {#each MODE_OPTIONS as modeOpt (modeOpt.id)}
              {@const active = selectedMode === modeOpt.id}
              <button
                type="button"
                role="radio"
                aria-checked={active}
                title={modeOpt.hint}
                onclick={() => {
                  selectedMode = modeOpt.id;
                  // A result belongs to the mode that produced it; switching mode
                  // without re-running would label a stale single-bean result as batch.
                  result = null;
                  errorMsg = null;
                }}
                class="inline-flex min-h-[44px] md:min-h-[34px] items-center gap-1.5 rounded-[4px] px-3 text-xs font-medium transition-colors {active
                  ? 'bg-active-pill text-ink'
                  : 'text-muted hover:text-ink'}"
              >
                <Icon name={modeOpt.icon} size={16} />
                <span>{modeOpt.label}</span>
              </button>
            {/each}
          </div>
        </div>

        <button
          type="button"
          disabled={!selectedFile || inspecting}
          onclick={runInspectionForFile}
          class="inline-flex min-h-[44px] md:min-h-[40px] items-center gap-2 rounded-[6px] bg-ink px-4 text-xs sm:text-[13px] font-medium text-sheet transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-45"
        >
          <Icon name="play" size={16} />
          <span>{inspecting ? 'Memproses...' : 'Jalankan Inspeksi'}</span>
        </button>
      </div>
    </div>

    <!-- 1-Klik Sampel Bawaan -->
    <div class="flex flex-col gap-2.5">
      <div>
        <h2 class="text-sm font-semibold text-ink">1-Klik Sampel Uji Bawaan</h2>
        <p class="text-[13px] text-muted">
          Langsung uji pipeline pada contoh citra Single USK-Coffee &amp; Multi-Biji Watershed.
        </p>
      </div>

      {#if samplesLoading}
        <div class="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {#each [1, 2, 3, 4] as item (item)}
            <div class="h-14 rounded-[6px] skeleton-shimmer"></div>
          {/each}
        </div>
      {:else}
        <div class="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {#each samples as sample (sample.id)}
            {@const isCurrent = activeSampleId === sample.id && result !== null}
            <button
              type="button"
              disabled={inspecting}
              onclick={() => runSampleInspection(sample)}
              class="flex min-h-[54px] items-center gap-2.5 rounded-[6px] px-3 py-2 text-left transition-colors disabled:opacity-50 {isCurrent
                ? 'bg-active-pill text-ink ring-1 ring-ink'
                : 'bg-raised hover:bg-hover-pill'}"
            >
              <img
                src={sample.url}
                alt={sample.name}
                class="h-9 w-9 shrink-0 rounded-[4px] bg-white object-contain"
              />
              <div class="min-w-0 flex-1">
                <div class="truncate text-[13px] font-medium text-ink">{sample.name}</div>
                <div class="truncate text-xs text-muted">
                  {sample.mode_hint === 'batch' ? 'Batch Watershed' : 'Single Lab+Dilasi'}
                </div>
              </div>
            </button>
          {/each}
        </div>
      {/if}
    </div>
  </section>

  <!-- Error banner -->
  {#if errorMsg}
    <div
      role="alert"
      class="flex flex-wrap items-center justify-between gap-3 rounded-[8px] border border-defect/30 bg-defect-bg px-4 py-3 text-xs text-defect-ink"
    >
      <div class="flex items-center gap-2">
        <Icon name="alert-triangle" size={20} />
        <span>{errorMsg}</span>
      </div>
      <button
        type="button"
        onclick={() => (selectedFile ? runInspectionForFile() : samples[0] && runSampleInspection(samples[0]))}
        class="inline-flex min-h-[38px] items-center gap-1.5 rounded-[6px] border border-defect/40 bg-sheet px-3 font-medium text-ink hover:bg-raised"
      >
        <Icon name="refresh-cw" size={16} />
        <span>Coba Lagi</span>
      </button>
    </div>
  {/if}

  <!-- Hasil Inspeksi atau Zero State -->
  {#if inspecting && !result}
    <div class="grid grid-cols-1 gap-6 lg:grid-cols-[1.15fr_1fr]">
      <StepViewer
        visuals={{ original_url: '', lab_url: '', mask_url: '', overlay_url: '' }}
        beans={[]}
        selectedBeanIndex={1}
        onSelectBean={() => {}}
        loading={true}
      />
      <div class="flex flex-col gap-4">
        <div class="h-44 rounded-[8px] skeleton-shimmer"></div>
        <div class="h-80 rounded-[8px] skeleton-shimmer"></div>
      </div>
    </div>
  {:else if result}
    <div class="grid grid-cols-1 gap-6 lg:grid-cols-[1.15fr_1fr]">
      <StepViewer
        visuals={result.visuals}
        beans={result.beans}
        {selectedBeanIndex}
        onSelectBean={(idx) => (selectedBeanIndex = idx)}
        loading={inspecting}
      />
      <BeanInspectorPanel
        {result}
        {selectedBeanIndex}
        onSelectBean={(idx) => (selectedBeanIndex = idx)}
      />
    </div>
  {:else}
    <section
      aria-label="Status siap inspeksi"
      class="flex flex-col items-center justify-center px-6 py-10 text-center"
    >
      <Icon name="scan-search" size={32} class="text-muted" />
      <h2 class="mt-3 text-base font-semibold text-ink">
        Belum ada citra yang diinspeksi
      </h2>
      <p class="prose-measure mt-1.5 text-sm text-muted">
        Unggah foto biji kopi dari perangkat Anda atau klik salah satu sampel bawaan di atas untuk memeriksa 4 tahap visual PCVK dan 49 nilai fitur ekstraksi.
      </p>
      {#if samples.length > 0}
        <button
          type="button"
          onclick={() => runSampleInspection(samples[0])}
          class="mt-5 inline-flex min-h-[44px] items-center gap-2 rounded-[6px] bg-ink px-4 text-xs sm:text-[13px] font-medium text-sheet transition-opacity hover:opacity-90"
        >
          <Icon name="play" size={16} />
          <span>Muat Sampel Pertama ({samples[0].name})</span>
        </button>
      {/if}
    </section>
  {/if}
</div>

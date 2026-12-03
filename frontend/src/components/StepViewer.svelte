<script lang="ts">
  import { CLASS_META } from '../lib/featureMeta';
  import type { BeanResult, InspectionVisuals } from '../lib/types';
  import Icon from './Icon.svelte';

  interface Props {
    visuals: InspectionVisuals;
    beans: BeanResult[];
    selectedBeanIndex: number;
    onSelectBean: (beanIndex: number) => void;
    loading?: boolean;
  }

  let {
    visuals,
    beans,
    selectedBeanIndex,
    onSelectBean,
    loading = false,
  }: Props = $props();

  type StageKey = 'original' | 'lab' | 'mask' | 'overlay';

  interface StageDef {
    key: StageKey;
    step: string;
    title: string;
    subtitle: string;
    urlKey: keyof InspectionVisuals;
  }

  const STAGES: StageDef[] = [
    {
      key: 'original',
      step: 'Tahap 1',
      title: 'Original (500×500)',
      subtitle: 'Letterbox aspect-preserving latar putih seragam',
      urlKey: 'original_url',
    },
    {
      key: 'lab',
      step: 'Tahap 2',
      title: 'CIE L*a*b*',
      subtitle: 'Transformasi ruang warna persepsi (Septiarini et al.)',
      urlKey: 'lab_url',
    },
    {
      key: 'mask',
      step: 'Tahap 3',
      title: 'Mask Segmentasi',
      subtitle: 'K-means (K=2) + Closing + Dilasi ROI / Watershed',
      urlKey: 'mask_url',
    },
    {
      key: 'overlay',
      step: 'Tahap 4',
      title: 'Overlay Deteksi',
      subtitle: 'Bounding box kelas mutu & indeks objek biji',
      urlKey: 'overlay_url',
    },
  ];

  let viewLayout = $state<'grid' | 'focus'>('grid');
  let activeStageKey = $state<StageKey>('overlay');
  let brokenImages = $state<Record<string, boolean>>({});
  let lightboxOpen = $state(false);
  let lightboxDialog = $state<HTMLDialogElement | null>(null);

  const activeStage = $derived(STAGES.find((s) => s.key === activeStageKey) ?? STAGES[3]);

  $effect(() => {
    visuals.original_url;
    visuals.lab_url;
    visuals.mask_url;
    visuals.overlay_url;
    brokenImages = {};
  });

  function openLightbox(stageKey: StageKey) {
    activeStageKey = stageKey;
    lightboxOpen = true;
    queueMicrotask(() => {
      lightboxDialog?.showModal();
    });
  }

  function closeLightbox() {
    lightboxDialog?.close();
    lightboxOpen = false;
  }

  function handleBackdropPointer(e: MouseEvent) {
    if (!lightboxDialog) return;
    const rect = lightboxDialog.getBoundingClientRect();
    const outside =
      e.clientX < rect.left ||
      e.clientX > rect.right ||
      e.clientY < rect.top ||
      e.clientY > rect.bottom;
    if (outside) closeLightbox();
  }
</script>

<section aria-labelledby="stage-viewer-heading" class="flex flex-col gap-4">
  <div class="flex flex-wrap items-center justify-between gap-3">
    <div>
      <h2 id="stage-viewer-heading" class="text-base font-semibold text-ink">
        4 Tahapan Visual Pipeline PCVK
      </h2>
      <p class="text-xs text-muted">
        Klik gambar untuk perbesar, atau klik kotak deteksi pada tahap akhir untuk memilih biji.
      </p>
    </div>

    <div
      role="tablist"
      aria-label="Tata letak penampil visual"
      class="inline-flex rounded-[6px] border border-border bg-raised p-0.5"
    >
      <button
        type="button"
        role="tab"
        aria-selected={viewLayout === 'grid'}
        onclick={() => (viewLayout = 'grid')}
        class="inline-flex min-h-[44px] md:min-h-[34px] items-center gap-1.5 rounded-[4px] px-3 text-xs font-medium transition-colors duration-150 {viewLayout ===
        'grid'
          ? 'bg-sheet text-ink border border-border'
          : 'text-muted hover:text-ink border border-transparent'}"
      >
        <Icon name="layers" size={16} />
        <span>Grid 4 Tahap</span>
      </button>
      <button
        type="button"
        role="tab"
        aria-selected={viewLayout === 'focus'}
        onclick={() => (viewLayout = 'focus')}
        class="inline-flex min-h-[44px] md:min-h-[34px] items-center gap-1.5 rounded-[4px] px-3 text-xs font-medium transition-colors duration-150 {viewLayout ===
        'focus'
          ? 'bg-sheet text-ink border border-border'
          : 'text-muted hover:text-ink border border-transparent'}"
      >
        <Icon name="eye" size={16} />
        <span>Fokus Stepper</span>
      </button>
    </div>
  </div>

  {#if loading}
    <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
      {#each STAGES as stage (stage.key)}
        <div class="flex flex-col gap-2 rounded-[8px] border border-border bg-sheet p-3">
          <div class="flex items-center justify-between">
            <span class="text-xs text-muted">{stage.step} · {stage.title}</span>
          </div>
          <div class="aspect-square w-full rounded-[6px] skeleton-shimmer"></div>
        </div>
      {/each}
    </div>
  {:else if viewLayout === 'grid'}
    <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
      {#each STAGES as stage (stage.key)}
        {@const imgSrc = visuals[stage.urlKey]}
        <article class="flex flex-col gap-2.5 rounded-[8px] border border-border bg-sheet p-3">
          <div class="flex items-start justify-between gap-2">
            <div class="min-w-0">
              <div class="text-xs font-medium text-muted">{stage.step}</div>
              <h3 class="truncate text-sm font-semibold text-ink">{stage.title}</h3>
              <p class="mt-0.5 truncate text-xs text-muted" title={stage.subtitle}>
                {stage.subtitle}
              </p>
            </div>
            <button
              type="button"
              onclick={() => openLightbox(stage.key)}
              aria-label={`Perbesar ${stage.title}`}
              class="inline-flex min-h-[44px] min-w-[44px] md:min-h-[34px] md:min-w-[34px] items-center justify-center rounded-[6px] border border-border bg-raised text-muted transition-colors hover:border-control hover:text-ink"
            >
              <Icon name="maximize-2" size={16} />
            </button>
          </div>

          <div class="specimen-mat relative aspect-square w-full overflow-hidden rounded-[6px] border border-stage-border">
            {#if imgSrc && !brokenImages[stage.key]}
              <img
                src={imgSrc}
                alt={`${stage.title}: ${stage.subtitle}`}
                class="h-full w-full object-contain"
                onerror={() => (brokenImages = { ...brokenImages, [stage.key]: true })}
              />
            {:else}
              <div class="flex h-full w-full flex-col items-center justify-center gap-2 p-4 text-center text-[#CFC6BC]">
                <Icon name="alert-circle" size={24} />
                <span class="text-xs">Citra tahap {stage.title} belum tersedia</span>
              </div>
            {/if}

            {#if stage.key === 'overlay' && beans.length > 0}
              <div class="pointer-events-none absolute inset-0">
                {#each beans as bean (bean.bean_index)}
                  {@const [bx, by, bw, bh] = bean.bbox}
                  {@const isSelected = bean.bean_index === selectedBeanIndex}
                  {@const meta = CLASS_META[bean.predicted_class]}
                  <button
                    type="button"
                    onclick={() => onSelectBean(bean.bean_index)}
                    aria-label={`Pilih biji #${bean.bean_index} (${bean.predicted_class})`}
                    class="pointer-events-auto absolute cursor-pointer rounded-[4px] transition-[border-color,outline-color] duration-150 focus-visible:ring-2 focus-visible:ring-white"
                    style="
                      left: {(bx / 500) * 100}%;
                      top: {(by / 500) * 100}%;
                      width: {(bw / 500) * 100}%;
                      height: {(bh / 500) * 100}%;
                      border: {isSelected ? '2px solid #FFFFFF' : '1.5px solid transparent'};
                      outline: {isSelected ? `2px solid ${meta.hexRaw}` : 'none'};
                      outline-offset: 1px;
                    "
                  ></button>
                {/each}
              </div>
            {/if}
          </div>
        </article>
      {/each}
    </div>
  {:else}
    <div class="flex flex-col gap-3 rounded-[8px] border border-border bg-sheet p-4">
      <div
        role="tablist"
        aria-label="Pilih tahapan visual"
        class="flex gap-2 overflow-x-auto border-b border-rule pb-2"
      >
        {#each STAGES as stage (stage.key)}
          {@const selected = activeStageKey === stage.key}
          <button
            type="button"
            role="tab"
            aria-selected={selected}
            onclick={() => (activeStageKey = stage.key)}
            class="relative min-h-[44px] md:min-h-[34px] shrink-0 whitespace-nowrap rounded-[6px] px-3 py-1.5 text-xs font-medium transition-colors duration-150 {selected
              ? 'bg-active-pill text-ink'
              : 'text-muted hover:bg-raised hover:text-ink'}"
          >
            <span class="mr-1 opacity-75">{stage.step}</span>
            <span>{stage.title}</span>
            {#if selected}
              <span
                class="absolute inset-x-2 -bottom-2 h-[2px] rounded-full bg-ink"
                aria-hidden="true"
              ></span>
            {/if}
          </button>
        {/each}
      </div>

      <div class="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 class="text-sm font-semibold text-ink">
            {activeStage.step} · {activeStage.title}
          </h3>
          <p class="text-xs text-muted">{activeStage.subtitle}</p>
        </div>
        <button
          type="button"
          onclick={() => openLightbox(activeStage.key)}
          class="inline-flex min-h-[44px] md:min-h-[34px] items-center gap-1.5 rounded-[6px] border border-border bg-raised px-3 text-xs font-medium text-ink transition-colors hover:border-control"
        >
          <Icon name="maximize-2" size={16} />
          <span>Perbesar</span>
        </button>
      </div>

      <div class="specimen-mat relative mx-auto aspect-square w-full max-w-[460px] overflow-hidden rounded-[6px] border border-stage-border">
        {#if visuals[activeStage.urlKey] && !brokenImages[activeStage.key]}
          <img
            src={visuals[activeStage.urlKey]}
            alt={`${activeStage.title}: ${activeStage.subtitle}`}
            class="h-full w-full object-contain"
            onerror={() => (brokenImages = { ...brokenImages, [activeStage.key]: true })}
          />
        {:else}
          <div class="flex h-full w-full flex-col items-center justify-center gap-2 p-4 text-center text-[#CFC6BC]">
            <Icon name="alert-circle" size={24} />
            <span class="text-xs">Citra tahap {activeStage.title} belum tersedia</span>
          </div>
        {/if}

        {#if activeStage.key === 'overlay' && beans.length > 0}
          <div class="pointer-events-none absolute inset-0">
            {#each beans as bean (bean.bean_index)}
              {@const [bx, by, bw, bh] = bean.bbox}
              {@const isSelected = bean.bean_index === selectedBeanIndex}
              {@const meta = CLASS_META[bean.predicted_class]}
              <button
                type="button"
                onclick={() => onSelectBean(bean.bean_index)}
                aria-label={`Pilih biji #${bean.bean_index} (${bean.predicted_class})`}
                class="pointer-events-auto absolute cursor-pointer rounded-[4px] transition-[border-color,outline-color] duration-150"
                style="
                  left: {(bx / 500) * 100}%;
                  top: {(by / 500) * 100}%;
                  width: {(bw / 500) * 100}%;
                  height: {(bh / 500) * 100}%;
                  border: {isSelected ? '2px solid #FFFFFF' : '1.5px solid transparent'};
                  outline: {isSelected ? `2px solid ${meta.hexRaw}` : 'none'};
                  outline-offset: 1px;
                "
              ></button>
            {/each}
          </div>
        {/if}
      </div>
    </div>
  {/if}
</section>

<dialog
  bind:this={lightboxDialog}
  aria-labelledby="lightbox-stage-title"
  onclose={() => (lightboxOpen = false)}
  onclick={handleBackdropPointer}
  class="m-auto w-[min(92vw,680px)] rounded-[12px] border border-border bg-sheet p-4 text-ink"
>
  {#if lightboxOpen}
    <div class="flex items-start justify-between gap-3 border-b border-rule pb-3">
      <div>
        <h2 id="lightbox-stage-title" class="text-base font-semibold text-ink">
          {activeStage.step} · {activeStage.title}
        </h2>
        <p class="text-xs text-muted">{activeStage.subtitle}</p>
      </div>
      <button
        type="button"
        onclick={closeLightbox}
        aria-label="Tutup pratinjau"
        class="inline-flex min-h-[44px] min-w-[44px] md:min-h-[36px] md:min-w-[36px] items-center justify-center rounded-[6px] border border-border bg-raised text-ink hover:bg-hover-pill"
      >
        <Icon name="x" size={20} />
      </button>
    </div>

    <div class="mt-3 flex gap-2 overflow-x-auto pb-1">
      {#each STAGES as st (st.key)}
        <button
          type="button"
          onclick={() => (activeStageKey = st.key)}
          class="min-h-[36px] shrink-0 rounded-[6px] px-2.5 py-1.5 text-xs font-medium {activeStageKey === st.key
            ? 'bg-active-pill text-ink'
            : 'bg-raised text-muted hover:text-ink'}"
        >
          {st.step} · {st.title}
        </button>
      {/each}
    </div>

    <div class="specimen-mat mt-3 aspect-square w-full overflow-hidden rounded-[8px] border border-stage-border">
      {#if visuals[activeStage.urlKey] && !brokenImages[activeStage.key]}
        <img
          src={visuals[activeStage.urlKey]}
          alt={activeStage.title}
          class="h-full w-full object-contain"
        />
      {:else}
        <div class="flex h-full w-full flex-col items-center justify-center gap-2 p-4 text-center text-[#CFC6BC]">
          <Icon name="alert-circle" size={24} />
          <span class="text-xs">Citra tahap {activeStage.title} belum tersedia</span>
        </div>
      {/if}
    </div>
  {/if}
</dialog>

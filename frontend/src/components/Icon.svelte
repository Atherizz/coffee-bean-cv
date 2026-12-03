<script lang="ts">
  export type IconName =
    | 'scan-search'
    | 'chart-column'
    | 'history'
    | 'upload'
    | 'images'
    | 'play'
    | 'layers'
    | 'focus'
    | 'sparkles'
    | 'refresh-cw'
    | 'trash-2'
    | 'search'
    | 'x'
    | 'arrow-up'
    | 'arrow-down'
    | 'arrow-up-down'
    | 'chevron-left'
    | 'chevron-right'
    | 'maximize-2'
    | 'check'
    | 'circle-check'
    | 'alert-triangle'
    | 'alert-circle'
    | 'info'
    | 'wifi-off'
    | 'database'
    | 'award'
    | 'eye'
    | 'sliders-horizontal';

  interface Props {
    name: IconName;
    size?: 16 | 20 | 24 | 32 | 40;
    class?: string;
    label?: string;
  }

  let { name, size = 20, class: className = '', label }: Props = $props();

  const ariaHidden = $derived(label ? undefined : true);
</script>

<svg
  xmlns="http://www.w3.org/2000/svg"
  width={size}
  height={size}
  viewBox="0 0 24 24"
  fill="none"
  stroke="currentColor"
  stroke-width="1.8"
  stroke-linecap="round"
  stroke-linejoin="round"
  class="shrink-0 {className}"
  aria-hidden={ariaHidden}
  aria-label={label}
  role={label ? 'img' : undefined}
>
  {#if name === 'scan-search'}
    <path d="M3 7V5a2 2 0 0 1 2-2h2m10 0h2a2 2 0 0 1 2 2v2m0 10v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2" />
    <circle cx="12" cy="12" r="3" />
    <path d="m16 16l-1.9-1.9" />
  {:else if name === 'chart-column'}
    <path d="M3 3v16a2 2 0 0 0 2 2h16m-3-4V9m-5 8V5M8 17v-3" />
  {:else if name === 'history'}
    <path d="M3 12a9 9 0 1 0 9-9a9.75 9.75 0 0 0-6.74 2.74L3 8" />
    <path d="M3 3v5h5m4-1v5l4 2" />
  {:else if name === 'upload'}
    <path d="M12 3v12m5-7l-5-5l-5 5m14 7v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
  {:else if name === 'images'}
    <path d="m22 11l-1.296-1.296a2.4 2.4 0 0 0-3.408 0L11 16" />
    <path d="M4 8a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2" />
    <circle cx="13" cy="7" r="1" />
    <rect width="14" height="14" x="8" y="2" rx="2" />
  {:else if name === 'play'}
    <path d="M5 5a2 2 0 0 1 3.008-1.728l11.997 6.998a2 2 0 0 1 .003 3.458l-12 7A2 2 0 0 1 5 19z" />
  {:else if name === 'layers'}
    <path d="M12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83z" />
    <path d="M2 12a1 1 0 0 0 .58.91l8.6 3.91a2 2 0 0 0 1.65 0l8.58-3.9A1 1 0 0 0 22 12" />
    <path d="M2 17a1 1 0 0 0 .58.91l8.6 3.91a2 2 0 0 0 1.65 0l8.58-3.9A1 1 0 0 0 22 17" />
  {:else if name === 'focus'}
    <circle cx="12" cy="12" r="3" />
    <path d="M3 7V5a2 2 0 0 1 2-2h2m10 0h2a2 2 0 0 1 2 2v2m0 10v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2" />
  {:else if name === 'sparkles'}
    <path d="M11.017 2.814a1 1 0 0 1 1.966 0l1.051 5.558a2 2 0 0 0 1.594 1.594l5.558 1.051a1 1 0 0 1 0 1.966l-5.558 1.051a2 2 0 0 0-1.594 1.594l-1.051 5.558a1 1 0 0 1-1.966 0l-1.051-5.558a2 2 0 0 0-1.594-1.594l-5.558-1.051a1 1 0 0 1 0-1.966l5.558-1.051a2 2 0 0 0 1.594-1.594zM20 2v4m2-2h-4" />
    <circle cx="4" cy="20" r="2" />
  {:else if name === 'refresh-cw'}
    <path d="M3 12a9 9 0 0 1 9-9a9.75 9.75 0 0 1 6.74 2.74L21 8" />
    <path d="M21 3v5h-5m5 4a9 9 0 0 1-9 9a9.75 9.75 0 0 1-6.74-2.74L3 16" />
    <path d="M8 16H3v5" />
  {:else if name === 'trash-2'}
    <path d="M10 11v6m4-6v6m5-11v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6M3 6h18M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
  {:else if name === 'search'}
    <path d="m21 21l-4.34-4.34" />
    <circle cx="11" cy="11" r="8" />
  {:else if name === 'x'}
    <path d="M18 6L6 18M6 6l12 12" />
  {:else if name === 'arrow-up'}
    <path d="m5 12l7-7l7 7m-7 7V5" />
  {:else if name === 'arrow-down'}
    <path d="M12 5v14m7-7l-7 7l-7-7" />
  {:else if name === 'arrow-up-down'}
    <path d="m21 16l-4 4l-4-4m4 4V4M3 8l4-4l4 4M7 4v16" />
  {:else if name === 'chevron-left'}
    <path d="m15 18l-6-6l6-6" />
  {:else if name === 'chevron-right'}
    <path d="m9 18l6-6l-6-6" />
  {:else if name === 'maximize-2'}
    <path d="M15 3h6v6m0-6l-7 7M3 21l7-7m-1 7H3v-6" />
  {:else if name === 'check'}
    <path d="M20 6L9 17l-5-5" />
  {:else if name === 'circle-check'}
    <circle cx="12" cy="12" r="10" />
    <path d="m16 9l-5.5 5.5L8 12" />
  {:else if name === 'alert-triangle'}
    <path d="m21.73 18l-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3M12 9v4m0 4h.01" />
  {:else if name === 'alert-circle'}
    <circle cx="12" cy="12" r="10" />
    <path d="M12 8v4m0 4h.01" />
  {:else if name === 'info'}
    <circle cx="12" cy="12" r="10" />
    <path d="M12 16v-4m0-4h.01" />
  {:else if name === 'wifi-off'}
    <path d="M12 20h.01M8.5 16.429a5 5 0 0 1 7 0M5 12.859a10 10 0 0 1 5.17-2.69m8.83 2.69a10 10 0 0 0-2.007-1.523M2 8.82a15 15 0 0 1 4.177-2.643M22 8.82a15 15 0 0 0-11.288-3.764M2 2l20 20" />
  {:else if name === 'database'}
    <ellipse cx="12" cy="5" rx="9" ry="3" />
    <path d="M3 5v14a9 3 0 0 0 18 0V5" />
    <path d="M3 12a9 3 0 0 0 18 0" />
  {:else if name === 'award'}
    <path d="m15.477 12.89l1.515 8.526a.5.5 0 0 1-.81.47l-3.58-2.687a1 1 0 0 0-1.197 0l-3.586 2.686a.5.5 0 0 1-.81-.469l1.514-8.526" />
    <circle cx="12" cy="8" r="6" />
  {:else if name === 'eye'}
    <path d="M2.062 12.348a1 1 0 0 1 0-.696a10.75 10.75 0 0 1 19.876 0a1 1 0 0 1 0 .696a10.75 10.75 0 0 1-19.876 0" />
    <circle cx="12" cy="12" r="3" />
  {:else if name === 'sliders-horizontal'}
    <path d="M10 5H3m9 14H3M14 3v4m2 10v4m5-9h-9m9 7h-5m5-14h-7m-6 5v4m0-2H3" />
  {/if}
</svg>

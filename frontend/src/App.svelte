<script lang="ts">
  import { onMount } from 'svelte';
  import Icon from './components/Icon.svelte';
  import {
    fetchHealth,
    getPreferredDataMode,
    setPreferredDataMode,
    type DataSourceMode,
  } from './lib/api';
  import type { AppRoute, HealthResponse } from './lib/types';
  import Benchmark from './routes/Benchmark.svelte';
  import History from './routes/History.svelte';
  import Inspector from './routes/Inspector.svelte';

  function resolveRouteFromPath(pathname: string): AppRoute {
    if (pathname.startsWith('/benchmark')) return 'benchmark';
    if (pathname.startsWith('/history')) return 'history';
    return 'inspector';
  }

  let currentRoute = $state<AppRoute>(resolveRouteFromPath(window.location.pathname));
  let health = $state<HealthResponse | null>(null);
  let backendReachable = $state(false);
  let checkingHealth = $state(true);
  let dataMode = $state<DataSourceMode>(getPreferredDataMode());

  const NAV_ITEMS: Array<{
    id: AppRoute;
    path: string;
    label: string;
    icon: 'scan-search' | 'chart-column' | 'history';
  }> = [
    { id: 'inspector', path: '/', label: 'Inspector', icon: 'scan-search' },
    { id: 'benchmark', path: '/benchmark', label: 'Benchmark', icon: 'chart-column' },
    { id: 'history', path: '/history', label: 'History', icon: 'history' },
  ];

  function navigate(route: AppRoute) {
    currentRoute = route;
    const targetPath = NAV_ITEMS.find((n) => n.id === route)?.path ?? '/';
    if (window.location.pathname !== targetPath) {
      window.history.pushState({}, '', targetPath);
    }
  }

  async function refreshHealth() {
    checkingHealth = true;
    try {
      const res = await fetchHealth();
      health = res.data;
      backendReachable = res.backendReachable;
    } finally {
      checkingHealth = false;
    }
  }

  function toggleSourceMode() {
    const next: DataSourceMode = dataMode === 'auto' ? 'local-preview' : 'auto';
    dataMode = next;
    setPreferredDataMode(next);
    refreshHealth();
  }

  onMount(() => {
    refreshHealth();
    const onPop = () => {
      currentRoute = resolveRouteFromPath(window.location.pathname);
    };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  });
</script>

<!-- Warm Parchment Outer Frame (Opsi A — Top Frame Bar + Framed Sheet) -->
<div class="min-h-dvh bg-frame pb-[env(safe-area-inset-bottom)]">
  <header class="mx-auto flex max-w-[1440px] flex-col gap-2 px-4 py-2.5 md:flex-row md:items-center md:justify-between md:px-5 md:py-2">
    <!-- Row 1 on mobile: Brand + Connection Status -->
    <div class="flex items-center justify-between gap-3">
      <a
        href="/"
        onclick={(e) => {
          e.preventDefault();
          navigate('inspector');
        }}
        class="flex min-h-[40px] items-center gap-2.5 rounded-[6px] text-ink no-underline"
      >
        <svg
          width="24"
          height="24"
          viewBox="0 0 24 24"
          fill="none"
          aria-hidden="true"
          class="shrink-0 text-ink"
        >
          <circle cx="12" cy="12" r="9" stroke="currentColor" stroke-width="2" />
          <path d="M12 3c-2.2 4.5-2.2 13.5 0 18" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" />
        </svg>
        <div class="leading-tight">
          <div class="text-sm font-semibold tracking-tight text-ink">KopiScope CV</div>
          <div class="hidden text-[11px] font-medium text-muted sm:block">
            USK-Coffee · Septiarini et al.
          </div>
        </div>
      </a>

      <!-- Mobile status pill -->
      <div class="flex items-center gap-1.5 md:hidden">
        <button
          type="button"
          onclick={toggleSourceMode}
          title="Klik untuk beralih antara Auto API FastAPI dan Mode Preview Lokal"
          class="inline-flex min-h-[40px] items-center gap-2 rounded-full border border-border bg-sheet px-3 text-xs font-medium text-ink"
        >
          {#if checkingHealth}
            <span class="h-2 w-2 rounded-full bg-control" aria-hidden="true"></span>
            <span class="text-muted">Memeriksa...</span>
          {:else if backendReachable && health && !health.is_mock}
            <span class="h-2 w-2 rounded-full bg-premium" aria-hidden="true"></span>
            <span>Real Model</span>
          {:else if backendReachable && health?.is_mock}
            <span class="h-2 w-2 rounded-full bg-peaberry" aria-hidden="true"></span>
            <span>Mock Model</span>
          {:else}
            <Icon name="wifi-off" size={16} class="text-muted" />
            <span>Preview Lokal</span>
          {/if}
        </button>
      </div>
    </div>

    <!-- Navigation Tabs -->
    <nav aria-label="Navigasi utama" class="grid grid-cols-3 gap-1 md:flex md:items-center md:gap-1.5">
      {#each NAV_ITEMS as nav (nav.id)}
        {@const active = currentRoute === nav.id}
        <a
          href={nav.path}
          aria-current={active ? 'page' : undefined}
          onclick={(e) => {
            e.preventDefault();
            navigate(nav.id);
          }}
          class="relative inline-flex min-h-[44px] md:min-h-[36px] items-center justify-center gap-2 rounded-full px-3 text-xs sm:text-[13px] font-medium no-underline transition-colors duration-150 {active
            ? 'bg-active-pill text-ink'
            : 'text-muted hover:bg-hover-pill hover:text-ink'}"
        >
          <Icon name={nav.icon} size={16} />
          <span>{nav.label}</span>
          {#if active}
            <span
              class="absolute inset-x-4 bottom-1 h-[2px] rounded-full bg-ink"
              aria-hidden="true"
            ></span>
          {/if}
        </a>
      {/each}
    </nav>

    <!-- Desktop status pill -->
    <div class="hidden items-center gap-2 md:flex">
      <button
        type="button"
        onclick={toggleSourceMode}
        title="Klik untuk beralih antara Auto API FastAPI dan Mode Preview Lokal"
        class="inline-flex min-h-[36px] items-center gap-2 rounded-full border border-border bg-sheet px-3 text-xs font-medium text-ink transition-colors hover:border-control"
      >
        {#if checkingHealth}
          <span class="h-2 w-2 rounded-full bg-control" aria-hidden="true"></span>
          <span class="text-muted">Memeriksa API...</span>
        {:else if backendReachable && health && !health.is_mock}
          <span class="h-2 w-2 rounded-full bg-premium" aria-hidden="true"></span>
          <span>API Online · Real Model</span>
        {:else if backendReachable && health?.is_mock}
          <span class="h-2 w-2 rounded-full bg-peaberry" aria-hidden="true"></span>
          <span>API Online · Mock Model</span>
        {:else}
          <Icon name="wifi-off" size={16} class="text-muted" />
          <span>Preview Lokal</span>
        {/if}
      </button>

      {#if !backendReachable && dataMode === 'auto'}
        <button
          type="button"
          onclick={refreshHealth}
          aria-label="Coba hubungkan kembali ke backend FastAPI"
          title="Hubungkan ulang ke FastAPI (127.0.0.1:8000)"
          class="inline-flex min-h-[36px] min-w-[36px] items-center justify-center rounded-full border border-border bg-sheet text-muted transition-colors hover:border-control hover:text-ink"
        >
          <Icon name="refresh-cw" size={16} />
        </button>
      {/if}
    </div>
  </header>

  <!-- Main Alabaster Sheet -->
  <main class="mx-auto max-w-[1440px] px-4 pb-4 md:px-3 md:pb-3">
    <div class="rounded-[16px] border border-border bg-sheet p-4 sm:p-6">
      {#if currentRoute === 'inspector'}
        <Inspector onStatusRefresh={refreshHealth} />
      {:else if currentRoute === 'benchmark'}
        <Benchmark />
      {:else}
        <History onNavigateInspector={() => navigate('inspector')} />
      {/if}
    </div>
  </main>
</div>

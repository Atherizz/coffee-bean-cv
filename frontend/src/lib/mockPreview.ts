import {
  ALL_49_FEATURE_NAMES,
  CLASS_META,
  COLOR_FEATURE_NAMES,
  SHAPE_FEATURE_NAMES,
  TEXTURE_FEATURE_NAMES,
} from './featureMeta';
import type {
  BeanClass,
  BeanResult,
  BenchmarkReport,
  GroupedFeatures,
  HealthResponse,
  HistorySummary,
  InspectMode,
  InspectionResult,
  SampleItem,
  UsedMode,
} from './types';

interface BeanShapeSpec {
  bean_index: number;
  cx: number;
  cy: number;
  rx: number;
  ry: number;
  angleDeg: number;
  predicted_class: BeanClass;
  confidence: number;
  probabilities: Record<BeanClass, number>;
  seed: number;
}

const HISTORY_STORAGE_KEY = 'kopiscope_mock_history_v1';

const BEAN_PRESETS: Record<string, {
  name: string;
  filename: string;
  mode_hint: InspectMode;
  description: string;
  expected_class: BeanClass | 'Mixed';
  beans: BeanShapeSpec[];
}> = {
  sample_premium_01: {
    name: 'USK Premium #042',
    filename: 'usk_premium_042.jpg',
    mode_hint: 'single',
    description: 'Biji tunggal Arabika simetris utuh dengan alur tengah tegas.',
    expected_class: 'Premium',
    beans: [
      {
        bean_index: 1,
        cx: 250,
        cy: 250,
        rx: 92,
        ry: 132,
        angleDeg: -14,
        predicted_class: 'Premium',
        confidence: 0.964,
        probabilities: { Premium: 0.964, Peaberry: 0.025, Defect: 0.011 },
        seed: 101,
      },
    ],
  },
  sample_peaberry_01: {
    name: 'USK Peaberry #019',
    filename: 'usk_peaberry_019.jpg',
    mode_hint: 'single',
    description: 'Biji lanang bulat kompak dengan nilai circularity tinggi.',
    expected_class: 'Peaberry',
    beans: [
      {
        bean_index: 1,
        cx: 252,
        cy: 248,
        rx: 94,
        ry: 105,
        angleDeg: 8,
        predicted_class: 'Peaberry',
        confidence: 0.942,
        probabilities: { Peaberry: 0.942, Premium: 0.047, Defect: 0.011 },
        seed: 204,
      },
    ],
  },
  sample_defect_01: {
    name: 'USK Defect #008',
    filename: 'usk_defect_008.jpg',
    mode_hint: 'single',
    description: 'Biji cacat dengan bercak gelap tidak homogen dan kontur tergerus.',
    expected_class: 'Defect',
    beans: [
      {
        bean_index: 1,
        cx: 248,
        cy: 254,
        rx: 82,
        ry: 118,
        angleDeg: 23,
        predicted_class: 'Defect',
        confidence: 0.978,
        probabilities: { Defect: 0.978, Premium: 0.014, Peaberry: 0.008 },
        seed: 309,
      },
    ],
  },
  sample_batch_mixed: {
    name: 'Batch Multi-Biji (5 Biji)',
    filename: 'batch_mixed_5beans.jpg',
    mode_hint: 'batch',
    description: 'Uji Watershed pemisahan multi-biji: campuran Premium, Peaberry, dan Defect.',
    expected_class: 'Mixed',
    beans: [
      {
        bean_index: 1,
        cx: 132,
        cy: 148,
        rx: 52,
        ry: 74,
        angleDeg: -22,
        predicted_class: 'Premium',
        confidence: 0.951,
        probabilities: { Premium: 0.951, Peaberry: 0.036, Defect: 0.013 },
        seed: 411,
      },
      {
        bean_index: 2,
        cx: 355,
        cy: 135,
        rx: 56,
        ry: 62,
        angleDeg: 10,
        predicted_class: 'Peaberry',
        confidence: 0.918,
        probabilities: { Peaberry: 0.918, Premium: 0.068, Defect: 0.014 },
        seed: 412,
      },
      {
        bean_index: 3,
        cx: 246,
        cy: 262,
        rx: 50,
        ry: 70,
        angleDeg: 18,
        predicted_class: 'Defect',
        confidence: 0.969,
        probabilities: { Defect: 0.969, Premium: 0.021, Peaberry: 0.01 },
        seed: 413,
      },
      {
        bean_index: 4,
        cx: 145,
        cy: 368,
        rx: 53,
        ry: 76,
        angleDeg: 12,
        predicted_class: 'Premium',
        confidence: 0.934,
        probabilities: { Premium: 0.934, Peaberry: 0.049, Defect: 0.017 },
        seed: 414,
      },
      {
        bean_index: 5,
        cx: 358,
        cy: 356,
        rx: 54,
        ry: 60,
        angleDeg: -8,
        predicted_class: 'Peaberry',
        confidence: 0.892,
        probabilities: { Peaberry: 0.892, Premium: 0.088, Defect: 0.02 },
        seed: 415,
      },
    ],
  },
};

function seededNoise(seed: number, offset: number): number {
  const x = Math.sin(seed * 12.9898 + offset * 78.233) * 43758.5453;
  return x - Math.floor(x);
}

function generateMock49Features(spec: BeanShapeSpec): GroupedFeatures {
  const isDefect = spec.predicted_class === 'Defect';
  const isPeaberry = spec.predicted_class === 'Peaberry';

  const baseR = isDefect ? 96 : isPeaberry ? 148 : 158;
  const baseG = isDefect ? 84 : isPeaberry ? 142 : 151;
  const baseB = isDefect ? 74 : isPeaberry ? 116 : 124;

  const flat: Record<string, number> = {
    rgb_r_mean: baseR + seededNoise(spec.seed, 1) * 9,
    rgb_g_mean: baseG + seededNoise(spec.seed, 2) * 8,
    rgb_b_mean: baseB + seededNoise(spec.seed, 3) * 8,
    rgb_r_std: (isDefect ? 28.4 : 16.2) + seededNoise(spec.seed, 4) * 3.5,
    rgb_g_std: (isDefect ? 25.1 : 14.8) + seededNoise(spec.seed, 5) * 3.1,
    rgb_b_std: (isDefect ? 22.8 : 13.5) + seededNoise(spec.seed, 6) * 2.8,

    hsv_h_mean: (isDefect ? 22.4 : 34.2) + seededNoise(spec.seed, 7) * 4,
    hsv_s_mean: (isDefect ? 68.5 : 54.0) + seededNoise(spec.seed, 8) * 6,
    hsv_v_mean: (isDefect ? 102.0 : 164.0) + seededNoise(spec.seed, 9) * 9,
    hsv_h_std: (isDefect ? 14.8 : 7.4) + seededNoise(spec.seed, 10) * 2.2,
    hsv_s_std: (isDefect ? 24.5 : 15.1) + seededNoise(spec.seed, 11) * 3,
    hsv_v_std: (isDefect ? 31.2 : 17.8) + seededNoise(spec.seed, 12) * 3.5,

    lab_l_mean: (isDefect ? 96.4 : 148.2) + seededNoise(spec.seed, 13) * 8,
    lab_a_mean: (isDefect ? 131.5 : 126.4) + seededNoise(spec.seed, 14) * 2.5,
    lab_b_mean: (isDefect ? 137.2 : 144.8) + seededNoise(spec.seed, 15) * 3.0,
    lab_l_std: (isDefect ? 22.6 : 12.1) + seededNoise(spec.seed, 16) * 2.4,
    lab_a_std: (isDefect ? 5.1 : 2.9) + seededNoise(spec.seed, 17) * 0.9,
    lab_b_std: (isDefect ? 8.3 : 4.6) + seededNoise(spec.seed, 18) * 1.4,
  };

  const angles = [0, 45, 90, 135];
  angles.forEach((deg, idx) => {
    const jitter = seededNoise(spec.seed, 20 + idx) * 0.04;
    flat[`contrast_deg${deg}`] = (isDefect ? 142.5 : 58.2) + idx * 4.2 + jitter * 120;
    flat[`dissimilarity_deg${deg}`] = (isDefect ? 6.84 : 3.42) + idx * 0.18 + jitter * 5;
    flat[`homogeneity_deg${deg}`] = (isDefect ? 0.312 : 0.486) - idx * 0.011 + jitter;
    flat[`energy_deg${deg}`] = (isDefect ? 0.088 : 0.146) + jitter * 0.25;
    flat[`correlation_deg${deg}`] = (isDefect ? 0.874 : 0.958) - idx * 0.004 + jitter * 0.1;
    flat[`ASM_deg${deg}`] = Number((flat[`energy_deg${deg}`] ** 2).toFixed(5));
  });

  flat.gray_mean = (isDefect ? 88.2 : 149.4) + seededNoise(spec.seed, 30) * 6;
  flat.gray_std = (isDefect ? 26.7 : 15.2) + seededNoise(spec.seed, 31) * 2.5;

  const area = Math.PI * spec.rx * spec.ry * (isDefect ? 0.88 : 0.98);
  const perimeter =
    Math.PI * (3 * (spec.rx + spec.ry) - Math.sqrt((3 * spec.rx + spec.ry) * (spec.rx + 3 * spec.ry))) *
    (isDefect ? 1.14 : 1.02);
  const circularity = Math.min(0.99, (4 * Math.PI * area) / (perimeter * perimeter));
  const major = Math.max(spec.rx, spec.ry);
  const minor = Math.min(spec.rx, spec.ry);
  const eccentricity = Math.sqrt(Math.max(0.01, 1 - (minor * minor) / (major * major)));
  const solidity = isDefect ? 0.892 : isPeaberry ? 0.984 : 0.974;

  flat.area = area;
  flat.perimeter = perimeter;
  flat.circularity = circularity;
  flat.eccentricity = eccentricity;
  flat.solidity = solidity;

  const color: Record<string, number> = {};
  const texture: Record<string, number> = {};
  const shape: Record<string, number> = {};

  for (const key of COLOR_FEATURE_NAMES) color[key] = Number(flat[key].toFixed(3));
  for (const key of TEXTURE_FEATURE_NAMES) texture[key] = Number(flat[key].toFixed(4));
  for (const key of SHAPE_FEATURE_NAMES) shape[key] = Number(flat[key].toFixed(4));

  void ALL_49_FEATURE_NAMES;
  return { color, texture, shape };
}

function encodeSvgDataUrl(svg: string): string {
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

function drawBeanShapesSvg(
  beans: BeanShapeSpec[],
  stage: 'original' | 'lab' | 'mask' | 'overlay',
): string {
  const bg =
    stage === 'mask'
      ? '#09090B'
      : stage === 'lab'
        ? '#8B8792'
        : '#FFFFFF';

  const beanLayers = beans
    .map((b) => {
      const x = Math.round(b.cx - b.rx - 10);
      const y = Math.round(b.cy - b.ry - 10);
      const w = Math.round((b.rx + 10) * 2);
      const h = Math.round((b.ry + 10) * 2);
      const isDefect = b.predicted_class === 'Defect';
      const isPeaberry = b.predicted_class === 'Peaberry';
      const meta = CLASS_META[b.predicted_class];

      if (stage === 'mask') {
        return `
          <g transform="rotate(${b.angleDeg} ${b.cx} ${b.cy})">
            <ellipse cx="${b.cx}" cy="${b.cy}" rx="${b.rx}" ry="${b.ry}" fill="#FFFFFF" />
            ${isDefect ? `<circle cx="${b.cx + b.rx * 0.28}" cy="${b.cy - b.ry * 0.22}" r="${b.rx * 0.24}" fill="#09090B" />` : ''}
          </g>
        `;
      }

      if (stage === 'lab') {
        const labFill = isDefect ? '#2FD0A8' : isPeaberry ? '#D9538F' : '#C874D9';
        const labCore = isDefect ? '#19947A' : '#8D36A6';
        return `
          <g transform="rotate(${b.angleDeg} ${b.cx} ${b.cy})">
            <ellipse cx="${b.cx}" cy="${b.cy}" rx="${b.rx}" ry="${b.ry}" fill="${labFill}" />
            <ellipse cx="${b.cx}" cy="${b.cy}" rx="${b.rx * 0.72}" ry="${b.ry * 0.78}" fill="${labCore}" opacity="0.65" />
            <path d="M ${b.cx - 4} ${b.cy - b.ry * 0.78} Q ${b.cx + 7} ${b.cy} ${b.cx - 3} ${b.cy + b.ry * 0.78}" stroke="#F6E05E" stroke-width="4" fill="none" />
          </g>
        `;
      }

      const bodyFill = isDefect ? '#5A4A3D' : isPeaberry ? '#9F976E' : '#A9A079';
      const bodyEdge = isDefect ? '#3B2E24' : '#7D7453';
      const creaseStroke = isDefect ? '#2A2018' : '#655D41';

      const beanDrawing = `
        <g transform="rotate(${b.angleDeg} ${b.cx} ${b.cy})">
          <ellipse cx="${b.cx}" cy="${b.cy}" rx="${b.rx}" ry="${b.ry}" fill="${bodyFill}" stroke="${bodyEdge}" stroke-width="3" />
          <ellipse cx="${b.cx - b.rx * 0.16}" cy="${b.cy - b.ry * 0.14}" rx="${b.rx * 0.56}" ry="${b.ry * 0.62}" fill="#C7BE96" opacity="${isDefect ? '0.18' : '0.36'}" />
          <path d="M ${b.cx - 3} ${b.cy - b.ry * 0.82} Q ${b.cx + (isPeaberry ? 4 : 11)} ${b.cy} ${b.cx - 2} ${b.cy + b.ry * 0.82}" stroke="${creaseStroke}" stroke-width="${isPeaberry ? '3.5' : '4.5'}" stroke-linecap="round" fill="none" />
          ${
            isDefect
              ? `<circle cx="${b.cx + b.rx * 0.25}" cy="${b.cy - b.ry * 0.25}" r="${b.rx * 0.28}" fill="#261D17" opacity="0.88" />
                 <circle cx="${b.cx - b.rx * 0.2}" cy="${b.cy + b.ry * 0.34}" r="${b.rx * 0.16}" fill="#33261E" opacity="0.82" />`
              : ''
          }
        </g>
      `;

      if (stage === 'original') return beanDrawing;

      const labelText = `#${b.bean_index} ${b.predicted_class} ${Math.round(b.confidence * 100)}%`;
      const pillW = Math.max(122, labelText.length * 7.8 + 14);
      const pillY = Math.max(6, y - 24);
      return `
        ${beanDrawing}
        <g>
          <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="${meta.hexRaw}" fill-opacity="0.09" stroke="${meta.hexRaw}" stroke-width="2.5" />
          <rect x="${x}" y="${pillY}" width="${pillW}" height="22" rx="4" fill="${meta.hexRaw}" />
          <text x="${x + 7}" y="${pillY + 15}" font-family="IBM Plex Mono, monospace" font-size="11.5" font-weight="600" fill="#FFFFFF">${labelText}</text>
        </g>
      `;
    })
    .join('');

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 500" width="500" height="500">
    <rect width="500" height="500" fill="${bg}" />
    ${beanLayers}
  </svg>`;

  return encodeSvgDataUrl(svg);
}

export function getMockSamples(): SampleItem[] {
  return Object.entries(BEAN_PRESETS).map(([id, preset]) => ({
    id,
    name: preset.name,
    filename: preset.filename,
    mode_hint: preset.mode_hint,
    description: preset.description,
    expected_class: preset.expected_class,
    url: drawBeanShapesSvg(preset.beans, 'original'),
  }));
}

export function getMockHealth(): HealthResponse {
  return {
    status: 'preview-local',
    model_loaded: true,
    is_mock: true,
    model_name: 'SVM (RBF) + All 49 Fitur [Preview Lokal]',
    classes: ['Defect', 'Peaberry', 'Premium'],
  };
}

function buildCountsAndPercentages(beans: BeanResult[]) {
  const counts: Record<BeanClass, number> = { Defect: 0, Peaberry: 0, Premium: 0 };
  for (const bean of beans) {
    counts[bean.predicted_class] += 1;
  }
  const total = Math.max(1, beans.length);
  const percentages: Record<BeanClass, number> = {
    Defect: Number(((counts.Defect / total) * 100).toFixed(1)),
    Peaberry: Number(((counts.Peaberry / total) * 100).toFixed(1)),
    Premium: Number(((counts.Premium / total) * 100).toFixed(1)),
  };
  return { counts, percentages };
}

async function synthesizeVisualsFromUploadedFile(
  file: File,
  mode: InspectMode,
): Promise<InspectionResult> {
  const bitmapUrl = URL.createObjectURL(file);
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Gagal membaca gambar lokal.'));
    el.src = bitmapUrl;
  });

  const size = 500;
  const scale = Math.min(size / img.width, size / img.height);
  const drawW = Math.round(img.width * scale);
  const drawH = Math.round(img.height * scale);
  const offsetX = Math.floor((size - drawW) / 2);
  const offsetY = Math.floor((size - drawH) / 2);

  // 1. Original (letterbox white 500x500)
  const origCanvas = document.createElement('canvas');
  origCanvas.width = size;
  origCanvas.height = size;
  const origCtx = origCanvas.getContext('2d')!;
  origCtx.fillStyle = '#FFFFFF';
  origCtx.fillRect(0, 0, size, size);
  origCtx.drawImage(img, offsetX, offsetY, drawW, drawH);
  const originalData = origCtx.getImageData(0, 0, size, size);

  // 2. Pseudo L*a*b* visualization & 3. Mask foreground
  const labCanvas = document.createElement('canvas');
  labCanvas.width = size;
  labCanvas.height = size;
  const labCtx = labCanvas.getContext('2d')!;
  const labImg = labCtx.createImageData(size, size);

  const maskCanvas = document.createElement('canvas');
  maskCanvas.width = size;
  maskCanvas.height = size;
  const maskCtx = maskCanvas.getContext('2d')!;
  const maskImg = maskCtx.createImageData(size, size);

  let minX = size;
  let minY = size;
  let maxX = 0;
  let maxY = 0;
  let fgCount = 0;
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;

  const src = originalData.data;
  for (let i = 0; i < src.length; i += 4) {
    const r = src[i];
    const g = src[i + 1];
    const b = src[i + 2];
    const luma = 0.299 * r + 0.587 * g + 0.114 * b;
    const chroma = Math.max(r, g, b) - Math.min(r, g, b);
    const isFg = luma < 228 || chroma > 28;

    const px = (i / 4) % size;
    const py = Math.floor(i / 4 / size);

    if (isFg) {
      fgCount += 1;
      sumR += r;
      sumG += g;
      sumB += b;
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
    }

    // L*a*b*-inspired false color mapping
    labImg.data[i] = Math.min(255, Math.max(0, Math.round(128 + (r - g) * 1.6)));
    labImg.data[i + 1] = Math.min(255, Math.max(0, Math.round(luma * 0.88)));
    labImg.data[i + 2] = Math.min(255, Math.max(0, Math.round(128 + (r + g - 2 * b) * 0.9)));
    labImg.data[i + 3] = 255;

    const mVal = isFg ? 255 : 10;
    maskImg.data[i] = mVal;
    maskImg.data[i + 1] = mVal;
    maskImg.data[i + 2] = mVal;
    maskImg.data[i + 3] = 255;
  }

  labCtx.putImageData(labImg, 0, 0);
  maskCtx.putImageData(maskImg, 0, 0);

  if (fgCount < 200) {
    minX = 140;
    minY = 120;
    maxX = 360;
    maxY = 380;
  }

  const bboxW = Math.max(40, maxX - minX);
  const bboxH = Math.max(40, maxY - minY);
  const aspect = Math.min(bboxW, bboxH) / Math.max(bboxW, bboxH);
  const avgLuma = fgCount > 0 ? (0.299 * sumR + 0.587 * sumG + 0.114 * sumB) / fgCount : 140;

  let predicted: BeanClass = 'Premium';
  if (avgLuma < 105) {
    predicted = 'Defect';
  } else if (aspect > 0.8) {
    predicted = 'Peaberry';
  }

  const modeUsed: UsedMode = mode === 'batch' ? 'batch' : 'single';
  const confidence = predicted === 'Defect' ? 0.93 : predicted === 'Peaberry' ? 0.9 : 0.94;
  const probs: Record<BeanClass, number> =
    predicted === 'Premium'
      ? { Premium: 0.94, Peaberry: 0.04, Defect: 0.02 }
      : predicted === 'Peaberry'
        ? { Peaberry: 0.9, Premium: 0.08, Defect: 0.02 }
        : { Defect: 0.93, Premium: 0.05, Peaberry: 0.02 };

  // 4. Overlay Canvas
  const overlayCanvas = document.createElement('canvas');
  overlayCanvas.width = size;
  overlayCanvas.height = size;
  const ovCtx = overlayCanvas.getContext('2d')!;
  ovCtx.drawImage(origCanvas, 0, 0);
  const meta = CLASS_META[predicted];
  ovCtx.strokeStyle = meta.hexRaw;
  ovCtx.lineWidth = 3;
  ovCtx.strokeRect(minX, minY, bboxW, bboxH);
  ovCtx.fillStyle = meta.hexRaw;
  const tagText = `#1 ${predicted} ${Math.round(confidence * 100)}%`;
  ovCtx.font = '600 12px "IBM Plex Mono", monospace';
  const tagW = ovCtx.measureText(tagText).width + 14;
  const tagY = Math.max(4, minY - 24);
  ovCtx.fillRect(minX, tagY, tagW, 22);
  ovCtx.fillStyle = '#FFFFFF';
  ovCtx.fillText(tagText, minX + 7, tagY + 15);

  URL.revokeObjectURL(bitmapUrl);

  const spec: BeanShapeSpec = {
    bean_index: 1,
    cx: Math.round((minX + maxX) / 2),
    cy: Math.round((minY + maxY) / 2),
    rx: Math.round(bboxW / 2),
    ry: Math.round(bboxH / 2),
    angleDeg: 0,
    predicted_class: predicted,
    confidence,
    probabilities: probs,
    seed: file.size % 997 + 17,
  };

  const bean: BeanResult = {
    bean_index: 1,
    bbox: [minX, minY, bboxW, bboxH],
    predicted_class: predicted,
    confidence,
    probabilities: probs,
    features: generateMock49Features(spec),
  };

  const { counts, percentages } = buildCountsAndPercentages([bean]);
  const created_at = new Date().toISOString();
  const id = `local-${Date.now()}`;

  const result: InspectionResult = {
    id,
    created_at,
    filename: file.name,
    mode_requested: mode,
    mode_used: modeUsed,
    model_name: 'SVM (RBF) + All 49 Fitur [Preview Lokal]',
    is_mock: true,
    inference_ms: 38.4,
    total_beans: 1,
    counts,
    percentages,
    visuals: {
      original_url: origCanvas.toDataURL('image/png'),
      lab_url: labCanvas.toDataURL('image/png'),
      mask_url: maskCanvas.toDataURL('image/png'),
      overlay_url: overlayCanvas.toDataURL('image/png'),
    },
    beans: [bean],
    source: 'local-preview',
  };

  saveLocalInspection(result);
  return result;
}

export async function runMockInspection(params: {
  file?: File;
  sampleId?: string;
  mode: InspectMode;
}): Promise<InspectionResult> {
  await new Promise((r) => setTimeout(r, 280));

  if (params.file) {
    return synthesizeVisualsFromUploadedFile(params.file, params.mode);
  }

  const preset = BEAN_PRESETS[params.sampleId ?? 'sample_premium_01'] ?? BEAN_PRESETS.sample_premium_01;
  const modeUsed: UsedMode =
    params.mode === 'single'
      ? 'single'
      : params.mode === 'batch'
        ? 'batch'
        : preset.beans.length > 1
          ? 'batch'
          : 'single';

  const activeSpecs = modeUsed === 'single' ? [preset.beans[0]] : preset.beans;

  const beans: BeanResult[] = activeSpecs.map((spec) => ({
    bean_index: spec.bean_index,
    bbox: [
      Math.round(spec.cx - spec.rx - 10),
      Math.round(spec.cy - spec.ry - 10),
      Math.round((spec.rx + 10) * 2),
      Math.round((spec.ry + 10) * 2),
    ],
    predicted_class: spec.predicted_class,
    confidence: spec.confidence,
    probabilities: spec.probabilities,
    features: generateMock49Features(spec),
  }));

  const { counts, percentages } = buildCountsAndPercentages(beans);
  const result: InspectionResult = {
    id: `local-${Date.now()}`,
    created_at: new Date().toISOString(),
    filename: preset.filename,
    mode_requested: params.mode,
    mode_used: modeUsed,
    model_name: 'SVM (RBF) + All 49 Fitur [Preview Lokal]',
    is_mock: true,
    inference_ms: modeUsed === 'batch' ? 64.2 : 31.8,
    total_beans: beans.length,
    counts,
    percentages,
    visuals: {
      original_url: drawBeanShapesSvg(activeSpecs, 'original'),
      lab_url: drawBeanShapesSvg(activeSpecs, 'lab'),
      mask_url: drawBeanShapesSvg(activeSpecs, 'mask'),
      overlay_url: drawBeanShapesSvg(activeSpecs, 'overlay'),
    },
    beans,
    source: 'local-preview',
  };

  saveLocalInspection(result);
  return result;
}

const DEFAULT_SEEDED_HISTORY_IDS = ['seed-101', 'seed-102', 'seed-103'] as const;

function getSeededInspections(): InspectionResult[] {
  const now = Date.now();
  const configs: Array<{ id: string; presetKey: keyof typeof BEAN_PRESETS; offsetMins: number }> = [
    { id: DEFAULT_SEEDED_HISTORY_IDS[0], presetKey: 'sample_batch_mixed', offsetMins: 18 },
    { id: DEFAULT_SEEDED_HISTORY_IDS[1], presetKey: 'sample_premium_01', offsetMins: 62 },
    { id: DEFAULT_SEEDED_HISTORY_IDS[2], presetKey: 'sample_defect_01', offsetMins: 145 },
  ];

  return configs.map(({ id, presetKey, offsetMins }) => {
    const preset = BEAN_PRESETS[presetKey];
    const beans: BeanResult[] = preset.beans.map((spec) => ({
      bean_index: spec.bean_index,
      bbox: [
        Math.round(spec.cx - spec.rx - 10),
        Math.round(spec.cy - spec.ry - 10),
        Math.round((spec.rx + 10) * 2),
        Math.round((spec.ry + 10) * 2),
      ],
      predicted_class: spec.predicted_class,
      confidence: spec.confidence,
      probabilities: spec.probabilities,
      features: generateMock49Features(spec),
    }));
    const { counts, percentages } = buildCountsAndPercentages(beans);
    return {
      id,
      created_at: new Date(now - offsetMins * 60_000).toISOString(),
      filename: preset.filename,
      mode_requested: preset.mode_hint,
      mode_used: preset.beans.length > 1 ? 'batch' : 'single',
      model_name: 'SVM (RBF) + All 49 Fitur [Preview Lokal]',
      is_mock: true,
      inference_ms: preset.beans.length > 1 ? 61.5 : 29.4,
      total_beans: beans.length,
      counts,
      percentages,
      visuals: {
        original_url: drawBeanShapesSvg(preset.beans, 'original'),
        lab_url: drawBeanShapesSvg(preset.beans, 'lab'),
        mask_url: drawBeanShapesSvg(preset.beans, 'mask'),
        overlay_url: drawBeanShapesSvg(preset.beans, 'overlay'),
      },
      beans,
      source: 'local-preview',
    };
  });
}

function readLocalInspections(): InspectionResult[] {
  try {
    const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) {
      const seeded = getSeededInspections();
      localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(seeded));
      return seeded;
    }
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return getSeededInspections();
  }
}

function saveLocalInspection(item: InspectionResult): void {
  try {
    const existing = readLocalInspections();
    const updated = [item, ...existing].slice(0, 30);
    localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(updated));
  } catch {
    // Ignore quota errors in preview mode
  }
}

export function getMockHistory(filters?: { mode?: string; label?: string }): HistorySummary[] {
  const all = readLocalInspections();
  return all
    .map(
      (item): HistorySummary => ({
        id: item.id,
        created_at: item.created_at,
        filename: item.filename,
        mode_requested: item.mode_requested,
        mode_used: item.mode_used,
        total_beans: item.total_beans,
        defect_count: item.counts.Defect,
        peaberry_count: item.counts.Peaberry,
        premium_count: item.counts.Premium,
        model_name: item.model_name,
        inference_ms: item.inference_ms,
        overlay_path: item.visuals.overlay_url,
        source: 'local-preview',
      }),
    )
    .filter((row) => {
      if (filters?.mode && filters.mode !== 'all' && row.mode_used !== filters.mode) {
        return false;
      }
      if (filters?.label && filters.label !== 'all') {
        const dominant = getDominantClass(row);
        if (dominant !== filters.label) return false;
      }
      return true;
    });
}

export function getDominantClass(row: Pick<HistorySummary, 'defect_count' | 'peaberry_count' | 'premium_count'>): BeanClass {
  if (row.premium_count >= row.peaberry_count && row.premium_count >= row.defect_count) return 'Premium';
  if (row.peaberry_count >= row.defect_count) return 'Peaberry';
  return 'Defect';
}

export function getMockHistoryDetail(id: string | number): InspectionResult | null {
  const all = readLocalInspections();
  return all.find((item) => String(item.id) === String(id)) ?? null;
}

export function deleteMockHistory(id: string | number): void {
  try {
    const filtered = readLocalInspections().filter((item) => String(item.id) !== String(id));
    localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(filtered));
  } catch {
    // Ignore storage error
  }
}

export function getMockBenchmark(): BenchmarkReport {
  return {
    is_mock: true,
    source: 'local-preview',
    dataset_summary: {
      name: 'USK-Coffee (3 Kelas Terpilih)',
      classes: ['Defect', 'Peaberry', 'Premium'],
      total_samples: 1500,
      per_class: { Defect: 500, Peaberry: 500, Premium: 500 },
      split: { train: 1050, val: 225, test: 225 },
    },
    winner: {
      name: 'SVM (RBF) + All Features',
      uses_pca: false,
      test_accuracy: 0.96,
      macro_f1: 0.96,
    },
    models: [
      {
        name: 'SVM (RBF)',
        variant: 'All Features',
        uses_pca: false,
        n_features: 49,
        cv_accuracy: 0.952,
        val_accuracy: 0.956,
        test_accuracy: 0.96,
        macro_precision: 0.96,
        macro_recall: 0.96,
        macro_f1: 0.96,
        roc_auc: 0.992,
        best_params: { C: 10, gamma: 'scale', kernel: 'rbf' },
        confusion_matrix: [
          [72, 1, 2],
          [1, 73, 1],
          [2, 2, 71],
        ],
        per_class: {
          Defect: { precision: 0.96, recall: 0.96, f1: 0.96, support: 75 },
          Peaberry: { precision: 0.961, recall: 0.973, f1: 0.967, support: 75 },
          Premium: { precision: 0.959, recall: 0.947, f1: 0.953, support: 75 },
        },
      },
      {
        name: 'SVM (RBF)',
        variant: 'PCA (95% Var)',
        uses_pca: true,
        n_features: 16,
        cv_accuracy: 0.938,
        val_accuracy: 0.942,
        test_accuracy: 0.947,
        macro_precision: 0.947,
        macro_recall: 0.947,
        macro_f1: 0.947,
        roc_auc: 0.986,
        best_params: { C: 10, gamma: 0.01, n_components: 16 },
        confusion_matrix: [
          [71, 2, 2],
          [1, 72, 2],
          [2, 3, 70],
        ],
        per_class: {
          Defect: { precision: 0.959, recall: 0.947, f1: 0.953, support: 75 },
          Peaberry: { precision: 0.935, recall: 0.96, f1: 0.947, support: 75 },
          Premium: { precision: 0.946, recall: 0.933, f1: 0.94, support: 75 },
        },
      },
      {
        name: 'Random Forest',
        variant: 'All Features',
        uses_pca: false,
        n_features: 49,
        cv_accuracy: 0.933,
        val_accuracy: 0.938,
        test_accuracy: 0.942,
        macro_precision: 0.943,
        macro_recall: 0.942,
        macro_f1: 0.942,
        roc_auc: 0.988,
        best_params: { n_estimators: 300, max_depth: 18 },
        confusion_matrix: [
          [71, 2, 2],
          [2, 71, 2],
          [2, 3, 70],
        ],
        per_class: {
          Defect: { precision: 0.947, recall: 0.947, f1: 0.947, support: 75 },
          Peaberry: { precision: 0.934, recall: 0.947, f1: 0.94, support: 75 },
          Premium: { precision: 0.946, recall: 0.933, f1: 0.94, support: 75 },
        },
      },
      {
        name: 'Random Forest',
        variant: 'PCA (95% Var)',
        uses_pca: true,
        n_features: 16,
        cv_accuracy: 0.905,
        val_accuracy: 0.911,
        test_accuracy: 0.916,
        macro_precision: 0.916,
        macro_recall: 0.916,
        macro_f1: 0.916,
        roc_auc: 0.974,
        best_params: { n_estimators: 200, max_depth: 14, n_components: 16 },
        confusion_matrix: [
          [69, 3, 3],
          [2, 69, 4],
          [3, 4, 68],
        ],
        per_class: {
          Defect: { precision: 0.932, recall: 0.92, f1: 0.926, support: 75 },
          Peaberry: { precision: 0.908, recall: 0.92, f1: 0.914, support: 75 },
          Premium: { precision: 0.907, recall: 0.907, f1: 0.907, support: 75 },
        },
      },
      {
        name: 'KNN',
        variant: 'All Features',
        uses_pca: false,
        n_features: 49,
        cv_accuracy: 0.892,
        val_accuracy: 0.898,
        test_accuracy: 0.907,
        macro_precision: 0.908,
        macro_recall: 0.907,
        macro_f1: 0.907,
        roc_auc: 0.961,
        best_params: { n_neighbors: 7, weights: 'distance', metric: 'euclidean' },
        confusion_matrix: [
          [68, 3, 4],
          [2, 69, 4],
          [4, 4, 67],
        ],
        per_class: {
          Defect: { precision: 0.919, recall: 0.907, f1: 0.913, support: 75 },
          Peaberry: { precision: 0.908, recall: 0.92, f1: 0.914, support: 75 },
          Premium: { precision: 0.893, recall: 0.893, f1: 0.893, support: 75 },
        },
      },
      {
        name: 'KNN',
        variant: 'PCA (95% Var)',
        uses_pca: true,
        n_features: 16,
        cv_accuracy: 0.901,
        val_accuracy: 0.907,
        test_accuracy: 0.911,
        macro_precision: 0.912,
        macro_recall: 0.911,
        macro_f1: 0.911,
        roc_auc: 0.966,
        best_params: { n_neighbors: 5, weights: 'distance', n_components: 16 },
        confusion_matrix: [
          [69, 3, 3],
          [2, 69, 4],
          [3, 5, 67],
        ],
        per_class: {
          Defect: { precision: 0.932, recall: 0.92, f1: 0.926, support: 75 },
          Peaberry: { precision: 0.896, recall: 0.92, f1: 0.908, support: 75 },
          Premium: { precision: 0.905, recall: 0.893, f1: 0.899, support: 75 },
        },
      },
      {
        name: 'LDA',
        variant: 'All Features',
        uses_pca: false,
        n_features: 49,
        cv_accuracy: 0.884,
        val_accuracy: 0.889,
        test_accuracy: 0.893,
        macro_precision: 0.894,
        macro_recall: 0.893,
        macro_f1: 0.893,
        roc_auc: 0.958,
        best_params: { solver: 'lsqr', shrinkage: 'auto' },
        confusion_matrix: [
          [67, 3, 5],
          [3, 68, 4],
          [4, 5, 66],
        ],
        per_class: {
          Defect: { precision: 0.905, recall: 0.893, f1: 0.899, support: 75 },
          Peaberry: { precision: 0.895, recall: 0.907, f1: 0.901, support: 75 },
          Premium: { precision: 0.88, recall: 0.88, f1: 0.88, support: 75 },
        },
      },
      {
        name: 'LDA',
        variant: 'PCA (95% Var)',
        uses_pca: true,
        n_features: 16,
        cv_accuracy: 0.871,
        val_accuracy: 0.876,
        test_accuracy: 0.88,
        macro_precision: 0.881,
        macro_recall: 0.88,
        macro_f1: 0.88,
        roc_auc: 0.951,
        best_params: { solver: 'svd', n_components: 16 },
        confusion_matrix: [
          [66, 4, 5],
          [3, 67, 5],
          [4, 6, 65],
        ],
        per_class: {
          Defect: { precision: 0.904, recall: 0.88, f1: 0.892, support: 75 },
          Peaberry: { precision: 0.87, recall: 0.893, f1: 0.882, support: 75 },
          Premium: { precision: 0.867, recall: 0.867, f1: 0.867, support: 75 },
        },
      },
    ],
    ablation: [
      { group: 'Color Only', n_features: 18, best_model: 'SVM (RBF)', test_accuracy: 0.853, macro_f1: 0.852 },
      { group: 'Texture Only (GLCM + Gray)', n_features: 26, best_model: 'SVM (RBF)', test_accuracy: 0.884, macro_f1: 0.883 },
      { group: 'Shape Only', n_features: 5, best_model: 'Random Forest', test_accuracy: 0.782, macro_f1: 0.779 },
      { group: 'All Combined', n_features: 49, best_model: 'SVM (RBF)', test_accuracy: 0.96, macro_f1: 0.96 },
    ],
    mdi_feature_importance: [
      { feature: 'eccentricity', group: 'Shape', importance: 0.142 },
      { feature: 'circularity', group: 'Shape', importance: 0.128 },
      { feature: 'lab_l_mean', group: 'Color', importance: 0.104 },
      { feature: 'contrast_deg45', group: 'Texture', importance: 0.089 },
      { feature: 'lab_b_std', group: 'Color', importance: 0.076 },
      { feature: 'homogeneity_deg0', group: 'Texture', importance: 0.068 },
      { feature: 'gray_std', group: 'Texture', importance: 0.061 },
      { feature: 'solidity', group: 'Shape', importance: 0.054 },
      { feature: 'hsv_v_std', group: 'Color', importance: 0.048 },
      { feature: 'dissimilarity_deg90', group: 'Texture', importance: 0.043 },
      { feature: 'lab_a_mean', group: 'Color', importance: 0.039 },
      { feature: 'area', group: 'Shape', importance: 0.035 },
    ],
  };
}

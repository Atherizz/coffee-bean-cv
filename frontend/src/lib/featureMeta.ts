import type { BeanClass, GroupedFeatures } from './types';

export const CLASS_NAMES: BeanClass[] = ['Defect', 'Peaberry', 'Premium'];

export interface ClassStyleMeta {
  label: BeanClass;
  labelId: string;
  description: string;
  hexRaw: string;
  textHex: string;
  pillBgHex: string;
  borderHex: string;
}

export const CLASS_META: Record<BeanClass, ClassStyleMeta> = {
  Premium: {
    label: 'Premium',
    labelId: 'Biji Kopi Premium',
    description: 'Biji normal simetris dengan warna seragam dan tekstur utuh.',
    hexRaw: '#22C55E', // taste-skill-ignore
    textHex: '#15803D',
    pillBgHex: '#E8F7EE',
    borderHex: '#B7E8CA',
  },
  Peaberry: {
    label: 'Peaberry',
    labelId: 'Biji Lanang (Peaberry)',
    description: 'Biji tunggal berbentuk bulat/oval lebih kompak dengan circularity tinggi.',
    hexRaw: '#F59E0B', // taste-skill-ignore
    textHex: '#B45309',
    pillBgHex: '#FEF4DC',
    borderHex: '#F9DDA4',
  },
  Defect: {
    label: 'Defect',
    labelId: 'Biji Cacat (Defect)',
    description: 'Biji hitam, pecah, berlubang, atau berubah warna signifikan.',
    hexRaw: '#EF4444', // taste-skill-ignore
    textHex: '#B91C1C',
    pillBgHex: '#FDEAEA',
    borderHex: '#F7C3C3',
  },
};

export const COLOR_FEATURE_NAMES = [
  'rgb_r_mean', 'rgb_g_mean', 'rgb_b_mean',
  'rgb_r_std', 'rgb_g_std', 'rgb_b_std',
  'hsv_h_mean', 'hsv_s_mean', 'hsv_v_mean',
  'hsv_h_std', 'hsv_s_std', 'hsv_v_std',
  'lab_l_mean', 'lab_a_mean', 'lab_b_mean',
  'lab_l_std', 'lab_a_std', 'lab_b_std',
] as const;

export const GLCM_PROPERTIES = [
  'contrast',
  'dissimilarity',
  'homogeneity',
  'energy',
  'correlation',
  'ASM',
] as const;

export const GLCM_ANGLES = [0, 45, 90, 135] as const;

export const TEXTURE_FEATURE_NAMES: string[] = [
  ...GLCM_PROPERTIES.flatMap((prop) => GLCM_ANGLES.map((deg) => `${prop}_deg${deg}`)),
  'gray_mean',
  'gray_std',
];

export const SHAPE_FEATURE_NAMES = [
  'area',
  'perimeter',
  'circularity',
  'eccentricity',
  'solidity',
] as const;

export const ALL_49_FEATURE_NAMES: string[] = [
  ...COLOR_FEATURE_NAMES,
  ...TEXTURE_FEATURE_NAMES,
  ...SHAPE_FEATURE_NAMES,
];

export interface FeatureDescriptor {
  key: string;
  group: 'color' | 'texture' | 'shape';
  label: string;
  formulaHint: string;
  decimals: number;
}

const DESCRIPTOR_OVERRIDES: Record<string, Partial<FeatureDescriptor>> = {
  area: { label: 'Luas Area ROI', formulaHint: 'Piksel mask > 0', decimals: 1 },
  perimeter: { label: 'Keliling Kontur', formulaHint: 'Panjang arc kontur terbesar (px)', decimals: 2 },
  circularity: { label: 'Circularity', formulaHint: '4πA / P² (mendekati 1 = bulat)', decimals: 4 },
  eccentricity: { label: 'Eccentricity', formulaHint: '√(1 − b²/a²) dari elips terpasang', decimals: 4 },
  solidity: { label: 'Solidity', formulaHint: 'Area / Area Convex Hull', decimals: 4 },
  gray_mean: { label: 'Rata-rata Grayscale', formulaHint: 'Intensitas piksel mask (0–255)', decimals: 2 },
  gray_std: { label: 'Std Dev Grayscale', formulaHint: 'Sebaran intensitas piksel mask', decimals: 2 },
};

export function describeFeature(key: string): FeatureDescriptor {
  const override = DESCRIPTOR_OVERRIDES[key];
  if (override) {
    return {
      key,
      group: (SHAPE_FEATURE_NAMES as readonly string[]).includes(key) ? 'shape' : 'texture',
      label: override.label ?? key,
      formulaHint: override.formulaHint ?? '',
      decimals: override.decimals ?? 4,
    };
  }

  if ((COLOR_FEATURE_NAMES as readonly string[]).includes(key)) {
    const [space, channel, stat] = key.split('_');
    const spaceName = space === 'lab' ? 'CIE L*a*b*' : space.toUpperCase();
    const statLabel = stat === 'mean' ? 'Mean' : 'Std Dev';
    return {
      key,
      group: 'color',
      label: `${spaceName} · ${channel.toUpperCase()} (${statLabel})`,
      formulaHint: `Statistik kanal ${channel.toUpperCase()} ruang ${spaceName} pada mask biji`,
      decimals: 2,
    };
  }

  const degMatch = key.match(/^(.+)_deg(\d+)$/);
  if (degMatch) {
    const [, prop, deg] = degMatch;
    return {
      key,
      group: 'texture',
      label: `GLCM ${prop} (${deg}°)`,
      formulaHint: `d=1, sudut θ=${deg}° pada ROI grayscale`,
      decimals: 4,
    };
  }

  return {
    key,
    group: 'texture',
    label: key,
    formulaHint: 'Fitur ekstraksi citra',
    decimals: 4,
  };
}

/**
 * Normalizes either grouped `{ color, texture, shape }` or flat 49-key feature dict
 * returned by the backend / CoffeeBeanClassifier.
 */
export function normalizeGroupedFeatures(
  features: GroupedFeatures | Record<string, number> | undefined | null,
): GroupedFeatures {
  if (!features) {
    return { color: {}, texture: {}, shape: {} };
  }

  if (
    'color' in features &&
    'texture' in features &&
    'shape' in features &&
    typeof features.color === 'object'
  ) {
    const g = features as GroupedFeatures;
    return {
      color: g.color ?? {},
      texture: g.texture ?? {},
      shape: g.shape ?? {},
    };
  }

  const flat = features as Record<string, number>;
  const color: Record<string, number> = {};
  const texture: Record<string, number> = {};
  const shape: Record<string, number> = {};

  for (const name of COLOR_FEATURE_NAMES) {
    if (name in flat) color[name] = Number(flat[name]);
  }
  for (const name of TEXTURE_FEATURE_NAMES) {
    if (name in flat) texture[name] = Number(flat[name]);
  }
  for (const name of SHAPE_FEATURE_NAMES) {
    if (name in flat) shape[name] = Number(flat[name]);
  }

  return { color, texture, shape };
}

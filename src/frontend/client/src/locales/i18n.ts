import i18n from 'i18next';
import { initReactI18next } from 'react-i18next';
import LanguageDetector from 'i18next-browser-languagedetector';
import { isNativeDesktop, readDesktopLocale, rememberDesktopLocale } from './desktopLocale';

// Import your JSON translations
import translationEn from './en/translation.json';
import translationJa from './ja/translation.json';
import translationPtBR from './pt-BR/translation.json';
import translationZh_Hans from './zh-Hans/translation.json';
// Generated from packages/locales (cross-app copy) — never edit by hand.
import apiErrorsEn from './en/api_errors.gen.json';
import apiErrorsJa from './ja/api_errors.gen.json';
import apiErrorsPtBR from './pt-BR/api_errors.gen.json';
import apiErrorsZh_Hans from './zh-Hans/api_errors.gen.json';
import sharedEn from './en/shared.gen.json';
import sharedJa from './ja/shared.gen.json';
import sharedPtBR from './pt-BR/shared.gen.json';
import sharedZh_Hans from './zh-Hans/shared.gen.json';
import toolEn from './en/tool.gen.json';
import toolJa from './ja/tool.gen.json';
import toolPtBR from './pt-BR/tool.gen.json';
import toolZh_Hans from './zh-Hans/tool.gen.json';

export const defaultNS = 'translation';

// 'shared' is a real namespace (addressed shared:<key>) so cross-app components
// in packages/* use one addressing form on both apps.
export const resources = {
  'en': { translation: { ...translationEn, api_errors: apiErrorsEn }, shared: sharedEn, tool: toolEn },
  'zh-Hans': { translation: { ...translationZh_Hans, api_errors: apiErrorsZh_Hans }, shared: sharedZh_Hans, tool: toolZh_Hans },
  'ja': { translation: { ...translationJa, api_errors: apiErrorsJa }, shared: sharedJa, tool: toolJa },
  'pt-BR': { translation: { ...translationPtBR, api_errors: apiErrorsPtBR }, shared: sharedPtBR, tool: toolPtBR },
} as const;

const config = window.BRAND_CONFIG || {};
const desktopLocale = readDesktopLocale();
if (desktopLocale) rememberDesktopLocale(desktopLocale === 'zh-Hans' ? 'zh' : 'en');

// APP_CONFIG.disableJa (config.js): drop any saved Japanese choice so
// LanguageDetector below doesn't auto-restore it on this load.
const jaDisabled = !!(window.APP_CONFIG && window.APP_CONFIG.disableJa);
if (jaDisabled && !isNativeDesktop()) {
  try {
    const saved = localStorage.getItem('i18nextLng');
    if (saved && saved.toLowerCase().startsWith('ja')) {
      localStorage.removeItem('i18nextLng');
    }
  } catch { /* localStorage may be unavailable */ }
}

i18n
  .use(LanguageDetector)
  .use(initReactI18next)
  .init({
    lng: desktopLocale,
    // The host's temporary choice must never become the standalone website's preference.
    ...(isNativeDesktop() ? { detection: { caches: [] } } : {}),
    fallbackLng: {
      'zh-TW': ['zh-Hant', 'pt-BR'],
      'zh-HK': ['zh-Hant', 'pt-BR'],
      'zh': ['zh-Hans', 'pt-BR'],
      'pt': ['pt-BR'],
      'pt-BR': ['pt-BR'],
      'pt-PT': ['pt-BR'],
      // When ja is disabled at runtime, browser-detected ja* falls through
      // to Portuguese (Brazil) instead of loading the bundled Japanese resources.
      ...(jaDisabled ? { ja: ['pt-BR'], 'ja-JP': ['pt-BR'] } : {}),
      default: ['pt-BR'],
    },
    fallbackNS: 'translation',
    ns: ['translation', 'shared', 'tool'],
    debug: false,
    defaultNS,
    resources,
    interpolation: {
      escapeValue: false,
      defaultVariables: {
        bisheng: config.brandName?.en || 'BISHENG',
        bishengZh: config.brandName?.zh || 'BISHENG',
        linsight: config.linsightAgentName?.en || 'Linsight',
        linsightZh: config.linsightAgentName?.zh || '灵思',
        linsightFull: 'Linsight',
        linsightFullZh: '灵思 Linsight',
        dailyFullName: 'Daily Mode',
        dailyFullNameZh: '日常模式',
      }
    },
  });

export default i18n;

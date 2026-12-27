import Cookies from 'js-cookie';
import { atomWithLocalStorage } from './utils';
import { readDesktopLocale } from '~/locales/desktopLocale';

/**
 * 推断并规范化默认语言，并清理不合法的本地存储
 */
const defaultLang = (): string => {
  // Native presentation must not run the website's legacy preference cleanup.
  // The existing atom effect still reads its saved value; useLocalize applies the host override.
  const desktopLocale = readDesktopLocale();
  if (desktopLocale) return desktopLocale;
  // APP_CONFIG.disableJa (config.js) — drop ja from the supported set so any
  // saved/browser ja* value normalizes to null and falls back to en.
  const jaDisabled = !!(window.APP_CONFIG && window.APP_CONFIG.disableJa);
  const baseSupported = ['en','pt-BR','ja','zh-Hans'];
  const supported = new Set(jaDisabled ? baseSupported.filter(l => l !== 'ja') : baseSupported);

  const normalize = (lang?: string | null): string | null => {
    if (!lang) return null;
    const lower = lang.toLowerCase();
    if (lower.startsWith('zh')) {
      return 'zh-Hans';
    }
    if (lower.startsWith('pt')) return 'pt-BR';
    if (lower.startsWith('ja')) return supported.has('ja') ? 'ja' : null;
    if (lower.startsWith('en')) return 'en';
    return supported.has(lang) ? lang : null;
  };

  // 清理 i18next 语言 Cookie，避免冲突
  try { Cookies.remove('i18next', { path: '/' }); } catch {}

  // 读取并规范化历史值
  const cookieRaw = Cookies.get('lang');
  // The atom stores JSON strings; older clients also wrote plain locale codes.
  const readStorageLang = (): string | null => {
    let raw: string | null = null;
    try { raw = localStorage.getItem('lang'); } catch { return null; }
    if (raw === null) return null;
    try {
      const parsed: unknown = JSON.parse(raw);
      return typeof parsed === 'string' ? parsed : raw;
    } catch {
      return raw;
    }
  };
  const storageRaw = readStorageLang();

  const cookieNorm = normalize(cookieRaw);
  if (cookieRaw && !cookieNorm) {
    try { Cookies.remove('lang', { path: '/' }); } catch {}
  }
  if (cookieNorm) return cookieNorm;

  const storageNorm = normalize(storageRaw);
  if (storageRaw && !storageNorm) {
    try { localStorage.removeItem('lang'); } catch {}
  }
  if (storageNorm) return storageNorm;

  // 浏览器语言
  const browserNorm = normalize(navigator.language || (navigator.languages && navigator.languages[0]) || 'pt-BR');
  return browserNorm || 'pt-BR';
};

const lang = atomWithLocalStorage('lang', defaultLang());

export default { lang };

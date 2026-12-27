import type { Plugin } from 'vite';

export const CLOUDFLARE_BEACON_URL = 'https://static.cloudflareinsights.com/beacon.min.js';
export const CLOUDFLARE_ANALYTICS_TOKEN = 'bdbf53749a8840d8964cd88ab76b4424';

export function formatCloudflareBeaconTag(token: string): string {
  const trimmed = token.trim();
  if (!trimmed) {
    return '';
  }
  const encodedToken = JSON.stringify(trimmed).replace(/'/g, '\\u0027');
  return `<script defer src="${CLOUDFLARE_BEACON_URL}" data-cf-beacon='{"token": ${encodedToken}}'></script>`;
}

export function injectCloudflareBeacon(html: string, token: string): string {
  const tag = formatCloudflareBeaconTag(token);
  if (!tag || html.includes(CLOUDFLARE_BEACON_URL)) {
    return html;
  }
  const indentedClosingBody = /^([ \t]*)<\/body>/im;
  if (indentedClosingBody.test(html)) {
    return html.replace(indentedClosingBody, (_match, indent: string) => `${indent}  ${tag}\n${indent}</body>`);
  }
  if (/<\/body>/i.test(html)) {
    return html.replace(/<\/body>/i, (match) => `${tag}${match}`);
  }
  return `${html}\n${tag}`;
}

export function cloudflareWebAnalyticsPlugin(token = CLOUDFLARE_ANALYTICS_TOKEN): Plugin {
  return {
    name: 'cloudflare-web-analytics',
    apply: 'build',
    transformIndexHtml: {
      order: 'post',
      handler(html) {
        return injectCloudflareBeacon(html, token);
      },
    },
  };
}

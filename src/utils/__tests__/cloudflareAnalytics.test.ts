import { describe, expect, it } from 'vitest';
import {
  CLOUDFLARE_ANALYTICS_TOKEN,
  CLOUDFLARE_BEACON_URL,
  cloudflareWebAnalyticsPlugin,
  formatCloudflareBeaconTag,
  injectCloudflareBeacon,
} from '../cloudflareAnalytics';

describe('cloudflareAnalytics', () => {
  it('formats the official deferred Cloudflare Web Analytics beacon tag', () => {
    expect(formatCloudflareBeaconTag(CLOUDFLARE_ANALYTICS_TOKEN)).toBe(
      `<script defer src="${CLOUDFLARE_BEACON_URL}" data-cf-beacon='{"token": "${CLOUDFLARE_ANALYTICS_TOKEN}"}'></script>`,
    );
    expect(formatCloudflareBeaconTag('   ')).toBe('');
  });

  it('injects the beacon before </body> while preserving indentation and avoiding duplicates', () => {
    const html = [
      '<!doctype html>',
      '<html lang="en">',
      '  <body>',
      '    <div id="root"></div>',
      '  </body>',
      '</html>',
    ].join('\n');

    const injected = injectCloudflareBeacon(html, 'abc123');
    expect(injected).toBe(
      [
        '<!doctype html>',
        '<html lang="en">',
        '  <body>',
        '    <div id="root"></div>',
        `    <script defer src="${CLOUDFLARE_BEACON_URL}" data-cf-beacon='{"token": "abc123"}'></script>`,
        '  </body>',
        '</html>',
      ].join('\n'),
    );

    expect(injectCloudflareBeacon(injected, 'abc123')).toBe(injected);
    expect(injectCloudflareBeacon(html, '')).toBe(html);
  });

  it('handles minified HTML without indented closing body tag', () => {
    const html = '<html><body><div id="root"></div></body></html>';
    expect(injectCloudflareBeacon(html, 'abc123')).toBe(
      `<html><body><div id="root"></div><script defer src="${CLOUDFLARE_BEACON_URL}" data-cf-beacon='{"token": "abc123"}'></script></body></html>`,
    );
  });

  it('configures the Vite plugin to run only during production builds', () => {
    const plugin = cloudflareWebAnalyticsPlugin();
    expect(plugin.apply).toBe('build');

    const hook = plugin.transformIndexHtml;
    expect(hook).toBeDefined();
    expect(typeof hook).toBe('object');
    if (hook && typeof hook === 'object' && 'handler' in hook) {
      expect(hook.order).toBe('post');
      const output = hook.handler('<html><body></body></html>', {
        path: '/index.html',
        filename: 'index.html',
      });
      expect(output).toContain(
        `<script defer src="${CLOUDFLARE_BEACON_URL}" data-cf-beacon='{"token": "${CLOUDFLARE_ANALYTICS_TOKEN}"}'></script>`,
      );
    }
  });
});

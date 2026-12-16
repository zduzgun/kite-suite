export const organization = 'Duzgun Lab';
export const siteName = `KITE by ${organization}`;
export const siteOrigin = 'https://preview.example.org';
const publicHome = 'https://kite.duzgunlab.com/';

const studioTitle = `KITE Studio Web Edition · ${organization}`;
const studioScript = '../assets/studio-brand.js';
const studioBrandTag = `  <script defer src="${studioScript}" data-home-host="${new URL(publicHome).hostname}" data-home-url="${publicHome}" data-title="${studioTitle}"></script>`;

export function brandStudioHtml(html) {
  const newline = html.includes('\r\n') ? '\r\n' : '\n';
  const title = html.replace(/<title>[^<]*<\/title>/, `<title>${studioTitle}</title>`);
  const existing = title.split(/\r?\n/).find((line) => line.includes(`src="${studioScript}"`));
  return existing
    ? title.replace(existing, studioBrandTag)
    : title.replace('</head>', studioBrandTag + newline + '</head>');
}

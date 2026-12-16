function fetch(request) {
  const origin = 'https://kite.duzgunlab.com';
  const privateOrigin = 'https://preview.example.org';
  const url = new URL(request.url);

  function redirect(destination, pathname) {
    const target = new URL(destination);
    target.pathname = pathname;
    target.search = url.search;
    return new Response(null, {
      status: 302,
      headers: { Location: target.href, 'Cache-Control': 'no-store' },
    });
  }

  if (request.method !== 'GET' && request.method !== 'HEAD') {
    return new Response(null, { status: 405, headers: { Allow: 'GET, HEAD' } });
  }

  const path = url.pathname;
  if (path === '/technical' || path === '/technical/') return redirect(privateOrigin, '/');
  if (path === '/tr/technical' || path === '/tr/technical/') return redirect(privateOrigin, '/tr/');
  if (path === '/studio') return redirect(privateOrigin, '/studio/');
  if (path.startsWith('/studio/')) return redirect(privateOrigin, path);
  if (path === '/index.html') return redirect(origin, '/');
  if (path === '/tr' || path === '/tr/index.html') return redirect(origin, '/tr/');
  if (path !== '/' && path !== '/tr/') {
    return new Response(request.method === 'HEAD' ? null : 'Not found', {
      status: 404,
      headers: { 'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'no-store' },
    });
  }

  const tr = path === '/tr/';
  const title = tr ? 'KITE geliştiriliyor' : 'KITE is in development';
  const document = `<!doctype html>
<html lang="${tr ? 'tr' : 'en'}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${title} · Duzgun Lab</title>
  <meta name="description" content="${title}.">
  <link rel="canonical" href="${origin}${path}">
  <link rel="alternate" hreflang="en" href="${origin}/">
  <link rel="alternate" hreflang="tr" href="${origin}/tr/">
  <link rel="alternate" hreflang="x-default" href="${origin}/">
  <style>
    :root { color-scheme: dark; font: 100%/1.5 system-ui, sans-serif; background: #0c131c; color: #f2f6f7; }
    body { margin: 0; min-height: 100vh; min-height: 100svh; display: grid; grid-template-rows: auto 1fr; background: radial-gradient(ellipse at 50% 32%, #1b343d, #0c131c 68%); }
    header { max-width: 70rem; width: 100%; box-sizing: border-box; margin-inline: auto; padding: 1.25rem clamp(1.25rem, 6vw, 4rem); display: flex; align-items: center; justify-content: space-between; gap: 1rem; }
    .brand { font-size: 1rem; font-weight: 650; color: #d6e6e8; }
    nav { display: flex; gap: .25rem; }
    nav a { text-decoration: none; color: #b5ced4; padding: .45rem .6rem; border-radius: .35rem; }
    nav a[aria-current="page"] { color: #f2f6f7; background: #29454e; }
    nav a:hover { color: #fff; }
    nav a:focus-visible { outline: 2px solid #80dbca; outline-offset: 2px; }
    main { display: grid; align-items: center; justify-items: center; padding: 2rem 1.25rem 5rem; }
    h1 { max-width: 15ch; margin: 0; text-align: center; text-wrap: balance; font-size: clamp(2.25rem, 7vw, 5.25rem); line-height: 1.08; letter-spacing: -.045em; }
  </style>
</head>
<body>
  <header>
    <span class="brand">KITE by Duzgun Lab</span>
    <nav aria-label="${tr ? 'Dil seçimi' : 'Language'}">
      <a href="/" lang="en" hreflang="en"${tr ? '' : ' aria-current="page"'}>EN</a>
      <a href="/tr/" lang="tr" hreflang="tr"${tr ? ' aria-current="page"' : ''}>TR</a>
    </nav>
  </header>
  <main><h1>${title}</h1></main>
</body>
</html>`;
  return new Response(request.method === 'HEAD' ? null : document, {
    headers: { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' },
  });
}

export default { fetch };

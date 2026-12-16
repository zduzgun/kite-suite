/**
 * KITE Studio — Production Welcome Scene: Scientific Binding-Pocket & 4-Engine KITE Ensemble Plate.
 * Binding-pocket 3D grid origin + 3-point VINA · KITE3 · GNINA aerodynamic bridle + 3-CNN · Boltz-2 hub + ΔpK affinity tail.
 */

export const DEFAULT_WELCOME_SCENE_ID = 'antigravity';
export const WELCOME_SCENE_STORAGE_KEY = 'kite_studio.welcome_scene.v5';

const AG_SCENE_SVG = `<svg class="ag-scene agx-plate" viewBox="0 0 560 315" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="ag-title ag-desc">
  <title id="ag-title">KITE Studio — 4-Engine Docking Ensemble &amp; ΔpK Affinity Tail</title>
  <desc id="ag-desc">Moleküler bağlanma cebi ve 3B arama kutusundan çıkan sinyal akışı, VINA · KITE3 · GNINA 3 noktalı aerodinamik denge dizgini, 4 eşit alanlı motor glifli uçurtma gövdesi, 3-CNN · Boltz-2 çekirdeği ve ΔpK afinite kuyruğu.</desc>
  <style>
    .agx-plate { display: block; width: 100%; height: auto; overflow: hidden; --agx-ease: cubic-bezier(.45,.05,.55,.95); --agx-dur: 5.6s; }
    .agx-plate .kite-svg-kite-group { animation: none !important; transform: none !important; }
    .agx-plate[data-paused] * { animation-play-state: paused !important; }
    .agx-plate text { font-family: ui-monospace, "Cascadia Mono", "JetBrains Mono", Consolas, monospace; }
    .agx-eng { font-size: 8.6px; font-weight: 700; letter-spacing: .06em; fill: #16202e; }
    .agx-hubt { font-size: 7.3px; font-weight: 700; letter-spacing: .04em; fill: #0d9488; }
    .agx-keyh { font-size: 6.4px; font-weight: 700; letter-spacing: .08em; fill: #7c8b9e; }
    .agx-note { font-size: 7.0px; fill: #526277; }
    .agx-lead { font-size: 7.1px; font-weight: 700; fill: #0d9488; }
    .agx-res { font-size: 6.4px; font-weight: 700; letter-spacing: .03em; fill: #475569; }
    .agx-atom { font-size: 6.6px; font-weight: 700; fill: #ffffff; }
    .agx-plate .agx-m { fill: #0b63ce; stroke: #ffffff; stroke-width: .28; }
    .agx-plate .agx-m-lead { fill: #0d9488; }
    .agx-spine { fill: none; stroke: #0d9488; stroke-width: .9; stroke-linecap: round; }
    .agx-wh { stroke: #16202e; stroke-width: .45; opacity: .42; }
    .agx-wh.agx-out { stroke-width: .65; opacity: .78; }

    .agx-rise, .agx-tether, .agx-bank, .agx-j { transform-box: view-box; }
    .agx-rise { transform-origin: 220px 129px; animation: agx-rise .9s cubic-bezier(.2,.8,.25,1) both; }
    .agx-tether { transform-origin: 220px 129px; animation: agx-tether 8.2s var(--agx-ease) infinite alternate; }
    .agx-bank { transform-origin: 425px 68px; animation: agx-bank 4.4s var(--agx-ease) infinite alternate; }
    .agx-j { transform-origin: 0px 0px; animation: agx-wave 3.6s var(--agx-ease) infinite; }

    /* Shared 3-layer glowing light-orb strokes (aura + ball + white hot core) and wake */
    .agx-orb, .agx-wake { fill: none; stroke-linecap: round; opacity: 0; }
    .agx-orb { stroke-dasharray: .05 240; }
    .agx-wake { stroke-dasharray: 7 240; }
    .agx-aura { stroke: #38bdf8; stroke-width: 8.6; opacity: 0; }
    .agx-ball { stroke: #0b63ce; stroke-width: 5.0; }
    .agx-core { stroke: #ffffff; stroke-width: 2.1; }
    .agx-wake-c { stroke: #0b63ce; stroke-width: 1.9; }
    .agx-teal .agx-aura { stroke: #2dd4bf; }
    .agx-teal .agx-ball { stroke: #0d9488; }
    .agx-teal .agx-wake-c { stroke: #0d9488; }
    .agx-s2-bridle .agx-aura { stroke-width: 7.2; }
    .agx-s2-bridle .agx-ball { stroke-width: 4.1; }
    .agx-s2-bridle .agx-core { stroke-width: 1.7; }
    .agx-s2-bridle .agx-wake-c { stroke-width: 1.5; stroke-dasharray: 9 240; }
    .agx-s3-cnn .agx-aura { stroke-width: 7.4; }
    .agx-s3-cnn .agx-ball { stroke-width: 4.3; }
    .agx-s3-cnn .agx-core { stroke-width: 1.8; }
    .agx-s3-cnn .agx-wake-c { stroke-width: 1.65; stroke-dasharray: 9 240; }
    .agx-s4-stem .agx-wake-c, .agx-s5-tail .agx-wake-c { stroke-dasharray: 9 240; }
    .agx-s5-tail .agx-aura { stroke-width: 10.2; }
    .agx-s5-tail .agx-ball { stroke-width: 5.5; }
    .agx-s5-tail .agx-core { stroke-width: 2.35; }

    /* Stage 1: Binding pocket anchor (220,129) to kite string to knot (425,68) */
    .agx-s1-line .agx-orb { animation: agx-s1-orb var(--agx-dur) linear infinite; }
    .agx-s1-line .agx-aura { animation: agx-s1-aura var(--agx-dur) linear infinite; }
    .agx-s1-line .agx-wake { animation: agx-s1-wake var(--agx-dur) linear infinite; }
    .agx-ping-hand { opacity: 0; transform-box: fill-box; transform-origin: center; animation: agx-ping-hand var(--agx-dur) ease-out infinite; }
    .agx-ping-knot { opacity: 0; transform-box: fill-box; transform-origin: center; animation: agx-ping-knot var(--agx-dur) ease-out infinite; }

    /* Stage 2: Knot (425,68) to 3 bridle legs + lower kite rim to corners */
    .agx-s2-bridle .agx-orb { animation: agx-s2-orb var(--agx-dur) linear infinite; }
    .agx-s2-bridle .agx-aura { animation: agx-s2-aura var(--agx-dur) linear infinite; }
    .agx-s2-bridle .agx-wake { animation: agx-s2-wake var(--agx-dur) linear infinite; }

    /* Stage 3: 4 corners to central 3-CNN Boltz-2 hub (440,52) + hub bloom & leader glint */
    .agx-s3-cnn .agx-orb { animation: agx-s3-orb var(--agx-dur) linear infinite; }
    .agx-s3-cnn .agx-aura { animation: agx-s3-aura var(--agx-dur) linear infinite; }
    .agx-s3-cnn .agx-wake { animation: agx-s3-wake var(--agx-dur) linear infinite; }
    .agx-ping-hub { opacity: 0; transform-box: fill-box; transform-origin: center; animation: agx-ping-hub var(--agx-dur) ease-out infinite; }
    .agx-hub-glow { opacity: 0; transform-box: fill-box; transform-origin: center; animation: agx-hub-glow var(--agx-dur) ease-in-out infinite; }
    .agx-cnn-leader { fill: none; stroke: #2dd4bf; stroke-width: 1.5; stroke-linecap: round; stroke-dasharray: 18 160; opacity: 0; animation: agx-cnn-glint var(--agx-dur) linear infinite; }

    /* Stage 4: 3-CNN hub (440,52) to south stem to tail root (440,100) */
    .agx-s4-stem .agx-orb { animation: agx-s4-orb var(--agx-dur) linear infinite; }
    .agx-s4-stem .agx-aura { animation: agx-s4-aura var(--agx-dur) linear infinite; }
    .agx-s4-stem .agx-wake { animation: agx-s4-wake var(--agx-dur) linear infinite; }

    /* Stage 5: 4 articulated ΔpK tail segments to terminal sub-nM benzene lead */
    .agx-s5a .agx-orb { animation: agx-s5a-orb var(--agx-dur) linear infinite; }
    .agx-s5a .agx-aura { animation: agx-s5a-aura var(--agx-dur) linear infinite; }
    .agx-s5a .agx-wake { animation: agx-s5a-wake var(--agx-dur) linear infinite; }
    .agx-s5b .agx-orb { animation: agx-s5b-orb var(--agx-dur) linear infinite; }
    .agx-s5b .agx-aura { animation: agx-s5b-aura var(--agx-dur) linear infinite; }
    .agx-s5b .agx-wake { animation: agx-s5b-wake var(--agx-dur) linear infinite; }
    .agx-s5c .agx-orb { animation: agx-s5c-orb var(--agx-dur) linear infinite; }
    .agx-s5c .agx-aura { animation: agx-s5c-aura var(--agx-dur) linear infinite; }
    .agx-s5c .agx-wake { animation: agx-s5c-wake var(--agx-dur) linear infinite; }
    .agx-s5d .agx-orb { animation: agx-s5d-orb var(--agx-dur) linear infinite; }
    .agx-s5d .agx-aura { animation: agx-s5d-aura var(--agx-dur) linear infinite; }
    .agx-s5d .agx-wake { animation: agx-s5d-wake var(--agx-dur) linear infinite; }
    .agx-ping-lead { opacity: 0; transform-box: fill-box; transform-origin: center; animation: agx-ping-lead var(--agx-dur) ease-out infinite; }
    .agx-pt { animation: agx-in .48s ease-out both; animation-delay: calc(.45s + var(--i) * 35ms); }

    @keyframes agx-rise { from { transform: rotate(3.5deg); opacity: .28; } to { transform: rotate(0deg); opacity: 1; } }
    @keyframes agx-tether { from { transform: rotate(-.65deg); } to { transform: rotate(.65deg); } }
    @keyframes agx-bank { from { transform: rotate(-.95deg); } to { transform: rotate(.95deg); } }
    @keyframes agx-wave { 0%, 100% { transform: rotate(calc(var(--agx-a) * -1)); } 50% { transform: rotate(var(--agx-a)); } }

    @keyframes agx-ping-hand { 0% { opacity: 0; transform: scale(.7); } 3% { opacity: .9; transform: scale(1.25); } 11%, 100% { opacity: 0; transform: scale(2.35); } }
    @keyframes agx-s1-orb { 0% { stroke-dashoffset: 0; opacity: 0; } 2% { stroke-dashoffset: -1; opacity: 1; } 25.5% { stroke-dashoffset: -98; opacity: 1; } 27%, 100% { stroke-dashoffset: -100; opacity: 0; } }
    @keyframes agx-s1-aura { 0% { stroke-dashoffset: 0; opacity: 0; } 2% { stroke-dashoffset: -1; opacity: .36; } 25.5% { stroke-dashoffset: -98; opacity: .36; } 27%, 100% { stroke-dashoffset: -100; opacity: 0; } }
    @keyframes agx-s1-wake { 0% { stroke-dashoffset: 7; opacity: 0; } 3% { stroke-dashoffset: 5; opacity: .82; } 24% { stroke-dashoffset: -86; opacity: .82; } 27.5%, 100% { stroke-dashoffset: -94; opacity: 0; } }
    @keyframes agx-ping-knot { 0%, 25% { opacity: 0; transform: scale(.8); } 28% { opacity: .92; transform: scale(1.3); } 36%, 100% { opacity: 0; transform: scale(2.3); } }

    @keyframes agx-s2-orb { 0%, 26% { stroke-dashoffset: 0; opacity: 0; } 28% { stroke-dashoffset: -8; opacity: 1; } 37.5% { stroke-dashoffset: -96; opacity: 1; } 39.5%, 100% { stroke-dashoffset: -100; opacity: 0; } }
    @keyframes agx-s2-aura { 0%, 26% { stroke-dashoffset: 0; opacity: 0; } 28% { stroke-dashoffset: -8; opacity: .34; } 37.5% { stroke-dashoffset: -96; opacity: .34; } 39.5%, 100% { stroke-dashoffset: -100; opacity: 0; } }
    @keyframes agx-s2-wake { 0%, 26% { stroke-dashoffset: 9; opacity: 0; } 28% { stroke-dashoffset: 2; opacity: .78; } 37% { stroke-dashoffset: -84; opacity: .78; } 39.5%, 100% { stroke-dashoffset: -91; opacity: 0; } }

    @keyframes agx-s3-orb { 0%, 38% { stroke-dashoffset: 0; opacity: 0; } 40% { stroke-dashoffset: -8; opacity: 1; } 52.5% { stroke-dashoffset: -96; opacity: 1; } 54.5%, 100% { stroke-dashoffset: -100; opacity: 0; } }
    @keyframes agx-s3-aura { 0%, 38% { stroke-dashoffset: 0; opacity: 0; } 40% { stroke-dashoffset: -8; opacity: .36; } 52.5% { stroke-dashoffset: -96; opacity: .36; } 54.5%, 100% { stroke-dashoffset: -100; opacity: 0; } }
    @keyframes agx-s3-wake { 0%, 38% { stroke-dashoffset: 9; opacity: 0; } 40% { stroke-dashoffset: 2; opacity: .82; } 52% { stroke-dashoffset: -84; opacity: .82; } 54.5%, 100% { stroke-dashoffset: -91; opacity: 0; } }
    @keyframes agx-ping-hub { 0%, 51% { opacity: 0; transform: scale(.8); } 55% { opacity: .95; transform: scale(1.45); } 64%, 100% { opacity: 0; transform: scale(2.65); } }
    @keyframes agx-hub-glow { 0%, 51% { opacity: 0; transform: scale(1); } 55% { opacity: .88; transform: scale(1.38); } 63%, 100% { opacity: 0; transform: scale(1); } }
    @keyframes agx-cnn-glint { 0%, 53% { stroke-dashoffset: 18; opacity: 0; } 55% { stroke-dashoffset: 4; opacity: .95; } 63% { stroke-dashoffset: -84; opacity: .85; } 65%, 100% { stroke-dashoffset: -100; opacity: 0; } }

    @keyframes agx-s4-orb { 0%, 55% { stroke-dashoffset: 0; opacity: 0; } 57% { stroke-dashoffset: -10; opacity: 1; } 64.5% { stroke-dashoffset: -95; opacity: 1; } 66.5%, 100% { stroke-dashoffset: -100; opacity: 0; } }
    @keyframes agx-s4-aura { 0%, 55% { stroke-dashoffset: 0; opacity: 0; } 57% { stroke-dashoffset: -10; opacity: .38; } 64.5% { stroke-dashoffset: -95; opacity: .38; } 66.5%, 100% { stroke-dashoffset: -100; opacity: 0; } }
    @keyframes agx-s4-wake { 0%, 55% { stroke-dashoffset: 9; opacity: 0; } 57% { stroke-dashoffset: 1; opacity: .86; } 64% { stroke-dashoffset: -84; opacity: .86; } 66.5%, 100% { stroke-dashoffset: -91; opacity: 0; } }

    @keyframes agx-s5a-orb { 0%, 65% { stroke-dashoffset: 0; opacity: 0; } 66.2% { stroke-dashoffset: -8; opacity: 1; } 71.5% { stroke-dashoffset: -96; opacity: 1; } 72.8%, 100% { stroke-dashoffset: -100; opacity: 0; } }
    @keyframes agx-s5a-aura { 0%, 65% { stroke-dashoffset: 0; opacity: 0; } 66.2% { stroke-dashoffset: -8; opacity: .38; } 71.5% { stroke-dashoffset: -96; opacity: .38; } 72.8%, 100% { stroke-dashoffset: -100; opacity: 0; } }
    @keyframes agx-s5a-wake { 0%, 65% { stroke-dashoffset: 9; opacity: 0; } 66.2% { stroke-dashoffset: 2; opacity: .84; } 71% { stroke-dashoffset: -84; opacity: .84; } 72.8%, 100% { stroke-dashoffset: -91; opacity: 0; } }

    @keyframes agx-s5b-orb { 0%, 71.5% { stroke-dashoffset: 0; opacity: 0; } 72.8% { stroke-dashoffset: -8; opacity: 1; } 78% { stroke-dashoffset: -96; opacity: 1; } 79.3%, 100% { stroke-dashoffset: -100; opacity: 0; } }
    @keyframes agx-s5b-aura { 0%, 71.5% { stroke-dashoffset: 0; opacity: 0; } 72.8% { stroke-dashoffset: -8; opacity: .38; } 78% { stroke-dashoffset: -96; opacity: .38; } 79.3%, 100% { stroke-dashoffset: -100; opacity: 0; } }
    @keyframes agx-s5b-wake { 0%, 71.5% { stroke-dashoffset: 9; opacity: 0; } 72.8% { stroke-dashoffset: 2; opacity: .84; } 77.5% { stroke-dashoffset: -84; opacity: .84; } 79.3%, 100% { stroke-dashoffset: -91; opacity: 0; } }

    @keyframes agx-s5c-orb { 0%, 78% { stroke-dashoffset: 0; opacity: 0; } 79.2% { stroke-dashoffset: -8; opacity: 1; } 85% { stroke-dashoffset: -96; opacity: 1; } 86.2%, 100% { stroke-dashoffset: -100; opacity: 0; } }
    @keyframes agx-s5c-aura { 0%, 78% { stroke-dashoffset: 0; opacity: 0; } 79.2% { stroke-dashoffset: -8; opacity: .38; } 85% { stroke-dashoffset: -96; opacity: .38; } 86.2%, 100% { stroke-dashoffset: -100; opacity: 0; } }
    @keyframes agx-s5c-wake { 0%, 78% { stroke-dashoffset: 9; opacity: 0; } 79.2% { stroke-dashoffset: 2; opacity: .84; } 84.5% { stroke-dashoffset: -84; opacity: .84; } 86.2%, 100% { stroke-dashoffset: -91; opacity: 0; } }

    @keyframes agx-s5d-orb { 0%, 85% { stroke-dashoffset: 0; opacity: 0; } 86.2% { stroke-dashoffset: -8; opacity: 1; } 92% { stroke-dashoffset: -96; opacity: 1; } 93.2%, 100% { stroke-dashoffset: -100; opacity: 0; } }
    @keyframes agx-s5d-aura { 0%, 85% { stroke-dashoffset: 0; opacity: 0; } 86.2% { stroke-dashoffset: -8; opacity: .38; } 92% { stroke-dashoffset: -96; opacity: .38; } 93.2%, 100% { stroke-dashoffset: -100; opacity: 0; } }
    @keyframes agx-s5d-wake { 0%, 85% { stroke-dashoffset: 9; opacity: 0; } 86.2% { stroke-dashoffset: 2; opacity: .84; } 91.5% { stroke-dashoffset: -84; opacity: .84; } 93.2%, 100% { stroke-dashoffset: -91; opacity: 0; } }

    @keyframes agx-ping-lead { 0%, 91% { opacity: 0; transform: scale(.85); } 94.5% { opacity: .95; transform: scale(1.65); } 100% { opacity: 0; transform: scale(2.45); } }
    @keyframes agx-in { from { opacity: 0; } to { opacity: 1; } }
    @media (prefers-reduced-motion: reduce) { .agx-plate * { animation: none !important; } }
  </style>

  <defs>
    <linearGradient id="agx-bg" x1="1" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#ffffff"/>
      <stop offset="1" stop-color="#f4f7fb"/>
    </linearGradient>
    <radialGradient id="agx-pocket-glow" cx="50%" cy="50%" r="55%">
      <stop offset="0%" stop-color="#e0f2fe" stop-opacity=".75"/>
      <stop offset="68%" stop-color="#eff6ff" stop-opacity=".35"/>
      <stop offset="100%" stop-color="#f8fafc" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="agx-box-face" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#dbeafe" stop-opacity=".42"/>
      <stop offset="100%" stop-color="#ccfbf1" stop-opacity=".18"/>
    </linearGradient>
    <!-- Equal-area engine glyphs (area = pi) -->
    <circle id="agx-gc" r="1"/>
    <rect id="agx-gs" x="-.886" y="-.886" width="1.772" height="1.772"/>
    <path id="agx-gt" d="M0-1.55L1.35.78H-1.35Z"/>
    <path id="agx-gd" d="M0-1.25L1.25 0 0 1.25-1.25 0Z"/>
  </defs>

  <rect width="560" height="315" rx="14" fill="url(#agx-bg)"/>
  <path d="M28 288.5H532" stroke="#dce3ed" stroke-width=".8"/>

  <!-- PURE SCIENTIFIC BINDING POCKET · 3D SEARCH BOX & KINASE-LIGAND ANCHOR -->
  <g aria-hidden="true">
    <!-- Soft crystallographic potential contour & Connolly pocket shell -->
    <circle cx="144" cy="186" r="88" fill="url(#agx-pocket-glow)"/>
    <path d="M74 176C68 134 102 98 148 96C190 94 226 116 226 154C226 184 202 204 188 228C174 252 146 270 112 260C82 252 78 214 74 176Z" fill="#f1f7fd" fill-opacity=".68" stroke="#9ec5ea" stroke-width=".95" stroke-dasharray="3.5 2.5"/>
    <path d="M90 176C86 144 114 114 150 112C182 110 210 128 210 156C210 178 192 194 180 214C168 234 146 248 120 242C96 236 94 204 90 176Z" fill="none" stroke="#99d5cc" stroke-width=".8" opacity=".82"/>

    <!-- Isometric 3D Docking Grid Box framing the pocket -->
    <g stroke-linejoin="round" stroke-linecap="round">
      <!-- Rear hidden box edges -->
      <path d="M126 112L218 128V218L126 202Z" fill="none" stroke="#94a3b8" stroke-width=".7" stroke-dasharray="2.5 2.5" opacity=".55"/>
      <line x1="74" y1="142" x2="126" y2="112" stroke="#94a3b8" stroke-width=".7" stroke-dasharray="2.5 2.5" opacity=".55"/>
      <line x1="74" y1="232" x2="126" y2="202" stroke="#94a3b8" stroke-width=".7" stroke-dasharray="2.5 2.5" opacity=".55"/>
      <!-- Front translucent box faces -->
      <path d="M74 142L166 158V248L74 232Z" fill="url(#agx-box-face)" stroke="#0b63ce" stroke-width=".95" opacity=".82"/>
      <path d="M166 158L218 128V218L166 248Z" fill="#e0f2fe" fill-opacity=".22" stroke="#0b63ce" stroke-width=".95" opacity=".78"/>
      <path d="M74 142L126 112L218 128L166 158Z" fill="#ffffff" fill-opacity=".35" stroke="#0b63ce" stroke-width=".9" opacity=".78"/>
      <!-- Corner grid vertices -->
      <circle cx="74" cy="142" r="2.1" fill="#0b63ce"/>
      <circle cx="166" cy="158" r="2.1" fill="#0b63ce"/>
      <circle cx="166" cy="248" r="2.1" fill="#0b63ce"/>
      <circle cx="74" cy="232" r="2.1" fill="#0b63ce"/>
      <circle cx="218" cy="218" r="2.1" fill="#0b63ce"/>
      <circle cx="218" cy="128" r="2.3" fill="#0d9488"/>
    </g>

    <!-- Stylized kinase-inhibitor aromatic ligand inside pocket + H-bond contacts -->
    <g stroke-linecap="round" stroke-linejoin="round">
      <!-- Dashed H-bond & pi-stacking contacts to pocket residues -->
      <line x1="110" y1="176" x2="86" y2="162" stroke="#0b63ce" stroke-width="1.05" stroke-dasharray="2.6 2.2"/>
      <line x1="146" y1="164" x2="152" y2="132" stroke="#0d9488" stroke-width="1.05" stroke-dasharray="2.6 2.2"/>
      <line x1="168" y1="194" x2="196" y2="196" stroke="#0b63ce" stroke-width="1.05" stroke-dasharray="2.6 2.2"/>
      <line x1="138" y1="208" x2="124" y2="232" stroke="#0d9488" stroke-width="1.05" stroke-dasharray="2.6 2.2"/>

      <!-- Left pyrimidine / pyridine ring -->
      <polygon points="110,176 122,167 135,174 135,189 122,196 110,189" fill="#ffffff" fill-opacity=".86" stroke="#16202e" stroke-width="1.45"/>
      <line x1="114" y1="178" x2="122" y2="172" stroke="#0b63ce" stroke-width=".95"/>
      <line x1="131" y1="176" x2="131" y2="187" stroke="#0b63ce" stroke-width=".95"/>
      <!-- Amide linker -->
      <polyline points="135,174 146,164 158,172" fill="none" stroke="#16202e" stroke-width="1.5"/>
      <!-- Right phenyl / piperazine ring -->
      <polygon points="158,172 171,166 183,174 183,189 170,196 158,188" fill="#ffffff" fill-opacity=".86" stroke="#16202e" stroke-width="1.45"/>
      <circle cx="170.5" cy="181" r="6.2" fill="none" stroke="#0d9488" stroke-width=".85" stroke-dasharray="2.2 1.8"/>
      <!-- Vector ray to tether eyelet (220, 129) -->
      <line x1="183" y1="174" x2="218" y2="131" stroke="#0d9488" stroke-width="1.15" stroke-dasharray="3 2" opacity=".78"/>

      <!-- Heteroatom spheres -->
      <circle cx="110" cy="176" r="4.6" fill="#0b63ce" stroke="#ffffff" stroke-width="1.1"/>
      <text class="agx-atom" x="110" y="178.2" text-anchor="middle">N</text>
      <circle cx="146" cy="164" r="4.6" fill="#0d9488" stroke="#ffffff" stroke-width="1.1"/>
      <text class="agx-atom" x="146" y="166.2" text-anchor="middle">N</text>
      <circle cx="168" cy="195" r="4.5" fill="#dc2626" stroke="#ffffff" stroke-width="1.1"/>
      <text class="agx-atom" x="168" y="197.2" text-anchor="middle">O</text>
      <circle cx="135" cy="189" r="3.2" fill="#16202e" stroke="#ffffff" stroke-width=".8"/>
      <circle cx="183" cy="174" r="3.2" fill="#16202e" stroke="#ffffff" stroke-width=".8"/>

      <!-- Pocket residue anchors -->
      <circle cx="86" cy="162" r="2.6" fill="#ffffff" stroke="#0b63ce" stroke-width="1.1"/>
      <text class="agx-res" x="62" y="159">Met318</text>
      <circle cx="152" cy="132" r="2.6" fill="#ffffff" stroke="#0d9488" stroke-width="1.1"/>
      <text class="agx-res" x="157" y="133">Thr315</text>
      <circle cx="196" cy="196" r="2.6" fill="#ffffff" stroke="#0b63ce" stroke-width="1.1"/>
      <text class="agx-res" x="200" y="200">Asp381</text>
      <circle cx="124" cy="232" r="2.6" fill="#ffffff" stroke="#0d9488" stroke-width="1.1"/>
      <text class="agx-res" x="108" y="242">Phe382</text>
    </g>

    <!-- Bottom-left technical plate label & scale bar -->
    <g transform="translate(46 266)">
      <line x1="0" y1="6" x2="28" y2="6" stroke="#16202e" stroke-width="1.1"/>
      <line x1="0" y1="3.5" x2="0" y2="8.5" stroke="#16202e" stroke-width="1"/>
      <line x1="28" y1="3.5" x2="28" y2="8.5" stroke="#16202e" stroke-width="1"/>
      <text class="agx-keyh" x="34" y="8.5">5 Å · ACTIVE-SITE GRID BOX (ABL1 · STI)</text>
    </g>

    <!-- Tether anchor eyelet at exact (220, 129) -->
    <circle cx="220" cy="129" r="4.0" fill="#eef6ff" stroke="#0b63ce" stroke-width="1.1"/>
    <circle cx="220" cy="129" r="1.5" fill="#0d9488"/>
  </g>

  <!-- KITE & ΔpK RESIDUAL S-TAIL -->
  <g class="kite-svg-kite-group">
    <g class="agx-rise">
      <g class="agx-tether">
        <g class="agx-bank">
          <!-- L1 · Opaque ±1 pK tolerance ribbon -->
          <g transform="translate(440 100)"><g class="agx-j" style="--agx-a:1.2deg;animation-delay:-3.6s"><path d="M0 0C4.0 14.0 21.0 23.0 25.0 36.0" fill="none" stroke="#dcf1ee" stroke-width="12" stroke-dasharray="0 4.5 200"/><g transform="translate(25.0 36.0)"><g class="agx-j" style="--agx-a:1.8deg;animation-delay:-2.7s"><circle r="6" fill="#dcf1ee" stroke="none"/><path d="M0 0C4.0 12.0 -9.0 25.0 -4.0 38.0" fill="none" stroke="#dcf1ee" stroke-width="12"/><g transform="translate(-4.0 38.0)"><g class="agx-j" style="--agx-a:2.5deg;animation-delay:-1.8s"><circle r="6" fill="#dcf1ee" stroke="none"/><path d="M0 0C4.0 12.0 27.0 21.0 31.0 35.0" fill="none" stroke="#dcf1ee" stroke-width="12"/><g transform="translate(31.0 35.0)"><g class="agx-j" style="--agx-a:3.2deg;animation-delay:-0.9s"><circle r="6" fill="#dcf1ee" stroke="none"/><path d="M0 0C4.0 12.0 -1.0 24.0 12.0 36.0" fill="none" stroke="#dcf1ee" stroke-width="12" stroke-linecap="round"/><g transform="translate(12.0 36.0)"></g></g></g></g></g></g></g></g></g>

          <!-- L2 · Folded-paper architectural diamond sail centered at (440, 52): N(440,14), E(476,52), S(440,100), W(404,52) -->
          <path d="M440 14L476 52H440Z" fill="#fcfdff"/>
          <path d="M440 14L404 52H440Z" fill="#eef3f9"/>
          <path d="M476 52L440 100V52Z" fill="#e6edf6"/>
          <path d="M404 52L440 100V52Z" fill="#dae3ef"/>
          <!-- Subtle internal paper-rib tension creases -->
          <path d="M440 33L458 52L440 76L422 52Z" fill="none" stroke="#ffffff" stroke-width=".65" opacity=".75"/>
          <path d="M440 14L476 52 440 100 404 52Z" fill="none" stroke="#16202e" stroke-width="1.05" stroke-linejoin="round"/>
          <path d="M440 14V100M404 52H476" stroke="#16202e" stroke-width=".72" opacity=".68"/>

          <!-- L3 · 4-Engine convergence orbs -> 3-CNN · Boltz-2 hub -> south stem -->
          <g class="agx-s3-cnn">
            <path class="agx-wake agx-wake-c" d="M440 14V52" pathLength="100"/><path class="agx-orb agx-aura" d="M440 14V52" pathLength="100"/><path class="agx-orb agx-ball" d="M440 14V52" pathLength="100"/><path class="agx-orb agx-core" d="M440 14V52" pathLength="100"/>
            <path class="agx-wake agx-wake-c" d="M476 52H440" pathLength="100"/><path class="agx-orb agx-aura" d="M476 52H440" pathLength="100"/><path class="agx-orb agx-ball" d="M476 52H440" pathLength="100"/><path class="agx-orb agx-core" d="M476 52H440" pathLength="100"/>
            <path class="agx-wake agx-wake-c" d="M440 100V52" pathLength="100"/><path class="agx-orb agx-aura" d="M440 100V52" pathLength="100"/><path class="agx-orb agx-ball" d="M440 100V52" pathLength="100"/><path class="agx-orb agx-core" d="M440 100V52" pathLength="100"/>
            <path class="agx-wake agx-wake-c" d="M404 52H440" pathLength="100"/><path class="agx-orb agx-aura" d="M404 52H440" pathLength="100"/><path class="agx-orb agx-ball" d="M404 52H440" pathLength="100"/><path class="agx-orb agx-core" d="M404 52H440" pathLength="100"/>
          </g>
          <g class="agx-s4-stem agx-teal">
            <path class="agx-wake agx-wake-c" d="M440 52V100" pathLength="100"/><path class="agx-orb agx-aura" d="M440 52V100" pathLength="100"/><path class="agx-orb agx-ball" d="M440 52V100" pathLength="100"/><path class="agx-orb agx-core" d="M440 52V100" pathLength="100"/>
          </g>
          <path d="M440 52L404 20H394" fill="none" stroke="#0d9488" stroke-width=".6"/>
          <path class="agx-cnn-leader" d="M440 52L404 20H394" pathLength="100"/>
          <circle class="agx-hub-glow" cx="440" cy="52" r="5.6" fill="#2dd4bf" opacity="0"/>
          <circle class="agx-ping-hub" cx="440" cy="52" r="4.0" fill="none" stroke="#0d9488" stroke-width=".9"/>
          <circle cx="440" cy="52" r="3.2" fill="#0d9488" stroke="#ffffff" stroke-width="1"/>
          <circle class="agx-hub-glow" cx="440" cy="52" r="1.7" fill="#ffffff" opacity="0"/>
          <text class="agx-hubt" x="390" y="22.5" text-anchor="end">3-CNN · Boltz-2</text>

          <!-- L4 · 3-Point Balance Bridle + Stage 2 corner charge orbs -->
          <g class="kite-bridle-3pt" data-bridle-targets="VINA,KITE3,GNINA">
            <g stroke="#ffffff" stroke-width="1.75" stroke-linecap="round" opacity=".86">
              <line x1="425" y1="68" x2="404" y2="52"/>
              <line x1="425" y1="68" x2="440" y2="14"/>
              <line x1="425" y1="68" x2="476" y2="52"/>
            </g>
            <g stroke="#16202e" stroke-width=".82" stroke-linecap="round">
              <line x1="425" y1="68" x2="404" y2="52"/>
              <line x1="425" y1="68" x2="440" y2="14"/>
              <line x1="425" y1="68" x2="476" y2="52"/>
            </g>
            <g class="agx-s2-bridle">
              <path class="agx-wake agx-wake-c" d="M425 68L404 52" pathLength="100"/><path class="agx-orb agx-aura" d="M425 68L404 52" pathLength="100"/><path class="agx-orb agx-ball" d="M425 68L404 52" pathLength="100"/><path class="agx-orb agx-core" d="M425 68L404 52" pathLength="100"/>
              <path class="agx-wake agx-wake-c" d="M425 68L440 14" pathLength="100"/><path class="agx-orb agx-aura" d="M425 68L440 14" pathLength="100"/><path class="agx-orb agx-ball" d="M425 68L440 14" pathLength="100"/><path class="agx-orb agx-core" d="M425 68L440 14" pathLength="100"/>
              <path class="agx-wake agx-wake-c" d="M425 68L476 52" pathLength="100"/><path class="agx-orb agx-aura" d="M425 68L476 52" pathLength="100"/><path class="agx-orb agx-ball" d="M425 68L476 52" pathLength="100"/><path class="agx-orb agx-core" d="M425 68L476 52" pathLength="100"/>
              <path class="agx-wake agx-wake-c" d="M404 52L440 100" pathLength="100"/><path class="agx-orb agx-aura" d="M404 52L440 100" pathLength="100"/><path class="agx-orb agx-ball" d="M404 52L440 100" pathLength="100"/><path class="agx-orb agx-core" d="M404 52L440 100" pathLength="100"/>
              <path class="agx-wake agx-wake-c" d="M476 52L440 100" pathLength="100"/><path class="agx-orb agx-aura" d="M476 52L440 100" pathLength="100"/><path class="agx-orb agx-ball" d="M476 52L440 100" pathLength="100"/><path class="agx-orb agx-core" d="M476 52L440 100" pathLength="100"/>
            </g>
            <circle cx="425" cy="68" r="1.9" fill="#16202e" stroke="#ffffff" stroke-width=".8"/>
          </g>

          <!-- L5 · S-Curve ΔpK Residual Spine, Stage 5 Teal Orbs & 20 Engine-Glyph Scatter Points -->
          <g class="agx-s5-tail agx-teal" transform="translate(440 100)"><g class="agx-j agx-s5a" style="--agx-a:1.2deg;animation-delay:-3.6s"><path class="agx-spine" d="M0 0C4.0 14.0 21.0 23.0 25.0 36.0"/><line x1="10.96" y1="19.81" x2="14.04" y2="16.94" stroke="#0d9488" stroke-width=".55" opacity=".65"/><g class="agx-pt" style="--i:1"><line class="agx-wh" x1="4.25" y1="8.61" x2="1.68" y2="10.38"/><use class="agx-m" href="#agx-gd" transform="translate(1.68 10.38) scale(2.45)"/></g><g class="agx-pt" style="--i:2"><line class="agx-wh" x1="10.62" y1="16.34" x2="14.06" y2="13.18"/><use class="agx-m" href="#agx-gt" transform="translate(14.06 13.18) scale(2.45)"/></g><g class="agx-pt" style="--i:3"><line class="agx-wh agx-out" x1="17.43" y1="23.77" x2="12.09" y2="28.42"/><use class="agx-m" href="#agx-gs" transform="translate(12.09 28.42) scale(2.0)"/></g><g class="agx-pt" style="--i:4"><line class="agx-wh" x1="22.63" y1="30.75" x2="24.28" y2="29.77"/><use class="agx-m" href="#agx-gc" transform="translate(24.28 29.77) scale(2.85)"/></g><path class="agx-wake agx-wake-c" d="M0 0C4.0 14.0 21.0 23.0 25.0 36.0" pathLength="100"/><path class="agx-orb agx-aura" d="M0 0C4.0 14.0 21.0 23.0 25.0 36.0" pathLength="100"/><path class="agx-orb agx-ball" d="M0 0C4.0 14.0 21.0 23.0 25.0 36.0" pathLength="100"/><path class="agx-orb agx-core" d="M0 0C4.0 14.0 21.0 23.0 25.0 36.0" pathLength="100"/><g transform="translate(25.0 36.0)"><g class="agx-j agx-s5b" style="--agx-a:1.8deg;animation-delay:-2.7s"><path class="agx-spine" d="M0 0C4.0 12.0 -9.0 25.0 -4.0 38.0"/><line x1="-4.37" y1="17.96" x2="-0.38" y2="19.29" stroke="#0d9488" stroke-width=".55" opacity=".65"/><g class="agx-pt" style="--i:5"><line class="agx-wh" x1="0.77" y1="4.36" x2="-1.87" y2="4.45"/><use class="agx-m" href="#agx-gd" transform="translate(-1.87 4.45) scale(2.45)"/></g><g class="agx-pt" style="--i:6"><line class="agx-wh agx-out" x1="-0.05" y1="11.04" x2="7.18" y2="12.81"/><use class="agx-m" href="#agx-gt" transform="translate(7.18 12.81) scale(2.0)"/></g><g class="agx-pt" style="--i:7"><line class="agx-wh" x1="-2.12" y1="17.86" x2="-3.60" y2="17.37"/><use class="agx-m" href="#agx-gc" transform="translate(-3.60 17.37) scale(2.85)"/></g><g class="agx-pt" style="--i:8"><line class="agx-wh" x1="-4.42" y1="25.55" x2="-8.86" y2="24.54"/><use class="agx-m" href="#agx-gs" transform="translate(-8.86 24.54) scale(2.45)"/></g><g class="agx-pt" style="--i:9"><line class="agx-wh" x1="-5.08" y1="33.32" x2="-2.21" y2="33.06"/><use class="agx-m" href="#agx-gc" transform="translate(-2.21 33.06) scale(2.85)"/></g><path class="agx-wake agx-wake-c" d="M0 0C4.0 12.0 -9.0 25.0 -4.0 38.0" pathLength="100"/><path class="agx-orb agx-aura" d="M0 0C4.0 12.0 -9.0 25.0 -4.0 38.0" pathLength="100"/><path class="agx-orb agx-ball" d="M0 0C4.0 12.0 -9.0 25.0 -4.0 38.0" pathLength="100"/><path class="agx-orb agx-core" d="M0 0C4.0 12.0 -9.0 25.0 -4.0 38.0" pathLength="100"/><g transform="translate(-4.0 38.0)"><g class="agx-j agx-s5c" style="--agx-a:2.5deg;animation-delay:-1.8s"><path class="agx-spine" d="M0 0C4.0 12.0 27.0 21.0 31.0 35.0"/><line x1="14.17" y1="18.38" x2="16.83" y2="15.12" stroke="#0d9488" stroke-width=".55" opacity=".65"/><g class="agx-pt" style="--i:10"><line class="agx-wh" x1="2.69" y1="4.89" x2="7.28" y2="1.41"/><use class="agx-m" href="#agx-gs" transform="translate(7.28 1.41) scale(2.45)"/></g><g class="agx-pt" style="--i:11"><line class="agx-wh" x1="9.18" y1="11.51" x2="6.74" y2="14.32"/><use class="agx-m" href="#agx-gc" transform="translate(6.74 14.32) scale(2.85)"/></g><g class="agx-pt" style="--i:12"><line class="agx-wh" x1="16.31" y1="17.41" x2="17.22" y2="16.30"/><use class="agx-m" href="#agx-gt" transform="translate(17.22 16.30) scale(2.45)"/></g><g class="agx-pt" style="--i:13"><line class="agx-wh" x1="24.01" y1="24.24" x2="21.95" y2="26.26"/><use class="agx-m" href="#agx-gd" transform="translate(21.95 26.26) scale(2.45)"/></g><g class="agx-pt" style="--i:14"><line class="agx-wh" x1="29.27" y1="30.94" x2="31.15" y2="29.88"/><use class="agx-m" href="#agx-gc" transform="translate(31.15 29.88) scale(2.85)"/></g><path class="agx-wake agx-wake-c" d="M0 0C4.0 12.0 27.0 21.0 31.0 35.0" pathLength="100"/><path class="agx-orb agx-aura" d="M0 0C4.0 12.0 27.0 21.0 31.0 35.0" pathLength="100"/><path class="agx-orb agx-ball" d="M0 0C4.0 12.0 27.0 21.0 31.0 35.0" pathLength="100"/><path class="agx-orb agx-core" d="M0 0C4.0 12.0 27.0 21.0 31.0 35.0" pathLength="100"/><g transform="translate(31.0 35.0)"><g class="agx-j agx-s5d" style="--agx-a:3.2deg;animation-delay:-0.9s"><path class="agx-spine" d="M0 0C4.0 12.0 -1.0 24.0 12.0 36.0"/><line x1="0.55" y1="18.30" x2="4.70" y2="17.70" stroke="#0d9488" stroke-width=".55" opacity=".65"/><g class="agx-pt" style="--i:15"><line class="agx-wh" x1="1.22" y1="5.04" x2="-2.80" y2="5.71"/><use class="agx-m" href="#agx-gs" transform="translate(-2.80 5.71) scale(2.45)"/></g><g class="agx-pt" style="--i:16"><line class="agx-wh" x1="2.02" y1="12.24" x2="4.65" y2="12.02"/><use class="agx-m" href="#agx-gc" transform="translate(4.65 12.02) scale(2.85)"/></g><g class="agx-pt" style="--i:17"><line class="agx-wh" x1="2.86" y1="19.44" x2="1.20" y2="19.74"/><use class="agx-m" href="#agx-gt" transform="translate(1.20 19.74) scale(2.45)"/></g><g class="agx-pt" style="--i:18"><line class="agx-wh" x1="5.04" y1="26.64" x2="6.89" y2="25.79"/><use class="agx-m" href="#agx-gs" transform="translate(6.89 25.79) scale(2.45)"/></g><g class="agx-pt" style="--i:19"><line class="agx-wh" x1="9.21" y1="33.12" x2="8.57" y2="33.67"/><g transform="translate(8.57 33.67)"><polygon points="0,-7.8 6.75,-3.9 6.75,3.9 0,7.8 -6.75,3.9 -6.75,-3.9" fill="none" stroke="#0d9488" stroke-width=".55" opacity=".55"/><circle r="5.0" fill="none" stroke="#0d9488" stroke-width=".85"/><circle class="agx-ping-lead" r="5.0" fill="none" stroke="#0d9488" stroke-width=".75"/><use class="agx-m agx-m-lead" href="#agx-gc" transform="scale(3.2)"/></g></g><path class="agx-wake agx-wake-c" d="M0 0C4.0 12.0 -1.0 24.0 12.0 36.0" pathLength="100"/><path class="agx-orb agx-aura" d="M0 0C4.0 12.0 -1.0 24.0 12.0 36.0" pathLength="100"/><path class="agx-orb agx-ball" d="M0 0C4.0 12.0 -1.0 24.0 12.0 36.0" pathLength="100"/><path class="agx-orb agx-core" d="M0 0C4.0 12.0 -1.0 24.0 12.0 36.0" pathLength="100"/><g transform="translate(12.0 36.0)"></g></g></g></g></g></g></g></g></g>

          <!-- L6 · 4 Equal-Area Engine Vertices -->
          <g><title>KITE3 — Manifold / Native Torsion</title><use class="agx-m" href="#agx-gc" transform="translate(440 14) scale(3.25)"/><text class="agx-eng" x="448" y="16.5">KITE3</text></g>
          <g><title>GNINA — 3D-CNN Monte Carlo</title><use class="agx-m" href="#agx-gs" transform="translate(476 52) scale(3.25)"/><text class="agx-eng" x="484" y="55">GNINA</text></g>
          <g><title>KITE-GA — Hop Island GA</title><use class="agx-m" href="#agx-gt" transform="translate(440 100) scale(3.25)"/><text class="agx-eng" x="430" y="109" text-anchor="end">KITE-GA</text></g>
          <g><title>VINA — QVina2 / Vina 1.2.7</title><use class="agx-m" href="#agx-gd" transform="translate(404 52) scale(3.25)"/><text class="agx-eng" x="396" y="55" text-anchor="end">VINA</text></g>
        </g>

        <!-- Main Catenary Kite Line + Stage 1 Light Orb painted ABOVE sail to Bridle Knot (425, 68) -->
        <path d="M220 129Q330 110 425 68" fill="none" stroke="#16202e" stroke-width=".95" stroke-linecap="round"/>
        <g class="agx-s1-line">
          <path class="agx-wake agx-wake-c" d="M220 129Q330 110 425 68" pathLength="100"/><path class="agx-orb agx-aura" d="M220 129Q330 110 425 68" pathLength="100"/><path class="agx-orb agx-ball" d="M220 129Q330 110 425 68" pathLength="100"/><path class="agx-orb agx-core" d="M220 129Q330 110 425 68" pathLength="100"/>
        </g>
        <circle class="agx-ping-hand" cx="220" cy="129" r="3.4" fill="none" stroke="#0b63ce" stroke-width=".85"/>
        <circle class="agx-ping-knot" cx="425" cy="68" r="3.8" fill="none" stroke="#0b63ce" stroke-width=".9"/>
        <circle cx="425" cy="68" r="1.4" fill="#16202e"/>
      </g>
    </g>
  </g>

  <!-- Monograph Figure Colophon (bottom-center-left of tail, crisp & balanced) -->
  <g transform="translate(262 238)">
    <path d="M0 0H186" stroke="#dce3ed" stroke-width=".65"/>
    <text class="agx-keyh" x="0" y="10">KITE ENSEMBLE · ILLUSTRATIVE SET (n = 20)</text>
    <path d="M0 20H10" stroke="#dcf1ee" stroke-width="5.5"/>
    <path d="M0 20H10" stroke="#0d9488" stroke-width=".9"/>
    <text class="agx-note" x="15" y="22.5">ΔpK = pK_pred − pK_exp · ±1.0 pK band (r = 0.91)</text>
    <g transform="translate(5 34)">
      <polygon points="0,-3.6 3.1,-1.8 3.1,1.8 0,3.6 -3.1,1.8 -3.1,-1.8" fill="none" stroke="#0d9488" stroke-width=".6"/>
      <circle r="1.7" fill="#0d9488"/>
    </g>
    <text class="agx-lead" x="15" y="36.5">lead · pK 9.8 · 0.16 nM (● KITE3 ■ GNINA ▲ GA ◆ VINA)</text>
  </g>

  <rect x=".5" y=".5" width="559" height="314" rx="14" fill="none" stroke="#d6dde8" pointer-events="none"/>
</svg>`;

export const WELCOME_SCENES = [
  {
    id: 'antigravity',
    model: 'KITE Plate',
    title: 'Ensemble Docking & Affinity',
    trTitle: 'Bağlanma Cebi · 4-Motor Uçurtma & ΔpK Kuyruğu',
    caption: 'Active-site grid box · VINA · KITE3 · GNINA 3-point bridle · 3-CNN · Boltz-2 hub & ΔpK tail',
    svg: AG_SCENE_SVG,
  },
];

export function getWelcomeSceneById(id) {
  const key = String(id || '').trim().toLowerCase();
  return WELCOME_SCENES.find((s) => s.id === key) || WELCOME_SCENES[0];
}

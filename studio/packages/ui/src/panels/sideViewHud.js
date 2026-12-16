import { createDefaultViewOptics, normalizeViewOptics } from '@kite-studio/scene';

/**
 * Pure depth-to-canvas coordinate helper for Chimera-style Side View HUD.
 */
export function computeSideViewMapping(width, height, profile = {}) {
  const padL = 34;
  const padR = 14;
  const padT = 22;
  const padB = 22;
  const plotW = Math.max(60, width - padL - padR);
  const plotH = Math.max(40, height - padT - padB);
  const camDist = Math.max(8, Number(profile.camDist || 42));

  let maxSpan = Math.max(36, camDist * 0.95);
  const pts = Array.isArray(profile.points) ? profile.points : [];
  for (let i = 0; i < pts.length; i++) {
    const z = Number(pts[i][0] || 0);
    if (Number.isFinite(z)) {
      const a = Math.abs(z) + 10;
      if (a > maxSpan) maxSpan = a;
    }
  }
  const nearOff = Number.isFinite(Number(profile.nearOffset)) ? Number(profile.nearOffset) : -28;
  const farOff = Number.isFinite(Number(profile.farOffset)) ? Number(profile.farOffset) : 28;
  const zMin = Math.min(-camDist * 0.92, nearOff - 8, -maxSpan * 0.85);
  const zMax = Math.max(32, farOff + 10, maxSpan * 0.85);
  const zSpan = Math.max(20, zMax - zMin);

  const zToX = (zRel) => padL + ((zRel - zMin) / zSpan) * plotW;
  const xToZ = (px) => zMin + ((px - padL) / plotW) * zSpan;

  let yExtent = 28;
  for (let i = 0; i < pts.length; i++) {
    const v = Math.abs(Number(pts[i][1] || 0));
    if (Number.isFinite(v) && v + 6 > yExtent) yExtent = v + 6;
  }
  yExtent = Math.min(140, yExtent);
  const midY = padT + plotH * 0.5;
  const yToPy = (v) => midY - (v / yExtent) * (plotH * 0.44);

  return {
    padL,
    padR,
    padT,
    padB,
    plotW,
    plotH,
    midY,
    camDist,
    zMin,
    zMax,
    yExtent,
    zToX,
    xToZ,
    yToPy,
  };
}

/**
 * Interactive floating Chimera-style 2D Side View Mini-HUD for View Clipping, Tomography Slide,
 * Depth Fog Zones, Camera FOV Cone / Ortho Rails, and Capped Slicing.
 */
export class SideViewHud {
  constructor(
    containerEl,
    {
      title = 'Side View',
      onOpticsChange = null,
      onAutoPocketSlab = null,
      onReset = null,
      onClose = null,
    } = {}
  ) {
    this.containerEl = containerEl || null;
    this._onOpticsChange = typeof onOpticsChange === 'function' ? onOpticsChange : null;
    this._onAutoPocketSlab = typeof onAutoPocketSlab === 'function' ? onAutoPocketSlab : null;
    this._onReset = typeof onReset === 'function' ? onReset : null;
    this._onClose = typeof onClose === 'function' ? onClose : null;

    this._vo = createDefaultViewOptics();
    this._profile = {
      camDist: 42,
      nearOffset: this._vo.slabNearOffset,
      farOffset: this._vo.slabFarOffset,
      focusOffset: this._vo.focusOffset,
      clearHalfWidth: this._vo.fogClearHalfWidth,
      fovDeg: this._vo.fovDeg,
      projection: this._vo.projection,
      orthoScale: this._vo.orthoScale,
      points: [],
    };
    this._visible = false;
    this._dragMode = null;
    this._dragStartZ = 0;
    this._dragStartNear = 0;
    this._dragStartFar = 0;
    this._dragStartFocus = 0;
    this._disposed = false;

    this.rootEl = null;
    this.canvasEl = null;
    this._ctx = null;
    this._readoutEl = null;
    this._chipEls = {};

    const doc = this.containerEl?.ownerDocument || (typeof document !== 'undefined' ? document : null);
    if (this.containerEl && typeof doc?.createElement === 'function') {
      this._buildDom(title, doc);
    }
  }

  _buildDom(title, doc = null) {
    const ownerDoc = doc || this.containerEl?.ownerDocument || (typeof document !== 'undefined' ? document : null);
    if (!this.containerEl || typeof ownerDoc?.createElement !== 'function') return;
    const root = ownerDoc.createElement('div');
    if (!root) return;
    root.className = 'kite-sideview-hud';
    root.style.display = 'none';
    root.setAttribute('role', 'region');
    root.setAttribute('aria-label', `${title} Clipping and Depth Fog HUD`);

    root.innerHTML = `
      <div class="kite-sideview-head">
        <span class="kite-sideview-title">${title} · Depth &amp; Slab</span>
        <div class="kite-sideview-head-actions">
          <button type="button" class="kite-chip sm" data-sv-act="auto" title="Auto-fit near/far clipping slab around binding pocket">Auto</button>
          <button type="button" class="kite-chip sm" data-sv-act="reset" title="Reset view clipping, fog, and slice">Reset</button>
          <button type="button" class="kite-chip sm" data-sv-act="close" title="Hide Side View HUD" aria-label="Close Side View">×</button>
        </div>
      </div>
      <div class="kite-sideview-canvas-wrap">
        <canvas class="kite-sideview-canvas" width="296" height="156"></canvas>
      </div>
      <div class="kite-sideview-readout">Full depth · Clear ±8.0 Å</div>
      <div class="kite-sideview-chips">
        <button type="button" class="kite-chip sm" data-sv-toggle="slab" aria-pressed="false" title="Toggle Near/Far Slab Clipping">Slab</button>
        <button type="button" class="kite-chip sm" data-sv-toggle="lock" aria-pressed="false" title="Lock slab thickness for tomography sliding">Lock CT</button>
        <button type="button" class="kite-chip sm" data-sv-toggle="fog" aria-pressed="false" title="Toggle Front + Back Depth Fog">Fog</button>
        <button type="button" class="kite-chip sm" data-sv-toggle="slice" aria-pressed="false" title="Toggle Capped View Plane Slice">Slice</button>
        <button type="button" class="kite-chip sm" data-sv-toggle="ortho" aria-pressed="false" title="Toggle Orthographic Projection">Ortho</button>
      </div>
    `;

    this.containerEl.appendChild(root);
    this.rootEl = root;
    this.canvasEl = root.querySelector('.kite-sideview-canvas');
    this._ctx = this.canvasEl?.getContext?.('2d') || null;
    this._readoutEl = root.querySelector('.kite-sideview-readout');

    ['slab', 'lock', 'fog', 'slice', 'ortho'].forEach((k) => {
      this._chipEls[k] = root.querySelector(`[data-sv-toggle="${k}"]`);
    });

    root.querySelector('[data-sv-act="auto"]')?.addEventListener('click', () => {
      this._onAutoPocketSlab?.();
    });
    root.querySelector('[data-sv-act="reset"]')?.addEventListener('click', () => {
      this._onReset?.();
    });
    root.querySelector('[data-sv-act="close"]')?.addEventListener('click', () => {
      this.setVisible(false);
      this._onClose?.();
    });

    this._chipEls.slab?.addEventListener('click', () => {
      this._emitPatch({ slabEnabled: !this._vo.slabEnabled });
    });
    this._chipEls.lock?.addEventListener('click', () => {
      this._emitPatch({ slabLockThickness: !this._vo.slabLockThickness, slabEnabled: true });
    });
    this._chipEls.fog?.addEventListener('click', () => {
      const nextOn = !this._vo.fogEnabled;
      const patch = { fogEnabled: nextOn };
      if (nextOn && this._vo.fogFrontIntensity <= 0 && this._vo.fogBackIntensity <= 0) {
        patch.fogBackIntensity = 0.6;
      }
      this._emitPatch(patch);
    });
    this._chipEls.slice?.addEventListener('click', () => {
      const isActive = this._vo.sliceMode !== 'none';
      this._emitPatch({ sliceMode: isActive ? 'none' : 'view-plane' });
    });
    this._chipEls.ortho?.addEventListener('click', () => {
      this._emitPatch({
        projection: this._vo.projection === 'orthographic' ? 'perspective' : 'orthographic',
      });
    });

    this._bindCanvasDrag();
    this._syncChipsAndReadout();
    this.redraw();
  }

  _emitPatch(patch) {
    this._vo = normalizeViewOptics({ ...this._vo, ...patch });
    this._syncChipsAndReadout();
    this.redraw();
    this._onOpticsChange?.({ ...this._vo });
  }

  _getCssCanvasSize() {
    const w = this.canvasEl?.clientWidth || 296;
    const h = this.canvasEl?.clientHeight || 156;
    return { w: Math.max(180, w), h: Math.max(100, h) };
  }

  _bindCanvasDrag() {
    const c = this.canvasEl;
    if (!c) return;

    const getLocalCoords = (ev) => {
      const rect = c.getBoundingClientRect();
      return {
        x: ev.clientX - rect.left,
        y: ev.clientY - rect.top,
      };
    };

    const pickHandle = (x, y) => {
      const { w, h } = this._getCssCanvasSize();
      const map = computeSideViewMapping(w, h, this._profile);
      const xNear = map.zToX(this._vo.slabNearOffset);
      const xFar = map.zToX(this._vo.slabFarOffset);
      const xFocus = map.zToX(this._vo.focusOffset);

      if (Math.abs(x - xFocus) <= 10 && Math.abs(y - map.midY) <= 14) {
        return 'focus';
      }
      if (y <= map.padT + 14 && x >= Math.min(xNear, xFar) - 4 && x <= Math.max(xNear, xFar) + 4) {
        return 'slide';
      }
      const dNear = Math.abs(x - xNear);
      const dFar = Math.abs(x - xFar);
      if (dNear <= 9 && (dNear <= dFar || dFar > 9)) {
        return this._vo.slabLockThickness ? 'slide' : 'near';
      }
      if (dFar <= 9) {
        return this._vo.slabLockThickness ? 'slide' : 'far';
      }
      if (Math.abs(x - xFocus) <= 8) {
        return 'focus';
      }
      if (x > xNear + 6 && x < xFar - 6 && y >= map.padT && y <= map.padT + map.plotH) {
        return 'slide';
      }
      return null;
    };

    c.addEventListener('pointerdown', (ev) => {
      if (this._disposed) return;
      const { x, y } = getLocalCoords(ev);
      const hit = pickHandle(x, y);
      if (!hit) return;
      const { w, h } = this._getCssCanvasSize();
      const map = computeSideViewMapping(w, h, this._profile);
      this._dragMode = hit;
      this._dragStartZ = map.xToZ(x);
      this._dragStartNear = this._vo.slabNearOffset;
      this._dragStartFar = this._vo.slabFarOffset;
      this._dragStartFocus = this._vo.focusOffset;
      c.setPointerCapture?.(ev.pointerId);
      ev.preventDefault();
    });

    c.addEventListener('pointermove', (ev) => {
      if (this._disposed) return;
      const { x, y } = getLocalCoords(ev);
      if (!this._dragMode) {
        const hover = pickHandle(x, y);
        c.style.cursor = hover === 'slide' ? 'grab' : hover ? 'ew-resize' : 'default';
        return;
      }
      c.style.cursor = this._dragMode === 'slide' ? 'grabbing' : 'ew-resize';
      const { w, h } = this._getCssCanvasSize();
      const map = computeSideViewMapping(w, h, this._profile);
      const curZ = map.xToZ(x);
      const dz = curZ - this._dragStartZ;

      if (this._dragMode === 'near') {
        const nextNear = Math.max(-180, Math.min(this._dragStartFar - 1.5, Math.round((this._dragStartNear + dz) * 2) / 2));
        this._emitPatch({ slabEnabled: true, slabNearOffset: nextNear });
      } else if (this._dragMode === 'far') {
        const nextFar = Math.min(180, Math.max(this._dragStartNear + 1.5, Math.round((this._dragStartFar + dz) * 2) / 2));
        this._emitPatch({ slabEnabled: true, slabFarOffset: nextFar });
      } else if (this._dragMode === 'slide') {
        const thick = Math.max(1.5, this._dragStartFar - this._dragStartNear);
        const minShift = -180 - this._dragStartNear;
        const maxShift = 180 - this._dragStartFar;
        const clampedDz = Math.max(minShift, Math.min(maxShift, dz));
        const nextNear = Math.round((this._dragStartNear + clampedDz) * 2) / 2;
        const nextFar = Math.round((nextNear + thick) * 2) / 2;
        this._emitPatch({
          slabEnabled: true,
          slabNearOffset: nextNear,
          slabFarOffset: nextFar,
        });
      } else if (this._dragMode === 'focus') {
        const nextFocus = Math.max(-120, Math.min(120, Math.round((this._dragStartFocus + dz) * 2) / 2));
        this._emitPatch({ focusOffset: nextFocus });
      }
    });

    const endDrag = (ev) => {
      if (!this._dragMode) return;
      this._dragMode = null;
      c.style.cursor = 'default';
      c.releasePointerCapture?.(ev.pointerId);
    };
    c.addEventListener('pointerup', endDrag);
    c.addEventListener('pointercancel', endDrag);
  }

  _syncChipsAndReadout() {
    const vo = this._vo;
    const setActive = (el, active) => {
      if (!el) return;
      el.classList.toggle('active', Boolean(active));
      el.setAttribute('aria-pressed', active ? 'true' : 'false');
    };
    setActive(this._chipEls.slab, vo.slabEnabled);
    setActive(this._chipEls.lock, vo.slabLockThickness);
    setActive(this._chipEls.fog, vo.fogEnabled);
    setActive(this._chipEls.slice, vo.sliceMode !== 'none');
    setActive(this._chipEls.ortho, vo.projection === 'orthographic');

    if (this._readoutEl) {
      const slabTxt = vo.slabEnabled
        ? `Slab ${vo.slabNearOffset >= 0 ? '+' : ''}${vo.slabNearOffset.toFixed(1)}..${vo.slabFarOffset >= 0 ? '+' : ''}${vo.slabFarOffset.toFixed(1)} Å`
        : 'Full depth';
      const fogTxt = vo.fogEnabled
        ? `Fog F${Math.round(vo.fogFrontIntensity * 100)}%/B${Math.round(vo.fogBackIntensity * 100)}%`
        : 'Fog Off';
      const sliceTxt = vo.sliceMode !== 'none' ? ` · Slice: ${vo.sliceMode}` : '';
      this._readoutEl.textContent = `${slabTxt} · Focus ${vo.focusOffset >= 0 ? '+' : ''}${vo.focusOffset.toFixed(1)} Å · ${fogTxt}${sliceTxt}`;
    }
  }

  setState(viewOptics, profile = null) {
    this._vo = normalizeViewOptics(viewOptics);
    if (profile && typeof profile === 'object') {
      this._profile = {
        ...this._profile,
        ...profile,
        points: Array.isArray(profile.points) ? profile.points : this._profile.points,
      };
    }
    this._syncChipsAndReadout();
    if (this._visible) {
      this.redraw();
    }
  }

  setVisible(visible) {
    this._visible = Boolean(visible);
    if (this.rootEl) {
      this.rootEl.style.display = this._visible ? 'block' : 'none';
    }
    if (this._visible) {
      this.redraw();
    }
  }

  isVisible() {
    return this._visible;
  }

  redraw() {
    const c = this.canvasEl;
    const ctx = this._ctx;
    if (!c || !ctx || this._disposed) return;

    const { w, h } = this._getCssCanvasSize();
    const dpr = Math.min(globalThis.devicePixelRatio || 1, 2);
    const pxW = Math.round(w * dpr);
    const pxH = Math.round(h * dpr);
    if (c.width !== pxW || c.height !== pxH) {
      c.width = pxW;
      c.height = pxH;
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    // Light scientific background
    ctx.fillStyle = '#f8fafc';
    ctx.fillRect(0, 0, w, h);

    const vo = this._vo;
    const map = computeSideViewMapping(w, h, this._profile);
    const { padL, padT, plotW, plotH, midY, zToX, yToPy, camDist } = map;

    const xNear = Math.max(padL, Math.min(padL + plotW, zToX(vo.slabNearOffset)));
    const xFar = Math.max(padL, Math.min(padL + plotW, zToX(vo.slabFarOffset)));
    const xFocus = Math.max(padL, Math.min(padL + plotW, zToX(vo.focusOffset)));
    const xClearStart = Math.max(padL, zToX(vo.focusOffset - vo.fogClearHalfWidth));
    const xClearEnd = Math.min(padL + plotW, zToX(vo.focusOffset + vo.fogClearHalfWidth));

    // Plot interior
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(padL, padT, plotW, plotH);

    // Fog & Focus Zone shading
    if (vo.fogEnabled) {
      if (vo.fogFrontIntensity > 0.005 && xClearStart > padL) {
        const gFront = ctx.createLinearGradient(padL, 0, xClearStart, 0);
        gFront.addColorStop(0, `rgba(148, 163, 184, ${(0.42 * vo.fogFrontIntensity).toFixed(3)})`);
        gFront.addColorStop(1, 'rgba(148, 163, 184, 0.02)');
        ctx.fillStyle = gFront;
        ctx.fillRect(padL, padT, xClearStart - padL, plotH);
      }
      if (vo.fogBackIntensity > 0.005 && padL + plotW > xClearEnd) {
        const gBack = ctx.createLinearGradient(xClearEnd, 0, padL + plotW, 0);
        gBack.addColorStop(0, 'rgba(148, 163, 184, 0.02)');
        gBack.addColorStop(1, `rgba(100, 116, 139, ${(0.46 * vo.fogBackIntensity).toFixed(3)})`);
        ctx.fillStyle = gBack;
        ctx.fillRect(xClearEnd, padT, padL + plotW - xClearEnd, plotH);
      }
      ctx.fillStyle = 'rgba(11, 99, 206, 0.055)';
      ctx.fillRect(xClearStart, padT, Math.max(1, xClearEnd - xClearStart), plotH);
    }

    // Outside-slab shading when slab is active
    if (vo.slabEnabled) {
      ctx.fillStyle = 'rgba(15, 23, 42, 0.075)';
      if (xNear > padL) ctx.fillRect(padL, padT, xNear - padL, plotH);
      if (padL + plotW > xFar) ctx.fillRect(xFar, padT, padL + plotW - xFar, plotH);
    }

    // Center optical axis
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, midY);
    ctx.lineTo(padL + plotW, midY);
    ctx.stroke();
    ctx.setLineDash([]);

    // Camera FOV cone / Orthographic rails
    const eyeX = Math.max(8, Math.min(padL - 4, zToX(-camDist)));
    ctx.strokeStyle = 'rgba(11, 99, 206, 0.42)';
    ctx.lineWidth = 1.2;
    if (vo.projection === 'orthographic') {
      const halfSpanPx = Math.min(plotH * 0.46, Math.max(12, ((vo.orthoScale * 0.5) / map.yExtent) * plotH * 0.44));
      ctx.beginPath();
      ctx.moveTo(padL, midY - halfSpanPx);
      ctx.lineTo(padL + plotW, midY - halfSpanPx);
      ctx.moveTo(padL, midY + halfSpanPx);
      ctx.lineTo(padL + plotW, midY + halfSpanPx);
      ctx.stroke();
    } else {
      const tanHalf = Math.tan((vo.fovDeg * Math.PI) / 360);
      const yAtEnd = Math.min(plotH * 0.48, ((map.zMax + camDist) * tanHalf / map.yExtent) * plotH * 0.44);
      const yAtStart = Math.min(plotH * 0.48, (Math.max(1, map.zMin + camDist) * tanHalf / map.yExtent) * plotH * 0.44);
      ctx.beginPath();
      ctx.moveTo(padL, midY - yAtStart);
      ctx.lineTo(padL + plotW, midY - yAtEnd);
      ctx.moveTo(padL, midY + yAtStart);
      ctx.lineTo(padL + plotW, midY + yAtEnd);
      ctx.stroke();
    }

    // Camera eye icon on left
    ctx.fillStyle = '#0b63ce';
    ctx.beginPath();
    ctx.moveTo(eyeX + 8, midY - 5);
    ctx.lineTo(eyeX + 16, midY);
    ctx.lineTo(eyeX + 8, midY + 5);
    ctx.closePath();
    ctx.fill();
    ctx.fillRect(eyeX, midY - 4, 9, 8);

    // Plot border
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);

    // Side-elevation receptor and ligand points
    const pts = Array.isArray(this._profile.points) ? this._profile.points : [];
    ctx.fillStyle = 'rgba(71, 85, 105, 0.52)';
    for (let i = 0; i < pts.length; i++) {
      if (pts[i][2]) continue;
      const px = zToX(pts[i][0]);
      const py = yToPy(pts[i][1]);
      if (px < padL || px > padL + plotW || py < padT || py > padT + plotH) continue;
      ctx.fillRect(px - 1.1, py - 1.1, 2.2, 2.2);
    }
    ctx.fillStyle = '#0b63ce';
    for (let i = 0; i < pts.length; i++) {
      if (!pts[i][2]) continue;
      const px = zToX(pts[i][0]);
      const py = yToPy(pts[i][1]);
      if (px < padL || px > padL + plotW || py < padT || py > padT + plotH) continue;
      ctx.beginPath();
      ctx.arc(px, py, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // Focus line + diamond handle
    ctx.strokeStyle = 'rgba(217, 119, 6, 0.78)';
    ctx.lineWidth = 1.25;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(xFocus, padT);
    ctx.lineTo(xFocus, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = '#d97706';
    ctx.beginPath();
    ctx.moveTo(xFocus, midY - 6);
    ctx.lineTo(xFocus + 6, midY);
    ctx.lineTo(xFocus, midY + 6);
    ctx.lineTo(xFocus - 6, midY);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Tomography slide bar connecting Near and Far
    const slabColor = vo.slabEnabled ? '#0b63ce' : '#94a3b8';
    ctx.fillStyle = slabColor;
    ctx.fillRect(Math.min(xNear, xFar), padT - 6, Math.max(4, Math.abs(xFar - xNear)), 4);

    // Near & Far clipping vertical lines
    const drawClipLine = (lx, label, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = vo.slabEnabled ? 2.0 : 1.2;
      ctx.beginPath();
      ctx.moveTo(lx, padT - 4);
      ctx.lineTo(lx, padT + plotH + 2);
      ctx.stroke();

      ctx.fillStyle = color;
      ctx.fillRect(lx - 7, padT - 16, 14, 12);
      ctx.fillStyle = '#ffffff';
      ctx.font = '700 8.5px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, lx, padT - 10);
    };
    drawClipLine(xNear, 'N', slabColor);
    drawClipLine(xFar, 'F', vo.slabEnabled ? '#0f766e' : '#94a3b8');

    // Bottom axis labels
    ctx.fillStyle = '#64748b';
    ctx.font = '600 9.5px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('Eye', padL, padT + plotH + 5);
    ctx.textAlign = 'center';
    ctx.fillText('0 Å', Math.max(padL + 16, Math.min(padL + plotW - 16, zToX(0))), padT + plotH + 5);
    ctx.textAlign = 'right';
    ctx.fillText(`+${Math.round(map.zMax)} Å`, padL + plotW, padT + plotH + 5);

    ctx.restore();
  }

  dispose() {
    this._disposed = true;
    if (this.rootEl?.parentElement) {
      this.rootEl.parentElement.removeChild(this.rootEl);
    }
    this.rootEl = null;
    this.canvasEl = null;
    this._ctx = null;
  }
}

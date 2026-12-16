const IFP_BADGE_MAP = Object.freeze({
  HydrogenBond: { code: 'HB', cls: 'hb', title: 'Hydrogen Bond' },
  Hydrophobic: { code: 'HY', cls: 'hy', title: 'Hydrophobic' },
  SaltBridge: { code: 'SB', cls: 'sb', title: 'Salt Bridge' },
  HalogenBond: { code: 'XB', cls: 'xb', title: 'Halogen Bond' },
  PiStacking: { code: 'PI', cls: 'pi', title: 'Pi Stacking' },
  PiPi: { code: 'PI', cls: 'pi', title: 'Pi-Pi' },
  CationPi: { code: 'CP', cls: 'cp', title: 'Cation-Pi' },
  MetalCoordination: { code: 'MC', cls: 'mc', title: 'Metal Coordination' },
  WaterBridge: { code: 'WB', cls: 'wb', title: 'Water Bridge' },
});

function formatIfpChip(kind, escapeHtml) {
  const key = String(kind || '').trim();
  const meta = IFP_BADGE_MAP[key] || {
    code: key.slice(0, 2).toUpperCase() || '?',
    cls: 'other',
    title: key,
  };
  return `<span class="kite-ifp-chip is-${meta.cls}" title="${escapeHtml(meta.title)}">${escapeHtml(meta.code)}</span>`;
}

export function renderPoseComparisonCardHtml() {
  return `
    <section class="kite-card" id="pose-comparison-card">
      <div class="kite-card-header">
        <span class="kite-card-title">Comparative Pose &amp; IFP Explorer</span>
        <div class="kite-header-actions">
          <span class="kite-badge" id="pose-compare-schema-badge">kite-ifp-v2</span>
          <button id="btn-refresh-pose-compare" class="kite-btn sm soft" type="button">Compare</button>
        </div>
      </div>
      <div class="kite-summary-meta" id="pose-compare-meta" style="margin-top:0;margin-bottom:6px;">
        Dock poses or load a complex to compare pairwise symmetry RMSD &amp; residue IFP fingerprints.
      </div>
      <div class="kite-compare-candidates" id="pose-compare-candidates"></div>
      <div class="kite-section-label" style="margin-top:6px;">Pairwise RMSD (Å) &amp; IFP Tanimoto</div>
      <div class="kite-table-wrap" id="pose-compare-pairwise-wrap">
        <table class="kite-table" id="pose-compare-pairwise-table">
          <tbody>
            <tr><td class="kite-empty-row">No pairwise comparison computed yet.</td></tr>
          </tbody>
        </table>
      </div>
      <div class="kite-section-label" style="margin-top:6px;">Residue × Candidate IFP Heatmap</div>
      <div class="kite-table-wrap tall" id="pose-compare-matrix-wrap">
        <table class="kite-table kite-ifp-matrix" id="pose-compare-ifp-table">
          <thead>
            <tr><th>Residue</th><th>Status</th></tr>
          </thead>
          <tbody id="pose-compare-ifp-tbody">
            <tr><td colspan="2" class="kite-empty-row">Click Compare to compute deterministic IFP matrix.</td></tr>
          </tbody>
        </table>
      </div>
    </section>
  `;
}

export function bindPoseComparisonPanel({
  mount,
  escapeHtml,
  onComparePoses,
  onSelectComparisonCandidate,
  onFocusSequenceResidue,
}) {
  const schemaBadge = mount.querySelector('#pose-compare-schema-badge');
  const btnRefresh = mount.querySelector('#btn-refresh-pose-compare');
  const metaEl = mount.querySelector('#pose-compare-meta');
  const candidatesEl = mount.querySelector('#pose-compare-candidates');
  const pairwiseTable = mount.querySelector('#pose-compare-pairwise-table');
  const ifpTable = mount.querySelector('#pose-compare-ifp-table');

  let currentReport = null;
  let busy = false;

  function renderReport(report) {
    currentReport = report || null;
    if (!report || !Array.isArray(report.candidates) || report.candidates.length === 0) {
      if (schemaBadge) {
        schemaBadge.textContent = 'kite-ifp-v2';
        schemaBadge.className = 'kite-badge';
      }
      if (metaEl) {
        metaEl.textContent =
          'Dock poses or load a complex to compare pairwise symmetry RMSD & residue IFP fingerprints.';
      }
      if (candidatesEl) candidatesEl.innerHTML = '';
      if (pairwiseTable) {
        pairwiseTable.innerHTML =
          '<tbody><tr><td class="kite-empty-row">No pairwise comparison computed yet.</td></tr></tbody>';
      }
      if (ifpTable) {
        ifpTable.innerHTML =
          '<thead><tr><th>Residue</th><th>Status</th></tr></thead><tbody id="pose-compare-ifp-tbody"><tr><td colspan="2" class="kite-empty-row">Click Compare to compute deterministic IFP matrix.</td></tr></tbody>';
      }
      return;
    }

    const cands = report.candidates;
    const pairwise = Array.isArray(report.pairwise) ? report.pairwise : [];
    const matrix = Array.isArray(report.residue_matrix) ? report.residue_matrix : [];

    const anySymCapped = pairwise.some((p) => Boolean(p.symmetry_search_capped));
    if (schemaBadge) {
      schemaBadge.textContent = `${report.cutoff_schema || 'kite-ifp-v2'} · ${cands.length} poses`;
      schemaBadge.className = 'kite-badge ok';
    }
    const conservedCount = matrix.filter((r) => r.is_conserved).length;
    if (metaEl) {
      const capNote = anySymCapped ? ' · sym-search capped (upper-bound safe)' : '';
      metaEl.textContent = `${report.complex_id || 'Complex'} · ${cands.length} candidates · ${matrix.length} pocket residues (${conservedCount} conserved)${capNote}`;
    }

    if (candidatesEl) {
      candidatesEl.innerHTML = cands
        .map((c, idx) => {
          const roles = Array.isArray(c.roles) ? c.roles : [];
          const metricParts = [];
          if (c.crystal_rmsd_angstrom != null && Number.isFinite(Number(c.crystal_rmsd_angstrom))) {
            metricParts.push(`RMSD ${Number(c.crystal_rmsd_angstrom).toFixed(2)} Å`);
          }
          if (c.cnn_score != null && Number.isFinite(Number(c.cnn_score))) {
            metricParts.push(`CNN ${Number(c.cnn_score).toFixed(3)}`);
          }
          if (c.est_pk != null && Number.isFinite(Number(c.est_pk))) {
            metricParts.push(`pK ${Number(c.est_pk).toFixed(2)}`);
          }
          if (Number(c.halogen_bond_count || 0) > 0) {
            metricParts.push(`${c.halogen_bond_count} XB`);
          }
          if (Number(c.pi_stacking_count || 0) > 0) {
            metricParts.push(`${c.pi_stacking_count} π–π`);
          }
          metricParts.push(`${c.total_contacts ?? 0} contacts`);
          return `
            <button type="button" class="kite-compare-cand-pill" data-compare-cand-idx="${idx}" title="${escapeHtml(roles.join(', ') || c.label)}">
              <div class="kite-compare-cand-top">
                <span class="kite-compare-cand-title">${escapeHtml(c.label)}</span>
                <span class="kite-src-pill">${escapeHtml(c.source_engine || (c.is_crystal ? 'Crystal' : 'pose'))}</span>
              </div>
              <div class="kite-compare-cand-roles">${roles.map((r) => `<span class="kite-role-tag">${escapeHtml(r)}</span>`).join('')}</div>
              <div class="kite-mono-meta">${escapeHtml(metricParts.join(' · '))}</div>
            </button>
          `;
        })
        .join('');

      candidatesEl.querySelectorAll('[data-compare-cand-idx]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const idx = Number(btn.dataset.compareCandIdx);
          const cand = cands[idx];
          if (cand) onSelectComparisonCandidate?.(cand);
        });
      });
    }

    if (pairwiseTable) {
      const pairMap = new Map();
      for (const p of pairwise) {
        pairMap.set(`${p.cand_a}:${p.cand_b}`, p);
      }
      const head = `<thead><tr><th>Pair</th>${cands
        .map((c) => `<th class="num" title="${escapeHtml(c.label)}">#${c.candidate_index + 1}</th>`)
        .join('')}</tr></thead>`;
      const bodyRows = cands
        .map((ca, i) => {
          const cells = cands
            .map((cb, j) => {
              const m = pairMap.get(`${i}:${j}`);
              if (!m) return '<td class="num">—</td>';
              const rmsd = Number(m.sym_rmsd_angstrom ?? 0).toFixed(2);
              const tan =
                m.ifp_tanimoto != null && Number.isFinite(Number(m.ifp_tanimoto))
                  ? Number(m.ifp_tanimoto).toFixed(2)
                  : '—';
              const capTxt = m.symmetry_search_capped ? ' [sym capped]' : '';
              return `<td class="num" title="Shared ${m.shared_contacts}, unique ${m.unique_a}/${m.unique_b}${capTxt}">${rmsd}Å / ${tan}${m.symmetry_search_capped ? '*' : ''}</td>`;
            })
            .join('');
          return `<tr><td>${escapeHtml(ca.label)}</td>${cells}</tr>`;
        })
        .join('');
      pairwiseTable.innerHTML = `${head}<tbody>${bodyRows}</tbody>`;
    }

    if (ifpTable) {
      const headCols = cands
        .map((c) => `<th title="${escapeHtml(c.label)}">${escapeHtml(c.label)}</th>`)
        .join('');
      const bodyRows =
        matrix.length === 0
          ? `<tr><td colspan="${cands.length + 2}" class="kite-empty-row">No interacting residues across candidates.</td></tr>`
          : matrix
              .map((row) => {
                const resLabel = `${row.res_name} ${row.chain}:${row.res_seq}${row.ins_code && row.ins_code.trim() ? row.ins_code.trim() : ''}`;
                const statusBadge = row.is_conserved
                  ? '<span class="kite-badge ok">Conserved</span>'
                  : '<span class="kite-badge">Selective</span>';
                const cellTds = cands
                  .map((_, cIdx) => {
                    const kinds = Array.isArray(row.cells?.[cIdx]) ? row.cells[cIdx] : [];
                    return `<td>${kinds.length > 0 ? kinds.map((k) => formatIfpChip(k, escapeHtml)).join(' ') : '<span class="kite-mono-meta">—</span>'}</td>`;
                  })
                  .join('');
                return `<tr class="kite-ifp-row" data-ifp-chain="${escapeHtml(row.chain)}" data-ifp-res="${row.res_seq}"><td><strong>${escapeHtml(resLabel)}</strong></td><td>${statusBadge}</td>${cellTds}</tr>`;
              })
              .join('');

      ifpTable.innerHTML = `<thead><tr><th>Residue</th><th>Status</th>${headCols}</tr></thead><tbody id="pose-compare-ifp-tbody">${bodyRows}</tbody>`;

      ifpTable.querySelectorAll('.kite-ifp-row').forEach((tr) => {
        tr.addEventListener('click', () => {
          const chain = tr.dataset.ifpChain;
          const res_seq = Number(tr.dataset.ifpRes);
          if (chain && Number.isFinite(res_seq)) {
            onFocusSequenceResidue?.({ chain, res_seq });
          }
        });
      });
    }
  }

  btnRefresh?.addEventListener('click', () => {
    onComparePoses?.();
  });

  return {
    setReport: renderReport,
    getReport: () => currentReport,
    setBusy(nextBusy) {
      busy = Boolean(nextBusy);
      if (btnRefresh) {
        btnRefresh.disabled = busy;
        btnRefresh.textContent = busy ? 'Comparing...' : 'Compare';
      }
    },
  };
}

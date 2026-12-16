import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..');

const ALLOW_DISJUNCT_TERMS = [
  'Apache-2.0',
  'MIT',
  'BSD-2-Clause',
  'BSD-3-Clause',
  'BSD-1-Clause',
  'ISC',
  'Zlib',
  'CC0-1.0',
  'MPL-2.0',
  'Unicode-3.0',
  'Unicode-DFS-2016',
  'BSL-1.0',
  'Unlicense',
  'BlueOak-1.0.0',
  'CDLA-Permissive-2.0',
  '0BSD',
  'Python-2.0',
  'CC-BY-4.0',
  'Artistic-2.0',
];

function isCopyleftOnly(licenseExpr) {
  if (!licenseExpr || typeof licenseExpr !== 'string') return false;
  const trimmed = licenseExpr.trim();
  const hasCopyleft = /\b(?:A?GPL|LGPL)(?:-[0-9.+]+)?(?:-or-later|-only)?\b/i.test(trimmed);
  if (!hasCopyleft) return false;
  // Dual-licensed disjunctions like "MIT OR GPL-3.0" or "(Apache-2.0 OR GPL-2.0)" are safe when an approved permissive term exists.
  const hasPermissiveOr = /\bOR\b/i.test(trimmed) && ALLOW_DISJUNCT_TERMS.some((term) => trimmed.includes(term));
  return !hasPermissiveOr;
}

function getHostTriple() {
  const res = spawnSync('rustc', ['-vV'], { cwd: ROOT, encoding: 'utf8' });
  if (res.status !== 0) return null;
  const m = String(res.stdout || '').match(/^host:\s*(.+)$/m);
  return m ? m[1].trim() : null;
}

function runCargoMetadata(extraArgs = []) {
  let res = spawnSync('cargo', ['metadata', '--format-version', '1', ...extraArgs], {
    cwd: ROOT,
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
  });
  if (res.status === 0) {
    return { data: JSON.parse(res.stdout), mode: 'online' };
  }
  const host = getHostTriple();
  const fallbackArgs = ['metadata', '--format-version', '1', '--offline'];
  if (host) fallbackArgs.push('--filter-platform', host);
  fallbackArgs.push(...extraArgs);
  const resOffline = spawnSync('cargo', fallbackArgs, {
    cwd: ROOT,
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
  });
  if (resOffline.status !== 0) {
    throw new Error(
      `cargo metadata failed (${extraArgs.join(' ')}):\n${res.stderr || ''}\n${resOffline.stderr || ''}`
    );
  }
  return {
    data: JSON.parse(resOffline.stdout),
    mode: `offline (${host || 'default'})`,
  };
}

function auditCargo(label, extraArgs = []) {
  const { data, mode } = runCargoMetadata(extraArgs);
  const gplViolations = [];
  const missingLicenses = [];

  for (const pkg of data.packages || []) {
    const lic = pkg.license || (pkg.license_file ? `FILE:${pkg.license_file}` : '');
    if (!lic) {
      missingLicenses.push(`${pkg.name}@${pkg.version}`);
      continue;
    }
    if (isCopyleftOnly(lic)) {
      gplViolations.push({ name: `${pkg.name}@${pkg.version}`, license: lic });
    }
  }

  console.log(
    `[Cargo: ${label}] packages=${(data.packages || []).length}, mode=${mode}, gplOnly=${gplViolations.length}, missing=${missingLicenses.length}`
  );
  if (gplViolations.length > 0) {
    console.error('  GPL-only violations:', gplViolations);
  }
  if (missingLicenses.length > 0) {
    console.error('  Missing licenses:', missingLicenses);
  }
  return { gplViolations, missingLicenses };
}

function auditNpm() {
  const lockPath = path.join(ROOT, 'package-lock.json');
  const lock = JSON.parse(fs.readFileSync(lockPath, 'utf8'));
  const entries = Object.entries(lock.packages || {});
  const gplViolations = [];
  const missingLicenses = [];
  let checked = 0;

  for (const [pkgKey, meta] of entries) {
    if (!meta || typeof meta !== 'object') continue;
    let lic = meta.license;
    if (!lic && meta.link && meta.resolved) {
      const targetPkgJson = path.join(ROOT, meta.resolved, 'package.json');
      if (fs.existsSync(targetPkgJson)) {
        lic = JSON.parse(fs.readFileSync(targetPkgJson, 'utf8')).license;
      }
    }
    if (pkgKey === '' && !lic) {
      lic = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8')).license;
    }
    checked += 1;
    const label = pkgKey || '<root>';
    if (!lic) {
      missingLicenses.push(label);
      continue;
    }
    const licStr = typeof lic === 'string' ? lic : JSON.stringify(lic);
    if (isCopyleftOnly(licStr)) {
      gplViolations.push({ name: `${label}@${meta.version || 'workspace'}`, license: licStr });
    }
  }

  console.log(
    `[npm: package-lock.json] packages=${checked}, gplOnly=${gplViolations.length}, missing=${missingLicenses.length}`
  );
  if (gplViolations.length > 0) {
    console.error('  GPL-only violations:', gplViolations);
  }
  if (missingLicenses.length > 0) {
    console.error('  Missing licenses:', missingLicenses);
  }
  return { gplViolations, missingLicenses };
}

function walkFiles(dir, exts, skipDirs = new Set(['node_modules', 'dist', 'target', 'test', 'fixtures'])) {
  const results = [];
  if (!fs.existsSync(dir)) return results;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.isDirectory()) {
      if (!skipDirs.has(entry.name)) {
        results.push(...walkFiles(path.join(dir, entry.name), exts, skipDirs));
      }
    } else if (entry.isFile() && exts.some((ext) => entry.name.endsWith(ext))) {
      results.push(path.join(dir, entry.name));
    }
  }
  return results;
}

function auditBlenderBridgeCompliance() {
  const violations = [];
  const bridgeRel = 'crates/kite-studio-core/scripts/kite_blender_bridge.py';
  const bridgeAbs = path.join(ROOT, bridgeRel);

  if (!fs.existsSync(bridgeAbs)) {
    violations.push(`Missing Blender bridge script: ${bridgeRel}`);
  } else {
    const bridgeSrc = fs.readFileSync(bridgeAbs, 'utf8');
    if (!bridgeSrc.startsWith('# SPDX-License-Identifier: Apache-2.0 OR MIT')) {
      violations.push(`${bridgeRel} must start with '# SPDX-License-Identifier: Apache-2.0 OR MIT'`);
    }
    const pyCheck = spawnSync(
      'python',
      [
        '-c',
        `import ast, sys
tree = ast.parse(open(sys.argv[1], encoding="utf-8").read())
bad = []
for node in ast.walk(tree):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("exec","eval","compile","__import__"):
        bad.append(f"call:{node.func.id}:{node.lineno}")
    elif isinstance(node, ast.Import) and any(a.name == "importlib" or a.name.startswith("importlib.") for a in node.names):
        bad.append(f"import:importlib:{node.lineno}")
    elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("importlib"):
        bad.append(f"from:importlib:{node.lineno}")
if bad:
    print(",".join(bad))
    sys.exit(2)`,
        bridgeAbs,
      ],
      { cwd: ROOT, encoding: 'utf8' }
    );
    if (pyCheck.status === 2) {
      violations.push(`Forbidden R4 dynamic evaluation in ${bridgeRel}: ${pyCheck.stdout.trim()}`);
    } else if (pyCheck.status !== 0) {
      const noDoc = bridgeSrc
        .replace(/"""[\s\S]*?"""/g, '')
        .replace(/'''[\s\S]*?'''/g, '')
        .replace(/#.*$/gm, '');
      if (/\b(?:exec|eval|compile|__import__)\s*\(/.test(noDoc) || /\bimportlib\b/.test(noDoc)) {
        violations.push(`Forbidden R4 dynamic evaluation pattern detected in ${bridgeRel}`);
      }
    }
  }

  const tauriConfPath = path.join(ROOT, 'apps/shell-tauri/src-tauri/tauri.conf.json');
  const tauriConf = JSON.parse(fs.readFileSync(tauriConfPath, 'utf8'));
  const resMap = tauriConf?.bundle?.resources || {};
  const expectedSourceKey = '../../../crates/kite-studio-core/scripts/kite_blender_bridge.py';
  if (resMap[expectedSourceKey] !== 'resources/scripts/kite_blender_bridge.py') {
    violations.push(
      `tauri.conf.json bundle.resources must map ${expectedSourceKey} -> resources/scripts/kite_blender_bridge.py`
    );
  }

  const resRoot = path.join(ROOT, 'apps/shell-tauri/src-tauri/resources');
  if (fs.existsSync(resRoot)) {
    const stack = [resRoot];
    while (stack.length > 0) {
      const cur = stack.pop();
      for (const entry of fs.readdirSync(cur, { withFileTypes: true })) {
        const lower = entry.name.toLowerCase();
        const full = path.join(cur, entry.name);
        if (lower.startsWith('blender') || lower.startsWith('bpy') || lower.startsWith('cycles')) {
          violations.push(`Forbidden bundled Blender/bpy/Cycles artifact in desktop resources: ${full}`);
        }
        if (entry.isDirectory()) stack.push(full);
      }
    }
  }

  const codeFiles = [
    ...walkFiles(path.join(ROOT, 'crates'), ['.rs', '.py']),
    ...walkFiles(path.join(ROOT, 'packages'), ['.js', '.mjs']),
    ...walkFiles(path.join(ROOT, 'apps'), ['.rs', '.js', '.mjs']),
  ];
  for (const file of codeFiles) {
    const rel = path.relative(ROOT, file).replace(/\\/g, '/');
    if (rel === bridgeRel) continue;
    const raw = fs.readFileSync(file, 'utf8');
    const codeLines = raw
      .split(/\r?\n/)
      .filter((ln) => {
        const t = ln.trim();
        return !(t.startsWith('//') || t.startsWith('#'));
      })
      .join('\n');
    if (/\bimport\s+bpy\b|\bfrom\s+bpy\s+import\b|--python-expr/.test(codeLines)) {
      violations.push(`Forbidden host-side bpy / --python-expr reference in ${rel}`);
    }
  }

  console.log(
    `[Blender R1-R7 & Bundle Boundary] checked=${codeFiles.length + 1} files, violations=${violations.length}`
  );
  if (violations.length > 0) {
    console.error('  Blender bridge compliance violations:', violations);
  }
  return violations;
}

const wsRes = auditCargo('workspace');
const tauriRes = auditCargo('shell-tauri', ['--manifest-path', 'apps/shell-tauri/src-tauri/Cargo.toml']);
const npmRes = auditNpm();
const blenderViolations = auditBlenderBridgeCompliance();

const totalGpl = wsRes.gplViolations.length + tauriRes.gplViolations.length + npmRes.gplViolations.length;
const totalMissing = wsRes.missingLicenses.length + tauriRes.missingLicenses.length + npmRes.missingLicenses.length;

if (totalGpl > 0 || totalMissing > 0 || blenderViolations.length > 0) {
  console.error(
    `\n[FAIL] License & Blender boundary audit failed (gplOnly=${totalGpl}, missing=${totalMissing}, blenderViolations=${blenderViolations.length}).`
  );
  process.exit(1);
}

console.log(
  '\n[PASS] Zero-GPL license audit and Blender R1-R7 boundary audit passed cleanly across Cargo workspace, Tauri desktop, npm, and bridge script.'
);

//! Lightweight embedded HTTP studio serving the editorial Black/Burgundy/White dashboard.

use std::fs;
use std::path::Path;

use tiny_http::{Header, Response, Server};

const DASHBOARD_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>crushml — Rust Quantization Studio</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@1&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    :root {
      --bg: #080708; --surface: #0e0c0d; --surface-2: #151113; --surface-3: #1e171a;
      --border: rgba(255,255,255,0.1); --border-strong: rgba(190,18,60,0.55);
      --text: #ffffff; --text-soft: #d6ced2; --muted: #8a7e83;
      --accent: #9f1239; --accent-bright: #e11d48; --accent-soft: rgba(159,18,57,0.14);
    }
    html[data-mode="light"] {
      --bg: #ffffff; --surface: #fcfbfc; --surface-2: #f6f2f4; --surface-3: #ede5e8;
      --border: rgba(12,9,10,0.11); --border-strong: rgba(136,19,55,0.45);
      --text: #0a0809; --text-soft: #2e2428; --muted: #6d5e64;
      --accent: #881337; --accent-bright: #9f1239; --accent-soft: rgba(136,19,55,0.08);
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: "Inter", -apple-system, sans-serif; background: var(--bg); color: var(--text); font-size: 13.5px; font-variant-numeric: tabular-nums; }
    .mono { font-family: "JetBrains Mono", ui-monospace, monospace; }
    header { position: sticky; top: 0; z-index: 20; background: color-mix(in srgb, var(--bg) 88%, transparent); backdrop-filter: blur(12px); border-bottom: 1px solid var(--border); }
    .header-inner { max-width: 1320px; margin: 0 auto; padding: 12px 24px; display: flex; justify-content: space-between; align-items: center; }
    .brand { display: flex; align-items: baseline; gap: 12px; }
    .wordmark { font-family: "Instrument Serif", Georgia, serif; font-style: italic; font-size: 27px; line-height: 1; letter-spacing: -0.02em; }
    .wordmark-dot { color: var(--accent-bright); }
    .nav-scope { font-family: "JetBrains Mono", monospace; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
    .icon-btn { width: 32px; height: 32px; border-radius: 6px; border: 1px solid var(--border); background: var(--surface); color: var(--text); display: grid; place-items: center; cursor: pointer; }
    main { max-width: 1320px; margin: 0 auto; padding: 22px 24px 48px; display: grid; gap: 18px; }
    .stat-strip { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); background: var(--surface); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
    .stat-cell { padding: 16px 20px; border-right: 1px solid var(--border); }
    .stat-cell:last-child { border-right: 0; }
    .stat-cell.lead { border-top: 2px solid var(--accent-bright); }
    .k-label { font-family: "JetBrains Mono", monospace; color: var(--muted); font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.09em; }
    .k-val { font-size: 22px; font-weight: 600; margin-top: 6px; }
    .k-sub { color: var(--muted); font-size: 11.5px; margin-top: 4px; }
    .grid-2 { display: grid; grid-template-columns: 1.35fr 1fr; gap: 18px; }
    @media (max-width: 960px) { .grid-2 { grid-template-columns: 1fr; } .stat-strip { grid-template-columns: repeat(2, 1fr); } }
    .panel { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 18px 20px; }
    .panel-head { display: flex; justify-content: space-between; align-items: center; padding-bottom: 12px; margin-bottom: 14px; border-bottom: 1px solid var(--border); }
    h2 { font-size: 13px; font-weight: 600; margin: 0; }
    .tag { display: inline-flex; padding: 2px 7px; border-radius: 4px; font-family: "JetBrains Mono", monospace; font-size: 11px; background: var(--surface-2); border: 1px solid var(--border); }
    .tag.solid { background: var(--accent); color: #ffffff; border-color: var(--accent); }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }
    th { font-family: "JetBrains Mono", monospace; color: var(--muted); font-size: 10.5px; text-transform: uppercase; }
    tr.rec { background: var(--accent-soft); }
    tr.rec td:first-child { box-shadow: inset 3px 0 0 var(--accent-bright); }
    .bar-row { display: grid; grid-template-columns: 112px 1fr 78px; gap: 10px; align-items: center; margin: 10px 0; font-size: 12px; }
    .bar-track { background: var(--surface-3); height: 6px; border-radius: 2px; overflow: hidden; }
    .bar-fill { height: 100%; background: var(--accent-bright); }
    .tabs { display: inline-flex; border-radius: 6px; background: var(--surface-2); border: 1px solid var(--border); padding: 2px; gap: 2px; }
    button.tab { background: transparent; color: var(--muted); border: 0; padding: 5px 12px; border-radius: 4px; cursor: pointer; font-size: 12px; }
    button.tab.active { color: #ffffff; background: var(--accent); }
    pre { background: var(--surface-2); border: 1px solid var(--border); border-radius: 6px; padding: 14px 16px; overflow-x: auto; font-family: "JetBrains Mono", monospace; font-size: 12px; margin: 0; }
    svg.chart { width: 100%; height: 265px; display: block; background: var(--surface-2); border-radius: 6px; border: 1px solid var(--border); }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div class="brand">
        <span class="wordmark">crushml<span class="wordmark-dot">.</span></span>
        <span style="color:var(--border)">/</span>
        <span class="nav-scope" id="backend-badge">rust</span>
      </div>
      <div style="display:flex;align-items:center;gap:14px;">
        <span class="mono" style="color:var(--muted);font-size:12px;" id="source-info"></span>
        <button class="icon-btn" onclick="toggleMode()" aria-label="Switch contrast mode">◐</button>
      </div>
    </div>
  </header>
  <main>
    <section class="stat-strip">
      <div class="stat-cell lead"><div class="k-label">Recommended Variant</div><div class="k-val mono" id="kpi-rec">—</div><div class="k-sub">Pareto selection</div></div>
      <div class="stat-cell"><div class="k-label">Artifact Footprint</div><div class="k-val mono" id="kpi-size">—</div><div class="k-sub" id="kpi-saved-sub">Disk reduction</div></div>
      <div class="stat-cell"><div class="k-label">Compression Ratio</div><div class="k-val mono" id="kpi-ratio">—</div><div class="k-sub" id="kpi-lat-sub">p50 latency</div></div>
      <div class="stat-cell"><div class="k-label">Output Fidelity</div><div class="k-val mono" id="kpi-fidelity">—</div><div class="k-sub" id="kpi-flips-sub">Validation flips</div></div>
    </section>
    <section class="grid-2">
      <div class="panel"><div class="panel-head"><h2>Size vs. Fidelity Pareto Frontier</h2><span class="mono" style="color:var(--muted);font-size:12px;" id="pareto-info">hover point</span></div><svg id="pareto-svg" class="chart" viewBox="0 0 640 265"></svg></div>
      <div class="panel"><div class="panel-head"><h2>Footprint Breakdown</h2><span class="mono" style="color:var(--muted);font-size:12px;">KB serialized</span></div><div id="size-bars"></div></div>
    </section>
    <section class="panel"><div class="panel-head"><h2>Quantization Sweep Matrix</h2><span class="tag" id="artifact-pill">variants</span></div><div style="overflow-x:auto;"><table id="var-table"></table></div></section>
    <section class="panel"><div class="panel-head"><div class="tabs"><button class="tab active" onclick="showCode('rs', this)">infer.rs (Rust)</button><button class="tab" onclick="showCode('ts', this)">infer.ts (onnxruntime-web)</button></div></div><pre id="code-pre"></pre></section>
  </main>
  <script>
    let DATA = null;
    function toggleMode() {
      const r = document.documentElement;
      if (r.getAttribute('data-mode') === 'light') r.removeAttribute('data-mode'); else r.setAttribute('data-mode', 'light');
      if (DATA) renderPareto();
    }
    async function load() {
      const res = await fetch('/api/results');
      DATA = await res.json();
      const rec = (DATA.variants || []).find(v => v.variant === DATA.recommended_variant) || DATA.variants[0] || {};
      document.getElementById('backend-badge').textContent = DATA.backend;
      document.getElementById('source-info').textContent = `${DATA.source_model} · ${DATA.total_params} params`;
      document.getElementById('kpi-rec').textContent = DATA.recommended_variant;
      document.getElementById('kpi-size').textContent = `${DATA.baseline_size_kb} -> ${DATA.best_size_kb} KB`;
      document.getElementById('kpi-saved-sub').textContent = `${rec.size_reduction_pct ?? 0}% reduced`;
      document.getElementById('kpi-ratio').textContent = `${DATA.compression_ratio}x`;
      document.getElementById('kpi-lat-sub').textContent = `p50=${rec.p50_ms ?? '—'}ms`;
      document.getElementById('kpi-fidelity').textContent = rec.cosine_sim ?? '—';
      document.getElementById('kpi-flips-sub').textContent = `${rec.flipped_samples ?? 0} flips`;
      document.getElementById('artifact-pill').textContent = `${DATA.variants.length} precisions`;
      renderTable(); renderPareto(); renderBars();
      document.getElementById('code-pre').textContent = DATA.rust_snippet || '';
    }
    function renderTable() {
      const cols = ['variant','dtype','size_kb','size_reduction_pct','cosine_sim','max_abs_diff','flipped_samples','p50_ms'];
      const thead = '<thead><tr>' + cols.map(c => `<th>${c.replaceAll('_',' ')}</th>`).join('') + '</tr></thead>';
      const tbody = '<tbody>' + DATA.variants.map(v => {
        const isRec = v.variant === DATA.recommended_variant;
        return `<tr class="${isRec?'rec':''}">` + cols.map(c => c==='variant' ? `<td class="mono"><strong>${v[c]}</strong> ${isRec?'<span class="tag solid">best</span>':''}</td>` : `<td class="mono">${v[c]??'n/a'}</td>`).join('') + '</tr>';
      }).join('') + '</tbody>';
      document.getElementById('var-table').innerHTML = thead + tbody;
    }
    function renderBars() {
      const maxSz = Math.max(...DATA.variants.map(v => v.size_kb), 1);
      document.getElementById('size-bars').innerHTML = DATA.variants.map(v => {
        const w = Math.max(3, Math.round((v.size_kb / maxSz) * 100));
        return `<div class="bar-row mono"><span>${v.variant}</span><div class="bar-track"><div class="bar-fill" style="width:${w}%"></div></div><span>${v.size_kb} KB</span></div>`;
      }).join('');
    }
    function renderPareto() {
      const svg = document.getElementById('pareto-svg');
      const vars = DATA.variants || [];
      if (!vars.length) return;
      const sizes = vars.map(v => Math.max(v.size_kb, 0.01));
      const minSz = Math.min(...sizes), maxSz = Math.max(...sizes);
      const useLog = (maxSz / Math.max(minSz, 0.01)) >= 4;
      const xt = s => useLog ? Math.log10(Math.max(s, 0.01)) : s;
      const xMin = xt(minSz), xMax = xt(maxSz), xPad = Math.max((xMax - xMin) * 0.15, 0.12);
      const xLo = xMin - xPad, xHi = xMax + xPad;
      const yVals = vars.map(v => v.cosine_sim);
      const yMinV = Math.min(...yVals), yMaxV = Math.max(...yVals);
      const ySpread = Math.max(yMaxV - yMinV, 0.001);
      const yLo = Math.max(0, yMinV - ySpread * 0.30), yHi = yMaxV + ySpread * 0.30;
      const L=68, R=608, T=30, B=222, W=R-L, H=B-T;
      const toX = s => L + ((xt(s) - xLo) / Math.max(xHi - xLo, 1e-6)) * W;
      const toY = v => B - ((v - yLo) / Math.max(yHi - yLo, 1e-6)) * H;
      const isLight = document.documentElement.getAttribute('data-mode') === 'light';
      const grid = isLight ? 'rgba(10,8,9,0.08)' : 'rgba(255,255,255,0.08)';
      const axis = isLight ? 'rgba(10,8,9,0.22)' : 'rgba(255,255,255,0.22)';
      const lbl = isLight ? '#2e2428' : '#e6dde1';
      const mut = isLight ? '#6d5e64' : '#8a7e83';
      const yDigits = (yHi - yLo) < 0.02 ? 4 : 3;
      let out = `<text x="${L}" y="17" fill="${mut}" font-family="JetBrains Mono" font-size="10">cosine_sim vs size_kb${useLog?' (log10)':''}</text>`;
      for (let i=0;i<=4;i++) {
        const py = B - (i/4)*H, yv = yLo + (i/4)*(yHi-yLo);
        out += `<line x1="${L}" y1="${py.toFixed(1)}" x2="${R}" y2="${py.toFixed(1)}" stroke="${grid}" stroke-dasharray="2 3" />`;
        out += `<text x="${L-8}" y="${(py+3.5).toFixed(1)}" text-anchor="end" fill="${mut}" font-family="JetBrains Mono" font-size="10">${yv.toFixed(yDigits)}</text>`;
      }
      for (let i=0;i<=3;i++) {
        const px = L + (i/3)*W, xr = xLo + (i/3)*(xHi-xLo), kb = useLog ? Math.pow(10, xr) : xr;
        out += `<line x1="${px.toFixed(1)}" y1="${T}" x2="${px.toFixed(1)}" y2="${B}" stroke="${grid}" stroke-dasharray="2 3" />`;
        out += `<text x="${px.toFixed(1)}" y="${B+16}" text-anchor="middle" fill="${mut}" font-family="JetBrains Mono" font-size="10">${kb>=100?Math.round(kb):kb.toFixed(1)}KB</text>`;
      }
      out += `<line x1="${L}" y1="${T}" x2="${L}" y2="${B}" stroke="${axis}" /><line x1="${L}" y1="${B}" x2="${R}" y2="${B}" stroke="${axis}" />`;
      const pts = vars.map((v,idx)=>({v,idx,x:toX(Math.max(v.size_kb,0.01)),y:toY(v.cosine_sim)})).sort((a,b)=>a.x-b.x);
      out += `<polyline fill="none" stroke="rgba(225,29,72,0.45)" stroke-width="1.8" points="${pts.map(p=>`${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ')}" />`;
      const placed = [];
      const offsets = [22, -18, 40, -36, 58, -54];
      pts.forEach(p => {
        const end = p.x > (R - 140), lx = end ? p.x - 10 : p.x + 10;
        let chosenDy = offsets[0];
        for (const dy of offsets) {
          const candY = p.y + dy;
          if (candY < T + 12 || candY > B - 8) continue;
          if (!placed.some(q => Math.abs(q.x - lx) < 145 && Math.abs(q.y - candY) < 17)) { chosenDy = dy; break; }
        }
        const ly = Math.max(T+12, Math.min(B-8, p.y + chosenDy));
        placed.push({ x: lx, y: ly });
        const isRec = p.v.variant === DATA.recommended_variant, fill = isRec ? '#e11d48' : (isLight ? '#0a0809' : '#ffffff');
        const halo = isRec ? `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="10" fill="rgba(225,29,72,0.2)" />` : '';
        out += `<line x1="${p.x.toFixed(1)}" y1="${p.y.toFixed(1)}" x2="${lx.toFixed(1)}" y2="${(ly-3).toFixed(1)}" stroke="${axis}" />`;
        out += `${halo}<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="5.5" fill="${fill}" stroke="${isLight?'#ffffff':'#0e0c0d'}" stroke-width="1.5" onmouseenter="document.getElementById('pareto-info').textContent='${p.v.variant} · ${p.v.size_kb}KB · cos=${p.v.cosine_sim}'" />`;
        out += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${end?'end':'start'}" fill="${lbl}" font-family="JetBrains Mono" font-size="10.5" font-weight="${isRec?'600':'400'}">${p.v.variant} (${p.v.size_kb}KB)</text>`;
      });
      svg.innerHTML = out;
    }
    function showCode(k, b) {
      document.querySelectorAll('button.tab').forEach(x=>x.classList.remove('active')); b.classList.add('active');
      document.getElementById('code-pre').textContent = k==='rs' ? DATA.rust_snippet : DATA.ts_snippet;
    }
    load();
  </script>
</body>
</html>"#;

fn format_open_failure_notice(url: &str, err: &dyn std::fmt::Display) -> String {
    format!(
        "Warning: could not open browser automatically ({err}). Open {url} manually in your browser."
    )
}

/// Serve the `crushml` local studio UI over HTTP.
pub fn serve_dashboard(results_path: &Path, port: u16, open_browser: bool) -> Result<(), String> {
    serve_dashboard_with_output(results_path, port, open_browser, false)
}

/// Serve the studio with optional suppression of its stdout banner.
pub fn serve_dashboard_with_output(
    results_path: &Path,
    port: u16,
    open_browser: bool,
    quiet: bool,
) -> Result<(), String> {
    let addr = format!("127.0.0.1:{port}");
    let server = Server::http(&addr).map_err(|e| format!("Failed to bind {addr}: {e}"))?;
    let url = format!("http://{addr}");
    if !quiet {
        println!("crushml studio listening at {url} (Ctrl+C to stop)");
    }
    if open_browser {
        if let Err(err) = open::that(&url) {
            eprintln!("{}", format_open_failure_notice(&url, &err));
        }
    }

    for req in server.incoming_requests() {
        let path = req.url().split('?').next().unwrap_or("/");
        if path == "/api/results" {
            let raw = fs::read_to_string(results_path).unwrap_or_else(|_| "{}".to_string());
            let mut val: serde_json::Value =
                serde_json::from_str(&raw).unwrap_or_else(|_| serde_json::json!({}));
            if let Some(obj) = val.as_object_mut() {
                let rs = obj
                    .get("rust_snippet_path")
                    .and_then(|v| v.as_str())
                    .and_then(|p| fs::read_to_string(p).ok())
                    .unwrap_or_default();
                let ts = obj
                    .get("ts_snippet_path")
                    .and_then(|v| v.as_str())
                    .and_then(|p| fs::read_to_string(p).ok())
                    .unwrap_or_default();
                obj.insert("rust_snippet".into(), serde_json::Value::String(rs));
                obj.insert("ts_snippet".into(), serde_json::Value::String(ts));
            }
            let body = serde_json::to_string(&val).unwrap_or_else(|_| "{}".to_string());
            let header = Header::from_bytes("Content-Type", "application/json").unwrap();
            let _ = req.respond(Response::from_string(body).with_header(header));
        } else {
            let header = Header::from_bytes("Content-Type", "text/html; charset=utf-8").unwrap();
            let _ = req.respond(Response::from_string(DASHBOARD_HTML).with_header(header));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::format_open_failure_notice;

    #[test]
    fn test_format_open_failure_notice_includes_url_and_error() {
        let notice = format_open_failure_notice("http://127.0.0.1:8787", &"no DISPLAY set");
        assert!(notice.contains("http://127.0.0.1:8787"));
        assert!(notice.contains("no DISPLAY set"));
        assert!(notice.to_lowercase().contains("manually"));
    }
}

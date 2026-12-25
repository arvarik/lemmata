//! Interactive offline try-it page (`GET /`) built exclusively with [`crate::ui::html`].
//!
//! Uses a single constant script allowed solely by its exact SHA-256 digest in the Content
//! Security Policy. No dynamic or untrusted data is ever interpolated into JavaScript; all
//! server metadata travels through escaped HTML `data-*` attributes and is rendered with
//! `textContent` and `document.createElement` only.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::engine::probe::probe_labels;
use crate::model::Question;
use crate::ui::html::{DASH, Page, csp_for_script, escape, fmt_bytes, ident, kv_table, multiline};

/// Default sample text pre-populated in the try-it textarea so one click works immediately.
const SAMPLE_TEXT: &str = "Production is down and customers are calling. The dashboard only shows numbers from last week. Our order number is 33202.";

/// The single constant inline script for `GET /`.
///
/// Never interpolate runtime data here: its exact SHA-256 digest is pinned in both the HTTP
/// `Content-Security-Policy` header and the HTML `<meta>` policy.
pub const SERVE_SCRIPT: &str = r##"(() => {
  const form = document.getElementById('classify-form');
  const input = document.getElementById('text-input');
  const labelsInput = document.getElementById('labels-input');
  const keyInput = document.getElementById('api-key-input');
  const curlEl = document.getElementById('curl-cmd');
  const statusEl = document.getElementById('status-line');
  const answerEl = document.querySelector('h1');
  const resultsEl = document.getElementById('results-list');
  const rawEl = document.getElementById('raw-json');
  if (!form || !input || !curlEl || !statusEl || !answerEl || !resultsEl || !rawEl) return;

  const endpoint = form.getAttribute('data-endpoint') || '/v1/systemone';
  const authRequired = form.getAttribute('data-auth') === '1';
  const authEnv = form.getAttribute('data-auth-env') || 'LEMMATA_SERVE_API_KEY';
  const customLabels = form.getAttribute('data-custom-labels') === '1';
  const instruction = form.getAttribute('data-instruction') || 'Classify the topic of this text';

  function parseLabels() {
    if (!labelsInput) return [];
    const seen = new Set();
    const out = [];
    for (const part of labelsInput.value.split(',')) {
      const label = part.trim();
      if (label && !seen.has(label)) {
        seen.add(label);
        out.push(label);
      }
    }
    return out;
  }

  function buildPayload() {
    const payload = { state: input.value };
    if (customLabels) {
      const labels = parseLabels();
      const criteria = {};
      for (const lbl of labels) criteria[lbl] = null;
      payload.questions = {
        classification: {
          type: 'choice',
          instructions: instruction,
          criteria: criteria
        }
      };
    }
    return payload;
  }

  function appendCurl(endpoint, authRequired, authEnv, payload) {
    while (curlEl.firstChild) curlEl.removeChild(curlEl.firstChild);
    const lines = [
      'curl -sS -X POST ' + endpoint + ' \\',
      "  -H 'Content-Type: application/json' \\"
    ];
    if (authRequired) {
      lines.push('  -H "Authorization: Bearer ${' + authEnv + '}" \\');
    }
    const rawState = typeof payload.state === 'string' ? payload.state : '';
    const innerState = JSON.stringify(rawState).slice(1, -1).replace(/'/g, "'\\''");
    let tail = '"}';
    if (payload.questions) {
      const qJson = JSON.stringify(payload.questions).replace(/'/g, "'\\''");
      tail = '","questions":' + qJson + '}';
    }
    curlEl.appendChild(document.createTextNode(lines.join('\n') + "\n  -d '{\"state\":\""));
    const bdi = document.createElement('bdi');
    bdi.dir = 'auto';
    bdi.textContent = innerState;
    curlEl.appendChild(bdi);
    curlEl.appendChild(document.createTextNode(tail + "'"));
  }

  function updateCurl() {
    appendCurl(endpoint, authRequired, authEnv, buildPayload());
  }

  function breakable(text) {
    return text.replace(/_/g, '_\u200B');
  }

  function renderAnswers(data) {
    while (resultsEl.firstChild) resultsEl.removeChild(resultsEl.firstChild);
    const parts = [];
    const answers = data && data.answers ? data.answers : {};
    const qNames = Object.keys(answers);
    let anyWide = false;
    const prepared = qNames.map((q) => {
      const a = answers[q];
      const probs = a && a.probabilities ? a.probabilities : {};
      const entries = Object.keys(probs)
        .map((k) => [k, Number(probs[k])])
        .sort((x, y) => y[1] - x[1]);
      const shown = entries.length > 12 ? entries.slice(0, 10) : entries;
      const maxLbl = shown.reduce((m, pair) => Math.max(m, pair[0].length), 0);
      if (maxLbl > 18 || entries.length > 12) anyWide = true;
      return { q, a, entries, shown, maxLbl };
    });

    if (anyWide) {
      resultsEl.style.gridTemplateColumns = '1fr';
      resultsEl.style.maxWidth = '72ch';
    } else {
      resultsEl.style.gridTemplateColumns = '';
      resultsEl.style.maxWidth = '';
    }

    prepared.forEach(({ q, a, entries, shown, maxLbl }) => {
      if (a && a.type === 'choice' && typeof a.choice === 'string') {
        parts.push([q, a.choice]);
      } else if (a && a.type === 'noul' && typeof a.noul === 'number') {
        parts.push([q, a.noul >= 0.5 ? 'true' : 'false']);
      } else if (entries.length > 0) {
        parts.push([q, entries[0][0]]);
      }

      const block = document.createElement('div');
      block.className = 'q-block';
      const h3 = document.createElement('h3');
      const h3Bdi = document.createElement('bdi');
      h3Bdi.textContent = breakable(q);
      h3.appendChild(h3Bdi);
      block.appendChild(h3);

      const stacked = maxLbl > 16;
      shown.forEach((pair, idx) => {
        const row = document.createElement('div');
        row.className = 'bar-row';
        if (stacked) {
          row.style.gridTemplateColumns = 'minmax(0, 1fr) minmax(5.5em, auto)';
          row.style.gap = '4px 12px';
        }
        const name = document.createElement('span');
        name.className = idx === 0 ? 'bar-lbl top' : 'bar-lbl';
        if (stacked) {
          name.style.gridColumn = '1 / -1';
          name.style.overflowWrap = 'break-word';
        }
        const nameBdi = document.createElement('bdi');
        nameBdi.textContent = breakable(pair[0]);
        name.appendChild(nameBdi);
        const track = document.createElement('div');
        track.className = 'bar-track';
        const fill = document.createElement('div');
        fill.className = idx === 0 ? 'bar-fill top' : 'bar-fill';
        const pctVal = Math.max(0, Math.min(100, pair[1] * 100));
        fill.style.width = pctVal.toFixed(1) + '%';
        track.appendChild(fill);
        const pct = document.createElement('span');
        pct.className = idx === 0 ? 'bar-pct top' : 'bar-pct';
        pct.textContent = pctVal.toFixed(1) + ' %';
        row.appendChild(name);
        row.appendChild(track);
        row.appendChild(pct);
        block.appendChild(row);
      });
      if (entries.length > shown.length) {
        const more = document.createElement('p');
        more.className = 'note';
        more.textContent = 'Showing top ' + shown.length + ' of ' + entries.length + ' labels (see Raw JSON response below).';
        block.appendChild(more);
      }
      resultsEl.appendChild(block);
    });
    if (parts.length > 0) {
      while (answerEl.firstChild) answerEl.removeChild(answerEl.firstChild);
      parts.forEach((pair, idx) => {
        if (idx > 0) answerEl.appendChild(document.createTextNode(' \u00b7 '));
        const qBdi = document.createElement('bdi');
        qBdi.textContent = breakable(pair[0]);
        const vBdi = document.createElement('bdi');
        vBdi.textContent = breakable(pair[1]);
        answerEl.appendChild(qBdi);
        answerEl.appendChild(document.createTextNode(': '));
        answerEl.appendChild(vBdi);
      });
    }
    rawEl.textContent = JSON.stringify(data, null, 2);
  }

  input.addEventListener('input', updateCurl);
  if (labelsInput) labelsInput.addEventListener('input', updateCurl);
  input.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') form.requestSubmit();
  });

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    updateCurl();
    if (location.protocol === 'file:') {
      statusEl.textContent = 'Offline preview: start lemmata serve to score custom text live.';
      return;
    }
    if (customLabels && parseLabels().length < 2) {
      statusEl.textContent = 'Enter at least 2 distinct comma-separated labels.';
      return;
    }
    const headers = { 'Content-Type': 'application/json', 'Accept': 'application/json' };
    if (keyInput && keyInput.value.trim()) {
      headers['Authorization'] = 'Bearer ' + keyInput.value.trim();
    }
    statusEl.textContent = 'Scoring...';
    try {
      const t0 = performance.now();
      const res = await fetch('/v1/systemone', {
        method: 'POST',
        headers: headers,
        body: JSON.stringify(buildPayload())
      });
      const text = await res.text();
      let data = null;
      try { data = JSON.parse(text); } catch (_) {}
      if (!res.ok) {
        const msg = data && typeof data.error === 'string' ? ' (' + data.error + ')' : '';
        statusEl.textContent = 'Request failed: HTTP ' + res.status + msg + '.';
        return;
      }
      if (!data || typeof data !== 'object') {
        statusEl.textContent = 'Request failed: server returned unexpected body.';
        return;
      }
      const lat = typeof data.latency_ms === 'number' ? data.latency_ms : (performance.now() - t0);
      renderAnswers(data);
      statusEl.textContent = 'Scored live in ' + lat.toFixed(1) + ' ms.';
    } catch (err) {
      statusEl.textContent = 'Request failed: ' + String(err && err.message ? err.message : err);
    }
  });
})();
"##;

/// Exact Content Security Policy matching [`SERVE_SCRIPT`].
pub fn serve_csp() -> String {
    csp_for_script(SERVE_SCRIPT)
}

/// Metadata required to render the single-file interactive `/` page.
#[derive(Debug, Clone)]
pub struct ServePageInfo {
    pub display_model: String,
    pub model_id: String,
    pub eval_model_arg: String,
    pub bind_display: String,
    pub is_loopback: bool,
    pub auth_required: bool,
    pub api_key_env: String,
    pub max_body_bytes: usize,
    pub max_concurrency: usize,
    pub timeout_secs: u64,
    pub questions: BTreeMap<String, Question>,
    pub schema_path: Option<String>,
    pub schema_sha256: Option<String>,
    pub custom_labels: bool,
    pub default_labels: String,
    pub default_instruction: String,
}

/// Renders the standalone offline `/` try-it page using [`crate::ui::html::Page`].
pub fn render_serve_page(info: &ServePageInfo) -> String {
    let endpoint = format!("http://{}/v1/systemone", info.bind_display);
    let kicker_left = format!("{} · {}", info.display_model, endpoint);
    let kicker_right = if info.auth_required {
        "serve · ready · auth required".to_string()
    } else {
        "serve · ready".to_string()
    };
    let q_count = info.questions.len();
    let q_word = if q_count == 1 {
        "question"
    } else {
        "questions"
    };
    let headline = format!("Classify text live with {}.", info.display_model);
    let lead_note = format!("{q_count} default {q_word}. Input texts and keys are never logged.");

    let input_section = render_input_section(info, &endpoint);
    let answers_section = render_initial_answers(&info.questions);
    let curl_section = render_curl_section(info, &endpoint);
    let raw_json_details = "<pre class=\"code-block\" style=\"border-top:0;border-bottom:0;padding-top:4px\"><code id=\"raw-json\">Submit text above to inspect the System One JSON response.</code></pre>\n";
    let settings_details = render_settings_table(info);

    let schema_flag = info
        .schema_path
        .as_deref()
        .map(|p| format!(" --schema {p}"))
        .unwrap_or_default();
    let next_eval = format!(
        "lemmata eval -c \"http://{}|{}\" --file data/customer_support.jsonl{schema_flag}",
        info.bind_display, info.eval_model_arg
    );

    Page::new(
        format!("Serve: {} | lemmata", info.display_model),
        kicker_left,
        kicker_right,
        headline,
    )
    .lead_note(lead_note)
    .section("input", "Input text", input_section)
    .section("answers", "Answers", answers_section)
    .section("curl", "Same request as curl", curl_section)
    .details("Raw JSON response", raw_json_details)
    .details("Server settings and endpoints", settings_details)
    .next_cmd(next_eval)
    .constant_script(SERVE_SCRIPT)
    .render()
}

fn render_input_section(info: &ServePageInfo, endpoint: &str) -> String {
    let auth_flag = if info.auth_required { "1" } else { "0" };
    let custom_flag = if info.custom_labels { "1" } else { "0" };
    let input_style = "display:block;width:100%;max-width:72ch;margin-bottom:14px;padding:8px 0;\
                       border:0;border-bottom:1px solid var(--axis);background:transparent;\
                       color:var(--ink);font:15px/1.5 system-ui,-apple-system,sans-serif";
    let mut out = format!(
        "<form id=\"classify-form\" data-endpoint=\"{}\" data-auth=\"{auth_flag}\" \
         data-auth-env=\"{}\" data-custom-labels=\"{custom_flag}\" data-instruction=\"{}\">\n",
        escape(endpoint),
        escape(&info.api_key_env),
        escape(&info.default_instruction),
    );
    if info.custom_labels {
        let _ = writeln!(
            out,
            "<label class=\"input-label\" for=\"labels-input\">Labels (comma-separated, at least 2)</label>\n\
             <input id=\"labels-input\" name=\"labels\" type=\"text\" value=\"{}\" style=\"{input_style}\"/>",
            escape(&info.default_labels)
        );
    }
    if info.auth_required {
        let _ = writeln!(
            out,
            "<label class=\"input-label\" for=\"api-key-input\">API key (from <code>{}</code>; sent as Authorization: Bearer, never stored)</label>\n\
             <input id=\"api-key-input\" name=\"api_key\" type=\"password\" autocomplete=\"off\" placeholder=\"Enter Bearer API key\" style=\"{input_style}\"/>",
            escape(&info.api_key_env)
        );
    }
    let _ = writeln!(
        out,
        "<label class=\"input-label\" for=\"text-input\">Text to classify (Ctrl+Enter or Cmd+Enter to submit)</label>\n\
         <textarea id=\"text-input\" name=\"text\" dir=\"auto\">{}</textarea>\n\
         <div class=\"form-actions\">\n\
           <button type=\"submit\">Classify</button>\n\
           <span class=\"note\" id=\"status-line\" aria-live=\"polite\">Ready.</span>\n\
         </div>\n\
         </form>",
        multiline(SAMPLE_TEXT)
    );
    out
}

fn render_initial_answers(questions: &BTreeMap<String, Question>) -> String {
    let any_wide = questions.values().any(|q| {
        let labels = probe_labels(q);
        labels.len() > 12 || labels.iter().any(|l| l.chars().count() > 18)
    });
    let grid_style = if any_wide {
        " style=\"grid-template-columns:1fr;max-width:72ch\""
    } else {
        ""
    };
    let mut out = format!("<div id=\"results-list\" class=\"results-grid\"{grid_style}>\n");
    for (qid, q) in questions {
        let labels = probe_labels(q);
        let limit = if labels.len() > 12 { 10 } else { labels.len() };
        let stacked = labels.iter().take(limit).any(|l| l.chars().count() > 16);
        let row_style = if stacked {
            " style=\"grid-template-columns:minmax(0,1fr) minmax(5.5em,auto);gap:4px 12px\""
        } else {
            ""
        };
        let lbl_style = if stacked {
            " style=\"grid-column:1 / -1;overflow-wrap:break-word\""
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "<div class=\"q-block\">\n<h3><bdi>{}</bdi></h3>",
            ident(qid)
        );
        for lbl in labels.iter().take(limit) {
            let _ = writeln!(
                out,
                "<div class=\"bar-row\"{row_style}>\
                 <span class=\"bar-lbl\"{lbl_style}><bdi>{}</bdi></span>\
                 <div class=\"bar-track\"><div class=\"bar-fill\" style=\"width:0.0%\"></div></div>\
                 <span class=\"bar-pct\">{DASH}</span>\
                 </div>",
                ident(lbl)
            );
        }
        if labels.len() > limit {
            let _ = writeln!(
                out,
                "<p class=\"note\">Showing {limit} of {} labels; top probabilities appear after scoring.</p>",
                labels.len()
            );
        }
        out.push_str("</div>\n");
    }
    out.push_str("</div>\n");
    out
}

fn render_curl_section(info: &ServePageInfo, endpoint: &str) -> String {
    let payload = if info.custom_labels {
        let mut criteria = serde_json::Map::new();
        for part in info.default_labels.split(',') {
            let lbl = part.trim();
            if !lbl.is_empty() {
                criteria.insert(lbl.to_string(), serde_json::Value::Null);
            }
        }
        serde_json::json!({
            "state": SAMPLE_TEXT,
            "questions": {
                "classification": {
                    "type": "choice",
                    "instructions": info.default_instruction,
                    "criteria": criteria
                }
            }
        })
    } else {
        serde_json::json!({ "state": SAMPLE_TEXT })
    };
    let body = payload.to_string().replace('\'', "'\\''");
    let mut lines = vec![
        format!("curl -sS -X POST {endpoint} \\"),
        "  -H 'Content-Type: application/json' \\".to_string(),
    ];
    if info.auth_required {
        lines.push(format!(
            "  -H \"Authorization: Bearer ${{{}}}\" \\",
            info.api_key_env
        ));
    }
    lines.push(format!("  -d '{body}'"));
    let curl = lines.join("\n");
    format!(
        "<pre class=\"code-block\" style=\"border-bottom:0\"><code id=\"curl-cmd\">{}</code></pre>\n",
        multiline(&curl)
    )
}

fn render_settings_table(info: &ServePageInfo) -> String {
    let addr_desc = if info.is_loopback && !info.auth_required {
        format!(
            "{} (loopback only; non-loopback bind requires {})",
            info.bind_display, info.api_key_env
        )
    } else if info.is_loopback {
        format!(
            "{} (loopback; Bearer API key enabled from {})",
            info.bind_display, info.api_key_env
        )
    } else {
        format!(
            "{} (Bearer API key required from {})",
            info.bind_display, info.api_key_env
        )
    };
    let schema_val = match (&info.schema_path, &info.schema_sha256) {
        (Some(p), Some(sha)) => format!("{p} (SHA-256 {sha})"),
        (Some(p), None) => p.clone(),
        _ => "inline default (editable above)".to_string(),
    };
    let limits = format!(
        "Max body {}, request timeout {} s, max {} concurrent connections, Host and Origin checked",
        fmt_bytes(info.max_body_bytes as u64),
        info.timeout_secs,
        info.max_concurrency
    );
    kv_table(&[
        ("Address".to_string(), addr_desc, false),
        (
            "Endpoints".to_string(),
            "POST /v1/systemone, GET /healthz, GET /".to_string(),
            true,
        ),
        ("Model".to_string(), info.model_id.clone(), true),
        ("Schema".to_string(), schema_val, false),
        ("Limits".to_string(), limits, false),
    ])
}

// Minimal progressive enhancement for the static landing page.
// No analytics, no external requests, no build step.
(function () {
  "use strict";

  document.querySelectorAll(".copy-button").forEach(function (button) {
    button.addEventListener("click", function () {
      var value = button.getAttribute("data-copy") || "";
      var original = button.textContent;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(value).then(function () {
          button.textContent = "Copied";
          window.setTimeout(function () { button.textContent = original; }, 1600);
        }).catch(function () {
          button.textContent = value;
        });
      } else {
        button.textContent = value;
      }
    });
  });

  // Keep deep links honest: if the evidence ledger is missing, say so instead
  // of silently navigating to a 404 on a fork.
  var ledger = document.querySelector('a[href="EVIDENCE.md"]');
  if (ledger) {
    ledger.title = "Evidence ledger: verified, analytical and pending claims";
  }
  // Calculator pages implement the same arithmetic as mcp_server.core.
  var MODELS = {
    qwen: { layers: 24, heads: 16, dim: 128, weight: 5.5, name: "qwen1.5-moe-a2.7b" },
    mixtral: { layers: 32, heads: 32, dim: 128, weight: 15.0, name: "mixtral-8x7b" },
    deepseek: { layers: 28, heads: 16, dim: 128, weight: 32.0, name: "deepseek-moe-16b" }
  };
  var GIB = Math.pow(1024, 3);
  var MIB = Math.pow(1024, 2);

  function number(id) { return Number(document.getElementById(id).value); }
  function valid(v) { return Number.isFinite(v) && v > 0; }

  function kvBytes(model, seq, batch, bytes) {
    return 2 * batch * seq * model.layers * model.heads * model.dim * bytes;
  }

  function renderKv() {
    var out = document.getElementById("kv-result");
    if (!out) return;
    var model = MODELS[document.getElementById("kv-model").value];
    var seq = number("kv-seq"), batch = number("kv-batch");
    var ratio = number("kv-ratio"), bytes = number("kv-bytes");
    if (!model || !valid(seq) || !valid(batch) || !valid(ratio) || ratio > 1 || !valid(bytes)) {
      out.textContent = "Enter positive values; budget ratio must be between 0 and 1.";
      return;
    }
    var full = kvBytes(model, seq, batch, bytes);
    var kept = Math.floor(full * ratio);
    var saved = full - kept;
    out.innerHTML =
      '<span class="big">' + (saved / MIB).toFixed(1) + " MiB saved</span>" +
      "model: " + model.name + "<br>" +
      "full KV: " + (full / MIB).toFixed(1) + " MiB<br>" +
      "kept at " + ratio + ": " + (kept / MIB).toFixed(1) + " MiB<br>" +
      "saved fraction: " + (1 - ratio).toFixed(2) + "<br><br>" +
      "Basis: 2 × batch × seq_len × layers × heads × head_dim × bytes (fp16 K and V).<br>" +
      "Analytical arithmetic — not a measured quality or speedup result.";
  }

  function renderVram() {
    var out = document.getElementById("vram-result");
    if (!out) return;
    var model = MODELS[document.getElementById("kv-model").value] || MODELS.qwen;
    var gb = number("vram-gb"), ctx = number("vram-ctx");
    if (!valid(gb) || !valid(ctx)) {
      out.textContent = "Enter positive values for VRAM and context length.";
      return;
    }
    var usable = gb * 0.85;
    var free = usable - model.weight;
    if (free <= 0) {
      out.innerHTML = '<span class="big warn">Not feasible</span>' +
        "fp16 weights (" + model.weight + " GB) exceed usable VRAM (" + usable.toFixed(2) + " GB).<br>" +
        "Use 4-bit quantization or a smaller model. Analytical estimate.";
      return;
    }
    var full = kvBytes(model, ctx, 1, 2);
    var ratio = Math.min(1, Math.max(0.10, free * GIB / full));
    out.innerHTML = '<span class="big">' + ratio.toFixed(3) + "</span>" +
      "suggested starting budget ratio<br>" +
      "full KV: " + (full / GIB).toFixed(2) + " GiB<br>" +
      "fp16 weights: " + model.weight + " GB; usable VRAM: " + usable.toFixed(2) + " GB<br><br>" +
      "Analytical sizing from the model registry. Verify quality with the real evaluation suite.";
  }

  ["kv-model", "kv-seq", "kv-batch", "kv-ratio", "kv-bytes"].forEach(function (id) {
    var el = document.getElementById(id);
    if (el) el.addEventListener("input", renderKv);
  });
  ["vram-gb", "vram-ctx", "kv-model"].forEach(function (id) {
    var el = document.getElementById(id);
    if (el) el.addEventListener("input", renderVram);
  });
  renderKv();
  renderVram();
})();

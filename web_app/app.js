(() => {
  "use strict";

  const IMG_SIZE = 224;
  const CAM_GRID = 7;
  const NUM_CHANNELS = 1280;

  const state = {
    session: null,
    meta: null,
    ood: null,
    gradcamW: null,
    guidance: null,
    samples: [],
    requestId: 0,
    current: null, // holds latest accepted result for instant slider/target switch
    sessionLog: [],
    activeSampleId: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function pct(val, digits = 2) {
    return `${(val * 100).toFixed(digits)}%`;
  }

  function setStatus(kind, text) {
    const dot = $("status-dot");
    dot.className = `status-dot ${kind}`;
    $("status-text").textContent = text;
  }

  // Exact matplotlib 'jet' colormap piecewise interpolation (max diff 4.44e-16)
  function lerpStops(v, stops) {
    for (let i = 0; i < stops.length - 1; i++) {
      const [x0, y0] = stops[i];
      const [x1, y1] = stops[i + 1];
      if (v <= x1) return y0 + ((v - x0) / (x1 - x0)) * (y1 - y0);
    }
    return stops[stops.length - 1][1];
  }

  const JET_LUT = new Uint8Array(256 * 3);
  (() => {
    const rStops = [[0.0, 0.0], [0.35, 0.0], [0.66, 1.0], [0.89, 1.0], [1.0, 0.5]];
    const gStops = [[0.0, 0.0], [0.125, 0.0], [0.375, 1.0], [0.64, 1.0], [0.91, 0.0], [1.0, 0.0]];
    const bStops = [[0.0, 0.5], [0.11, 1.0], [0.34, 1.0], [0.65, 0.0], [1.0, 0.0]];
    for (let i = 0; i < 256; i++) {
      const v = i / 255;
      JET_LUT[i * 3]     = Math.round(Math.max(0, Math.min(1, lerpStops(v, rStops))) * 255);
      JET_LUT[i * 3 + 1] = Math.round(Math.max(0, Math.min(1, lerpStops(v, gStops))) * 255);
      JET_LUT[i * 3 + 2] = Math.round(Math.max(0, Math.min(1, lerpStops(v, bStops))) * 255);
    }
  })();

  // Exact cv2.INTER_LINEAR center-aligned bilinear upsample 7x7 -> 224x224
  function upsampleBilinear7to224(cam7) {
    const out = new Float32Array(IMG_SIZE * IMG_SIZE);
    const scale = CAM_GRID / IMG_SIZE;
    for (let y = 0; y < IMG_SIZE; y++) {
      const sy = Math.max(0, Math.min(CAM_GRID - 1, (y + 0.5) * scale - 0.5));
      const y0 = Math.floor(sy);
      const y1 = Math.min(y0 + 1, CAM_GRID - 1);
      const wy = sy - y0;
      const rowOffset = y * IMG_SIZE;
      for (let x = 0; x < IMG_SIZE; x++) {
        const sx = Math.max(0, Math.min(CAM_GRID - 1, (x + 0.5) * scale - 0.5));
        const x0 = Math.floor(sx);
        const x1 = Math.min(x0 + 1, CAM_GRID - 1);
        const wx = sx - x0;
        const top = cam7[y0 * CAM_GRID + x0] * (1 - wx) + cam7[y0 * CAM_GRID + x1] * wx;
        const bot = cam7[y1 * CAM_GRID + x0] * (1 - wx) + cam7[y1 * CAM_GRID + x1] * wx;
        out[rowOffset + x] = top * (1 - wy) + bot * wy;
      }
    }
    return out;
  }

  function computeGradCam7x7(convFloat, classIdx) {
    const W = state.gradcamW.W_logits; // [1280][4]
    const cam = new Float32Array(49);
    let maxVal = 0;
    for (let p = 0; p < 49; p++) {
      const base = p * NUM_CHANNELS;
      let sum = 0;
      for (let k = 0; k < NUM_CHANNELS; k++) {
        sum += convFloat[base + k] * W[k][classIdx];
      }
      const v = sum > 0 ? sum : 0;
      cam[p] = v;
      if (v > maxVal) maxVal = v;
    }
    const denom = maxVal + 1e-8;
    for (let p = 0; p < 49; p++) cam[p] /= denom;
    return cam;
  }

  // Preprocessing & Pixel stats matching Phase 3 Cell 6
  const scratchCanvas = document.createElement("canvas");
  scratchCanvas.width = IMG_SIZE;
  scratchCanvas.height = IMG_SIZE;
  const scratchCtx = scratchCanvas.getContext("2d", { willReadFrequently: true });

  function preprocessImageTo224(imgEl) {
    scratchCtx.clearRect(0, 0, IMG_SIZE, IMG_SIZE);
    scratchCtx.fillStyle = "#000000";
    scratchCtx.fillRect(0, 0, IMG_SIZE, IMG_SIZE);
    scratchCtx.imageSmoothingEnabled = true;
    scratchCtx.imageSmoothingQuality = "high";
    scratchCtx.drawImage(imgEl, 0, 0, IMG_SIZE, IMG_SIZE);

    const rgba = scratchCtx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;
    const nPix = IMG_SIZE * IMG_SIZE;
    const rgbUint8 = new Uint8Array(nPix * 3);
    const inputFloat = new Float32Array(nPix * 3);

    for (let i = 0; i < nPix; i++) {
      const r = rgba[i * 4];
      const g = rgba[i * 4 + 1];
      const b = rgba[i * 4 + 2];
      rgbUint8[i * 3] = r;
      rgbUint8[i * 3 + 1] = g;
      rgbUint8[i * 3 + 2] = b;
      inputFloat[i * 3] = (r / 127.5) - 1.0;
      inputFloat[i * 3 + 1] = (g / 127.5) - 1.0;
      inputFloat[i * 3 + 2] = (b / 127.5) - 1.0;
    }
    return { rgbUint8, inputFloat };
  }

  function computePixelStats(rgbUint8) {
    const nPix = IMG_SIZE * IMG_SIZE;
    let sumLum = 0, sumSat = 0, colorful = 0, white = 0, dark = 0;
    const lums = new Float32Array(nPix);
    for (let i = 0; i < nPix; i++) {
      const r = rgbUint8[i * 3];
      const g = rgbUint8[i * 3 + 1];
      const b = rgbUint8[i * 3 + 2];
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      lums[i] = lum;
      sumLum += lum;
      const mx = Math.max(r, g, b);
      const mn = Math.min(r, g, b);
      const sat = mx - mn;
      sumSat += sat;
      if (sat > 25.0) colorful++;
      if (lum > 235.0) white++;
      if (lum < 25.0) dark++;
    }
    const meanLum = sumLum / nPix;
    let varLum = 0;
    for (let i = 0; i < nPix; i++) {
      const d = lums[i] - meanLum;
      varLum += d * d;
    }
    return {
      meanLum,
      stdLum: Math.sqrt(varLum / nPix),
      meanSat: sumSat / nPix,
      colorfulRatio: colorful / nPix,
      whiteRatio: white / nPix,
      darkRatio: dark / nPix,
    };
  }

  function dotProduct(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  function computeEmbeddingAndEnergy(gapFloat, logitsFloat) {
    let normSq = 0;
    for (let i = 0; i < gapFloat.length; i++) normSq += gapFloat[i] * gapFloat[i];
    const norm = Math.sqrt(normSq) + 1e-8;
    const gNorm = new Float32Array(gapFloat.length);
    for (let i = 0; i < gapFloat.length; i++) gNorm[i] = gapFloat[i] / norm;

    let maxCos = -Infinity;
    for (const proto of state.ood.class_prototypes_l2) {
      const c = dotProduct(gNorm, proto);
      if (c > maxCos) maxCos = c;
    }
    const globalCos = dotProduct(gNorm, state.ood.global_centroid_l2);

    let maxL = -Infinity;
    for (let i = 0; i < logitsFloat.length; i++) {
      if (logitsFloat[i] > maxL) maxL = logitsFloat[i];
    }
    let sumExp = 0;
    for (let i = 0; i < logitsFloat.length; i++) sumExp += Math.exp(logitsFloat[i] - maxL);
    const energy = -(maxL + Math.log(sumExp));
    return { maxCos, globalCos, energy };
  }

  function checkPixelGate(stats, wOrig, hOrig) {
    const thr = state.ood.thresholds;
    const ar = wOrig / Math.max(hOrig, 1);
    if (wOrig < thr.min_width_px || hOrig < thr.min_height_px) return { ok: false, reason: "too_small" };
    if (ar < thr.min_aspect_ratio || ar > thr.max_aspect_ratio) return { ok: false, reason: "extreme_aspect_ratio" };
    if (stats.stdLum < thr.min_std_lum) return { ok: false, reason: "blank_or_low_contrast" };
    if (stats.meanSat > thr.max_mean_sat || stats.colorfulRatio > thr.max_colorful_ratio) return { ok: false, reason: "color_photo_non_mri" };
    if (stats.whiteRatio > thr.max_white_ratio) return { ok: false, reason: "document_or_white_screenshot" };
    return { ok: true, reason: "accepted" };
  }

  function checkFeatureGate(maxCos, energy) {
    const thr = state.ood.thresholds;
    if (maxCos < thr.min_max_class_cosine) return { ok: false, reason: "ood_feature_mismatch" };
    if (energy > thr.max_energy) return { ok: false, reason: "ood_high_energy" };
    return { ok: true, reason: "accepted" };
  }

  // Strictly clears every stale visual, metric, canvas, and guidance element
  function clearAnalysisView(showEmpty = true) {
    state.current = null;
    $("rejection-card").classList.add("hidden");
    $("results-workspace").classList.add("hidden");
    $("analysis-loading").classList.add("hidden");
    $("input-meta-bar").classList.add("hidden");
    $("pred-sample-truth").classList.add("hidden");
    $("prob-bars").innerHTML = "";
    $("gate-telemetry").innerHTML = "";
    $("reject-telemetry").innerHTML = "";
    for (const cid of ["canvas-original", "canvas-heatmap", "canvas-overlay"]) {
      const ctx = $(cid).getContext("2d");
      ctx.clearRect(0, 0, IMG_SIZE, IMG_SIZE);
    }
    $("btn-download-png").disabled = true;
    if (showEmpty) $("analysis-empty").classList.remove("hidden");
    else $("analysis-empty").classList.add("hidden");
  }

  function setActiveSampleButton(sampleId) {
    state.activeSampleId = sampleId;
    document.querySelectorAll(".sample-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.sampleId === sampleId);
    });
  }

  function renderTelemetry(containerId, { wOrig, hOrig, stats, maxCos, energy, reason }) {
    const thr = state.ood.thresholds;
    const ar = wOrig > 0 && hOrig > 0 ? wOrig / hOrig : 0;
    const items = [
      { k: "Original Size", v: wOrig ? `${wOrig}×${hOrig} px` : "Unreadable", fail: reason === "too_small" },
      { k: "Aspect Ratio", v: wOrig ? `${ar.toFixed(2)} (0.45–2.20)` : "N/A", fail: reason === "extreme_aspect_ratio" },
      { k: "Contrast (std lum)", v: stats ? `${stats.stdLum.toFixed(1)} (≥${thr.min_std_lum})` : "N/A", fail: reason === "blank_or_low_contrast" },
      { k: "Mean Saturation", v: stats ? `${stats.meanSat.toFixed(2)} (≤${thr.max_mean_sat})` : "N/A", fail: reason === "color_photo_non_mri" },
      { k: "Colorful Pixels", v: stats ? `${(stats.colorfulRatio * 100).toFixed(1)}% (≤${(thr.max_colorful_ratio * 100).toFixed(1)}%)` : "N/A", fail: reason === "color_photo_non_mri" },
      { k: "White Ratio (>235)", v: stats ? `${(stats.whiteRatio * 100).toFixed(1)}% (≤${(thr.max_white_ratio * 100).toFixed(1)}%)` : "N/A", fail: reason === "document_or_white_screenshot" },
      { k: "Max Cosine Sim", v: maxCos !== null && maxCos !== undefined ? `${maxCos.toFixed(3)} (≥${thr.min_max_class_cosine.toFixed(3)})` : "Skipped", fail: reason === "ood_feature_mismatch" },
      { k: "Logit Energy (2nd)", v: energy !== null && energy !== undefined ? `${energy.toFixed(2)} (≤${thr.max_energy.toFixed(2)})` : "Skipped", fail: reason === "ood_high_energy" },
    ];
    $(containerId).innerHTML = items.map((it) => `
      <div class="tel-item ${it.fail ? "fail" : ""}">
        <div class="tel-k">${escapeHtml(it.k)}</div>
        <div class="tel-v">${escapeHtml(it.v)}</div>
      </div>
    `).join("");
  }

  function showRejection({ reason, filename, dimsText, stats, wOrig, hOrig, maxCos = null, energy = null, sourceLabel, latencyMs = 0 }) {
    clearAnalysisView(false);
    const msg = state.guidance.rejection_messages[reason] || state.guidance.rejection_messages.invalid_file;
    $("input-meta-bar").classList.remove("hidden");
    $("input-filename").textContent = filename;
    $("input-dims").textContent = dimsText;
    const rb = $("input-role-badge");
    rb.className = "badge badge-danger";
    rb.textContent = "Rejected by Gate";

    $("reject-title").textContent = msg.title;
    $("reject-explanation").textContent = msg.explanation;
    $("reject-fix").textContent = msg.how_to_fix;
    renderTelemetry("reject-telemetry", { wOrig, hOrig, stats, maxCos, energy, reason });
    $("rejection-card").classList.remove("hidden");

    recordLog({
      source: sourceLabel,
      name: filename,
      dims: dimsText,
      status: "REJECTED",
      detail: reason,
      conf: "—",
      ms: latencyMs ? `${Math.round(latencyMs)} ms` : "—",
    });
  }

  function drawCanvases() {
    if (!state.current) return;
    const { rgbUint8, convFloat } = state.current;
    const targetIdx = parseInt($("cam-target-select").value, 10);
    const alpha = parseInt($("opacity-slider").value, 10) / 100;
    $("opacity-value").textContent = `${Math.round(alpha * 100)}%`;

    const clsKey = state.meta.classes[targetIdx];
    const clsName = state.meta.display_labels[clsKey] || clsKey;
    $("cam-target-label").textContent = clsName;

    const cam7 = computeGradCam7x7(convFloat, targetIdx);
    const cam224 = upsampleBilinear7to224(cam7);

    const origCtx = $("canvas-original").getContext("2d");
    const heatCtx = $("canvas-heatmap").getContext("2d");
    const overCtx = $("canvas-overlay").getContext("2d");

    const origImg = origCtx.createImageData(IMG_SIZE, IMG_SIZE);
    const heatImg = heatCtx.createImageData(IMG_SIZE, IMG_SIZE);
    const overImg = overCtx.createImageData(IMG_SIZE, IMG_SIZE);

    const nPix = IMG_SIZE * IMG_SIZE;
    for (let i = 0; i < nPix; i++) {
      const r = rgbUint8[i * 3];
      const g = rgbUint8[i * 3 + 1];
      const b = rgbUint8[i * 3 + 2];
      const lutIdx = Math.max(0, Math.min(255, Math.round(cam224[i] * 255))) * 3;
      const jr = JET_LUT[lutIdx];
      const jg = JET_LUT[lutIdx + 1];
      const jb = JET_LUT[lutIdx + 2];

      const p = i * 4;
      origImg.data[p] = r; origImg.data[p + 1] = g; origImg.data[p + 2] = b; origImg.data[p + 3] = 255;
      heatImg.data[p] = jr; heatImg.data[p + 1] = jg; heatImg.data[p + 2] = jb; heatImg.data[p + 3] = 255;
      overImg.data[p]     = Math.round((1 - alpha) * r + alpha * jr);
      overImg.data[p + 1] = Math.round((1 - alpha) * g + alpha * jg);
      overImg.data[p + 2] = Math.round((1 - alpha) * b + alpha * jb);
      overImg.data[p + 3] = 255;
    }
    origCtx.putImageData(origImg, 0, 0);
    heatCtx.putImageData(heatImg, 0, 0);
    overCtx.putImageData(overImg, 0, 0);
  }

  function renderGuidance(predKey, maxProb) {
    const gLib = state.guidance;
    const tiers = gLib.confidence_tiers;
    let tierKey = "low";
    if (maxProb >= tiers.high.min_prob) tierKey = "high";
    else if (maxProb >= tiers.moderate.min_prob) tierKey = "moderate";
    const tier = tiers[tierKey];

    const tb = $("pred-tier-badge");
    tb.className = `badge badge-${tier.tone}`;
    tb.textContent = tier.label;

    const gb = $("guidance-tier-banner");
    gb.className = `alert alert-${tier.tone}`;
    gb.innerHTML = `<strong>${escapeHtml(tier.label)}:</strong> ${escapeHtml(tier.message)}`;

    const cg = gLib.classes[predKey];
    $("guidance-summary").textContent = cg.summary;
    $("guidance-appearance").textContent = cg.typical_mri_appearance;
    $("guidance-gradcam").textContent = cg.gradcam_interpretation;
    $("guidance-confusion").textContent = cg.common_model_confusions;
    $("guidance-next-steps").innerHTML = cg.educational_next_steps.map((s) => `<li>${escapeHtml(s)}</li>`).join("");
    $("guidance-doctor-qs").innerHTML = cg.questions_for_doctor.map((s) => `<li>${escapeHtml(s)}</li>`).join("");

    $("guidance-class-faqs").innerHTML = cg.faqs.map((f) => `
      <details class="faq-item">
        <summary>${escapeHtml(f.q)}</summary>
        <p>${escapeHtml(f.a)}</p>
      </details>
    `).join("");

    $("guidance-general-faqs").innerHTML = gLib.general_faqs.map((f) => `
      <details class="faq-item">
        <summary>${escapeHtml(f.q)}</summary>
        <p>${escapeHtml(f.a)}</p>
      </details>
    `).join("");

    $("guidance-provenance").textContent = `Provenance: ${gLib.provenance}`;
    $("guidance-disclaimer").textContent = gLib.disclaimer_full;
  }

  function downloadThreePanelPng() {
    if (!state.current) return;
    const { filename, predLabel, maxProb } = state.current;
    const out = document.createElement("canvas");
    out.width = 720;
    out.height = 312;
    const ctx = out.getContext("2d");

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 16px system-ui, -apple-system, sans-serif";
    ctx.fillText(`Prediction: ${predLabel} (${pct(maxProb, 1)}) — ${filename.slice(0, 40)}`, 16, 26);

    const targetName = $("cam-target-label").textContent;
    const panels = [
      { el: $("canvas-original"), cap: "Original MRI (224×224)", x: 16 },
      { el: $("canvas-heatmap"),  cap: `Grad-CAM (${targetName})`, x: 248 },
      { el: $("canvas-overlay"),  cap: `Overlay (${$("opacity-value").textContent})`, x: 480 },
    ];
    for (const p of panels) {
      ctx.drawImage(p.el, p.x, 40, 224, 224);
      ctx.fillStyle = "#334155";
      ctx.font = "600 12px system-ui, -apple-system, sans-serif";
      ctx.fillText(p.cap, p.x, 281);
    }
    ctx.fillStyle = "#64748b";
    ctx.font = "11px system-ui, -apple-system, sans-serif";
    ctx.fillText("Educational research prototype only — NOT a medical diagnosis. MobileNetV2 ONNX Runtime Web.", 16, 301);

    const link = document.createElement("a");
    link.download = `gradcam_${filename.replace(/[^a-zA-Z0-9_-]+/g, "_")}.png`;
    link.href = out.toDataURL("image/png");
    link.click();
  }

  async function runInferenceOnImage(imgEl, { filename, sourceLabel, sampleMeta = null }) {
    const myReq = ++state.requestId;
    clearAnalysisView(false);

    if (!state.session) {
      $("analysis-loading").classList.remove("hidden");
      $("loading-text").textContent = "Waiting for ONNX model to finish loading…";
      return;
    }

    const wOrig = imgEl.naturalWidth || 0;
    const hOrig = imgEl.naturalHeight || 0;
    const dimsText = wOrig && hOrig ? `${wOrig}×${hOrig} px` : "Unreadable";

    $("analysis-loading").classList.remove("hidden");
    $("loading-text").textContent = "Running validation gate & MobileNetV2 inference…";

    // Allow spinner to paint smoothly
    await new Promise((resolve) => requestAnimationFrame(resolve));
    if (myReq !== state.requestId) return;

    const t0 = performance.now();
    const { rgbUint8, inputFloat } = preprocessImageTo224(imgEl);
    const stats = computePixelStats(rgbUint8);

    // Stage A: pixel/resolution checks
    const pGate = checkPixelGate(stats, wOrig, hOrig);
    if (!pGate.ok) {
      showRejection({
        reason: pGate.reason,
        filename, dimsText, stats, wOrig, hOrig,
        sourceLabel, latencyMs: performance.now() - t0,
      });
      return;
    }

    // Stage B: ONNX forward pass (single pass gives conv, gap, logits, probs!)
    let outputs;
    try {
      const inputTensor = new ort.Tensor("float32", inputFloat, [1, IMG_SIZE, IMG_SIZE, 3]);
      outputs = await state.session.run({ [state.meta.onnx.input_name]: inputTensor });
    } catch (err) {
      if (myReq !== state.requestId) return;
      showRejection({
        reason: "invalid_file",
        filename, dimsText, stats, wOrig, hOrig,
        sourceLabel, latencyMs: performance.now() - t0,
      });
      console.error("ONNX inference error:", err);
      return;
    }
    if (myReq !== state.requestId) return;

    const oMap = state.meta.onnx.output_map;
    const convFloat = outputs[oMap.conv_features].data;
    const gapFloat = outputs[oMap.gap_embedding].data;
    const logitsFloat = outputs[oMap.logits].data;
    const probsFloat = outputs[oMap.probabilities].data;

    const { maxCos, energy } = computeEmbeddingAndEnergy(gapFloat, logitsFloat);
    const fGate = checkFeatureGate(maxCos, energy);
    const latencyMs = performance.now() - t0;

    if (!fGate.ok) {
      showRejection({
        reason: fGate.reason,
        filename, dimsText, stats, wOrig, hOrig, maxCos, energy,
        sourceLabel, latencyMs,
      });
      return;
    }

    // Accepted — populate UI!
    const classes = state.meta.classes;
    const ranked = classes
      .map((key, idx) => ({ key, idx, label: state.meta.display_labels[key] || key, prob: probsFloat[idx] }))
      .sort((a, b) => b.prob - a.prob);
    const top = ranked[0];
    const runner = ranked[1];

    clearAnalysisView(false);
    state.current = { filename, rgbUint8, convFloat, predIdx: top.idx, predLabel: top.label, maxProb: top.prob };

    $("input-meta-bar").classList.remove("hidden");
    $("input-filename").textContent = filename;
    $("input-dims").textContent = dimsText;
    const rb = $("input-role-badge");
    if (sampleMeta) {
      rb.className = sampleMeta.role === "boundary" ? "badge badge-warning" : "badge badge-neutral";
      rb.textContent = sampleMeta.role === "boundary" ? "Boundary Test Sample" : "Unseen Test Sample";
    } else {
      rb.className = "badge badge-neutral";
      rb.textContent = "User Upload";
    }

    $("pred-label").textContent = top.label;
    $("pred-confidence").textContent = pct(top.prob, 1);
    $("pred-latency").textContent = `${Math.round(latencyMs)} ms local WASM`;

    const truthEl = $("pred-sample-truth");
    if (sampleMeta) {
      const trueLabel = state.meta.display_labels[sampleMeta.true_label] || sampleMeta.true_label;
      const isCorrect = top.key === sampleMeta.true_label;
      truthEl.className = `truth-banner ${isCorrect ? "ok" : "err"}`;
      truthEl.textContent = isCorrect
        ? `Held-out ground truth: ${trueLabel} (Correct prediction — ${sampleMeta.orig_file})`
        : `Held-out ground truth: ${trueLabel} (Real model error — predicted ${top.label} on ${sampleMeta.orig_file})`;
      truthEl.classList.remove("hidden");
    }

    $("prob-bars").innerHTML = ranked.map((r, i) => `
      <div>
        <div class="prob-row-head">
          <span><strong>${escapeHtml(r.label)}</strong></span>
          <span>${pct(r.prob, 2)}</span>
        </div>
        <div class="prob-track">
          <div class="prob-fill ${i === 0 ? "top" : ""}" style="width: ${(r.prob * 100).toFixed(2)}%"></div>
        </div>
      </div>
    `).join("");

    const margin = top.prob - runner.prob;
    $("runnerup-note").textContent = `Runner-up: ${runner.label} (${pct(runner.prob, 2)}) · Margin over runner-up: ${pct(margin, 2)}.`;

    $("gate-summary-badge").className = "badge badge-success";
    $("gate-summary-badge").textContent = "Passed";
    renderTelemetry("gate-telemetry", { wOrig, hOrig, stats, maxCos, energy, reason: "accepted" });

    // Select predicted class in Grad-CAM dropdown & draw canvases
    $("cam-target-select").value = String(top.idx);
    drawCanvases();
    $("btn-download-png").disabled = false;

    renderGuidance(top.key, top.prob);
    $("results-workspace").classList.remove("hidden");

    recordLog({
      source: sourceLabel,
      name: filename,
      dims: dimsText,
      status: sampleMeta && top.key !== sampleMeta.true_label ? "ACCEPTED (ERR)" : "ACCEPTED",
      detail: top.label,
      conf: pct(top.prob, 1),
      ms: `${Math.round(latencyMs)} ms`,
    });
  }

  function decodeAndRunUrl(url, opts) {
    const myReq = state.requestId + 1; // peek next id
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => runInferenceOnImage(img, opts);
    img.onerror = () => {
      if (state.requestId < myReq) state.requestId = myReq;
      showRejection({
        reason: "invalid_file",
        filename: opts.filename,
        dimsText: "Unreadable",
        stats: null, wOrig: 0, hOrig: 0,
        sourceLabel: opts.sourceLabel,
      });
    };
    img.src = url;
  }

  function handleUploadedFile(file) {
    if (!file) return;
    setActiveSampleButton(null);
    clearAnalysisView(false);
    $("analysis-loading").classList.remove("hidden");
    $("loading-text").textContent = `Decoding ${file.name}…`;

    const myReq = ++state.requestId;
    const objUrl = URL.createObjectURL(file);
    const img = new Image();
    const cleanup = () => URL.revokeObjectURL(objUrl);

    img.onload = () => {
      cleanup();
      if (myReq !== state.requestId) return;
      runInferenceOnImage(img, { filename: file.name, sourceLabel: "Upload" });
    };
    img.onerror = () => {
      cleanup();
      if (myReq !== state.requestId) return;
      showRejection({
        reason: "invalid_file",
        filename: file.name,
        dimsText: "Unreadable",
        stats: null, wOrig: 0, hOrig: 0,
        sourceLabel: "Upload",
      });
    };
    img.src = objUrl;
  }

  // Session Log
  function recordLog(entry) {
    const t = new Date().toLocaleTimeString([], { hour12: false });
    state.sessionLog.unshift({ time: t, ...entry });
    renderLog();
  }

  function renderLog() {
    const tbody = $("qa-log-tbody");
    $("qa-log-empty").classList.toggle("hidden", state.sessionLog.length > 0);
    tbody.innerHTML = state.sessionLog.map((row) => {
      const cls = row.status.startsWith("REJECT") ? "badge-danger" : row.status.includes("ERR") ? "badge-warning" : "badge-success";
      return `
        <tr>
          <td>${escapeHtml(row.time)}</td>
          <td>${escapeHtml(row.source)}</td>
          <td>${escapeHtml(row.name)}</td>
          <td>${escapeHtml(row.dims)}</td>
          <td><span class="badge ${cls}">${escapeHtml(row.status)}</span></td>
          <td>${escapeHtml(row.detail)}</td>
          <td>${escapeHtml(row.conf)}</td>
          <td>${escapeHtml(row.ms)}</td>
        </tr>
      `;
    }).join("");
  }

  function exportLogCsv() {
    if (!state.sessionLog.length) return;
    const safeCell = (v) => {
      let s = String(v ?? "");
      if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`;
      return `"${s.replace(/"/g, '""')}"`;
    };
    const header = ["Time", "Source", "File", "Dims", "Status", "Prediction_or_Reason", "Confidence", "Latency"];
    const lines = [header.join(",")];
    for (const r of state.sessionLog) {
      lines.push([r.time, r.source, r.name, r.dims, r.status, r.detail, r.conf, r.ms].map(safeCell).join(","));
    }
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "brain_tumor_mri_qa_session_log.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  // Populate Samples, Metrics, Dataset, QA tabs
  function populateSamples() {
    const normEl = $("samples-normal");
    const boundEl = $("samples-boundary");
    normEl.innerHTML = "";
    boundEl.innerHTML = "";

    for (const s of state.samples) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `sample-btn ${s.role === "boundary" ? "boundary" : ""}`;
      btn.dataset.sampleId = s.id;
      const trueDisp = state.meta.display_labels[s.true_label] || s.true_label;
      const predDisp = state.meta.display_labels[s.keras_pred_label] || s.keras_pred_label;
      const subText = s.role === "boundary"
        ? `True: ${trueDisp} → Pred: ${predDisp} (${pct(s.keras_max_prob, 1)})`
        : `${pct(s.keras_max_prob, 1)} (unseen test)`;

      btn.innerHTML = `
        <img src="${escapeHtml(s.path)}" alt="${escapeHtml(s.note)}" loading="lazy" />
        <span class="sample-cap">${escapeHtml(trueDisp)}${s.role === "boundary" ? " [Error]" : ""}</span>
        <span class="sample-sub">${escapeHtml(subText)}</span>
      `;
      btn.addEventListener("click", () => {
        setActiveSampleButton(s.id);
        decodeAndRunUrl(s.path, { filename: s.filename, sourceLabel: s.role === "boundary" ? "Boundary Sample" : "Test Sample", sampleMeta: s });
      });
      (s.role === "boundary" ? boundEl : normEl).appendChild(btn);
    }
  }

  function populateGallery(containerId, items) {
    const available = new Set(state.meta.web_figures || []);
    const el = $(containerId);
    el.innerHTML = items.filter((it) => available.has(it.file)).map((it) => `
      <figure class="gallery-card" data-src="assets/${escapeHtml(it.file)}" data-cap="${escapeHtml(it.caption)}">
        <img src="assets/${escapeHtml(it.file)}" alt="${escapeHtml(it.caption)}" loading="lazy" />
        <figcaption>${escapeHtml(it.caption)}</figcaption>
      </figure>
    `).join("");
    el.querySelectorAll(".gallery-card").forEach((card) => {
      card.addEventListener("click", () => openLightbox(card.dataset.src, card.dataset.cap));
    });
  }

  function populateMetricsTab() {
    const tm = state.meta.phase3_test.selected;
    const baseRef = state.meta.phase3_test.baseline_posthoc_ref;
    const vBase = state.meta.phase2_validation.baseline;
    const vFt = state.meta.phase2_validation.finetuned;
    const ox = state.meta.onnx;

    const kpis = [
      { l: "Test Accuracy", v: pct(tm.accuracy, 2), s: `95% CI: ${pct(tm.accuracy_wilson_95ci[0], 2)}–${pct(tm.accuracy_wilson_95ci[1], 2)}` },
      { l: "Macro F1-Score", v: pct(tm.macro_f1, 2), s: `${tm.n_correct}/${tm.n_samples} correct (${tm.n_errors} errors)` },
      { l: "Macro ROC-AUC", v: tm.macro_roc_auc_ovr.toFixed(4), s: "One-vs-Rest across 4 classes" },
      { l: "Calibration (ECE)", v: tm.ece_10bins.toFixed(4), s: `Test log loss: ${tm.log_loss.toFixed(4)}` },
      { l: "ONNX Parity", v: ox.full_test_prediction_agreement, s: `Max prob diff: ${ox.full_test_max_prob_diff}` },
      { l: "Model Size", v: `${ox.onnx_size_mb.toFixed(2)} MB`, s: `opset ${ox.opset} · IR ${ox.ir_version}` },
    ];
    $("metrics-kpis").innerHTML = kpis.map((k) => `
      <div class="kpi-card">
        <div class="kpi-label">${escapeHtml(k.l)}</div>
        <div class="kpi-val">${escapeHtml(k.v)}</div>
        <div class="kpi-sub">${escapeHtml(k.s)}</div>
      </div>
    `).join("");

    $("comparison-tbody").innerHTML = [
      { name: "Stage 1 Baseline (Val)", acc: vBase.val_accuracy, f1: vBase.val_macro_f1, ll: vBase.val_log_loss, auc: vBase.val_macro_roc_auc_ovr, hi: false },
      { name: "Stage 2 Fine-Tuned (Val ★)", acc: vFt.val_accuracy, f1: vFt.val_macro_f1, ll: vFt.val_log_loss, auc: vFt.val_macro_roc_auc_ovr, hi: true },
      { name: "Stage 1 Baseline (Test Ref)", acc: baseRef.accuracy, f1: baseRef.macro_f1, ll: baseRef.log_loss, auc: baseRef.macro_roc_auc_ovr, hi: false },
      { name: "Stage 2 Fine-Tuned (Test)", acc: tm.accuracy, f1: tm.macro_f1, ll: tm.log_loss, auc: tm.macro_roc_auc_ovr, hi: true },
    ].map((r) => `
      <tr class="${r.hi ? "highlight-row" : ""}">
        <td>${escapeHtml(r.name)}</td>
        <td>${pct(r.acc, 2)}</td>
        <td>${pct(r.f1, 2)}</td>
        <td>${r.ll.toFixed(4)}</td>
        <td>${r.auc.toFixed(4)}</td>
      </tr>
    `).join("");

    $("perclass-tbody").innerHTML = state.meta.classes.map((c) => {
      const d = tm.per_class[c];
      return `
        <tr>
          <td><strong>${escapeHtml(state.meta.display_labels[c])}</strong></td>
          <td>${pct(d.precision, 2)}</td>
          <td>${pct(d.recall, 2)}</td>
          <td>${pct(d.f1, 2)}</td>
          <td>${d.roc_auc_ovr.toFixed(4)}</td>
          <td>${d.support}</td>
        </tr>
      `;
    }).join("");

    // Dynamic confusion matrix table
    const cm = state.meta.phase3_test.confusion_matrix_counts;
    const labels = state.meta.classes.map((c) => state.meta.display_labels[c]);
    let cmHtml = `<table class="data-table"><thead><tr><th>True \\ Pred</th>${labels.map((l) => `<th style="text-align:center">${escapeHtml(l)}</th>`).join("")}</tr></thead><tbody>`;
    for (let r = 0; r < cm.length; r++) {
      const rowSum = cm[r].reduce((a, b) => a + b, 0) || 1;
      cmHtml += `<tr><th>${escapeHtml(labels[r])}</th>`;
      for (let c = 0; c < cm[r].length; c++) {
        const val = cm[r][c];
        const ratio = val / rowSum;
        const bg = r === c ? `rgba(29, 78, 216, ${(0.08 + ratio * 0.42).toFixed(2)})` : val > 0 ? `rgba(220, 38, 38, ${(0.08 + ratio * 0.55).toFixed(2)})` : "#ffffff";
        const fg = ratio > 0.65 && r === c ? "#ffffff" : "#0f172a";
        cmHtml += `<td class="cm-cell" style="background:${bg};color:${fg}">${val}<br><span style="font-size:0.72rem;font-weight:500">${(ratio * 100).toFixed(1)}%</span></td>`;
      }
      cmHtml += `</tr>`;
    }
    cmHtml += `</tbody></table>`;
    $("cm-container").innerHTML = cmHtml;

    $("top-errors-list").innerHTML = state.meta.phase3_test.top_error_pairs.map((e) => `
      <li><strong>${escapeHtml(state.meta.display_labels[e.true])} &rarr; ${escapeHtml(state.meta.display_labels[e.pred])}:</strong> ${e.count} error(s)</li>
    `).join("") + `<li class="muted">Errors inside Phase 1 mixed-label near-dup clusters: ${state.meta.phase3_test.errors_in_phase1_mixed_label_clusters} / ${tm.n_errors}</li>`;

    populateGallery("eval-gallery", [
      { file: "baseline_vs_finetuned_curves.png", caption: "Stage 1 Baseline → Stage 2 Fine-Tuning Curves" },
      { file: "val_comparison_bar.png", caption: "Validation Comparison: Baseline vs. Fine-Tuned" },
      { file: "confusion_matrix.png", caption: "Test Confusion Matrix (Counts & Recall %)" },
      { file: "roc_curves.png", caption: "Test One-vs-Rest ROC Curves" },
      { file: "per_class_metrics.png", caption: "Per-Class Precision / Recall / F1" },
      { file: "confidence_calibration.png", caption: "Confidence Histogram & Reliability Diagram" },
      { file: "gradcam_correct_examples.jpg", caption: "Grad-CAM on Correctly Classified Test Scans" },
      { file: "gradcam_error_analysis.jpg", caption: "Grad-CAM Error Analysis on Top Mistakes" },
      { file: "ood_gate_distributions.png", caption: "OOD Gate Separation (Cosine Sim & Energy)" },
    ]);
  }

  function populateDatasetTab() {
    const da = state.meta.dataset_audit;
    const kpis = [
      { l: "Raw Files Audited", v: da.raw_total.toLocaleString(), s: "Original Kaggle download" },
      { l: "Clean Unique Scans", v: da.clean_unique_images.toLocaleString(), s: `${da.exact_duplicates_removed} exact copies removed` },
      { l: "Raw Cross-Split Leaks", v: da.raw_cross_split_leakage_test_rows.toLocaleString(), s: "Raw Testing rows inside Training" },
      { l: "Mixed-Label Clusters", v: da.mixed_label_near_dup_clusters.toLocaleString(), s: "Flagged & kept within single splits" },
    ];
    $("dataset-kpis").innerHTML = kpis.map((k) => `
      <div class="kpi-card">
        <div class="kpi-label">${escapeHtml(k.l)}</div>
        <div class="kpi-val">${escapeHtml(k.v)}</div>
        <div class="kpi-sub">${escapeHtml(k.s)}</div>
      </div>
    `).join("");

    const sc = da.split_counts;
    const rows = ["train", "val", "test"].map((s) => {
      const r = sc[s];
      const tot = r.glioma + r.meningioma + r.notumor + r.pituitary;
      return `<tr><td><strong>${s.toUpperCase()}</strong></td><td>${r.glioma}</td><td>${r.meningioma}</td><td>${r.notumor}</td><td>${r.pituitary}</td><td><strong>${tot}</strong></td></tr>`;
    });
    const totals = { g: sc.train.glioma + sc.val.glioma + sc.test.glioma, m: sc.train.meningioma + sc.val.meningioma + sc.test.meningioma, n: sc.train.notumor + sc.val.notumor + sc.test.notumor, p: sc.train.pituitary + sc.val.pituitary + sc.test.pituitary };
    rows.push(`<tr class="highlight-row"><td>TOTAL</td><td>${totals.g}</td><td>${totals.m}</td><td>${totals.n}</td><td>${totals.p}</td><td>${totals.g + totals.m + totals.n + totals.p}</td></tr>`);
    $("split-tbody").innerHTML = rows.join("");

    $("limitations-list").innerHTML = state.meta.limitations.map((l) => `<li>${escapeHtml(l)}</li>`).join("");
    $("gate-honesty-box").innerHTML = `<strong>Active Gate Drivers (${escapeHtml(state.ood.synthetic_ood_blocked)} synthetic OOD blocked; ${pct(state.ood.test_mri_acceptance_rate, 2)} real test MRI accepted):</strong> ${escapeHtml(state.ood.gate_honesty_note)}`;

    populateGallery("dataset-gallery", [
      { file: "class_distribution.png", caption: "Raw vs. Clean Stratified Group Split Distribution" },
      { file: "sample_mri_grid.jpg", caption: "Representative Training MRI Grid (4 Classes)" },
      { file: "duplicate_examples.png", caption: "Audit Proof: Cross-Split Duplicate Scans Caught" },
      { file: "augmentation_preview.png", caption: "Stage 2 MRI-Appropriate Augmentation Preview" },
    ]);
  }

  function populateQaTab() {
    const cases = [
      ["Normal", "Click each of the 8 standard test MRI samples", "Accepted; matches ground-truth class, shows 4 probabilities, Grad-CAM, and guidance."],
      ["Boundary (Errors)", "Click boundary_meningioma_as_pituitary.jpg & boundary_glioma_as_meningioma.jpg", "Accepted; honestly flags real misclassification vs. held-out ground truth; inspect target-class Grad-CAM."],
      ["Explainability", "Switch 'Explain class' dropdown & drag Opacity slider (0–100%)", "Heatmap and overlay update instantaneously without re-running ONNX; Download 3-Panel PNG exports cleanly."],
      ["Invalid (Color)", "Upload an everyday color photo (car, cat, landscape, selfie)", "Rejected immediately (color_photo_non_mri); zero stale mask/prediction shown."],
      ["Invalid (Blank/Doc)", "Upload a blank frame, white PDF screenshot, or slide", "Rejected (blank_or_low_contrast or document_or_white_screenshot); telemetry highlights failing check."],
      ["Corrupted / Wrong File", "Rename a .txt file to test.jpg and upload", "Browser decode fails gracefully; shows 'Unsupported or Corrupted File' alert without console crash."],
      ["OOD Grayscale (Limit)", "Upload a B&W photo, chest X-ray, or brain CT scan", "Cosine similarity gate blocks many mismatches; document honestly if any real grayscale scan slips through."],
      ["State Hygiene", "Load valid MRI → immediately upload color photo → reset", "Old probabilities, Grad-CAM canvas, download button, and truth banner clear cleanly every time."],
    ];
    $("qa-matrix-tbody").innerHTML = cases.map((c) => `
      <tr>
        <td><strong>${escapeHtml(c[0])}</strong></td>
        <td>${escapeHtml(c[1])}</td>
        <td>${escapeHtml(c[2])}</td>
      </tr>
    `).join("");
  }

  // Lightbox
  function openLightbox(src, caption) {
    $("lightbox-img").src = src;
    $("lightbox-caption").textContent = caption;
    $("lightbox").classList.remove("hidden");
  }
  function closeLightbox() {
    $("lightbox").classList.add("hidden");
    $("lightbox-img").src = "";
  }

  function wireEvents() {
    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const t = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === `tab-${t}`);
        });
      });
    });

    // Upload & drag/drop
    const dz = $("drop-zone");
    const fi = $("file-input");
    $("btn-browse").addEventListener("click", (e) => { e.stopPropagation(); fi.click(); });
    dz.addEventListener("click", () => fi.click());
    dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fi.click(); } });
    fi.addEventListener("change", () => {
      if (fi.files && fi.files[0]) handleUploadedFile(fi.files[0]);
      fi.value = "";
    });
    ["dragenter", "dragover"].forEach((ev) => {
      dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("dragover"); });
    });
    ["dragleave", "drop"].forEach((ev) => {
      dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("dragover"); });
    });
    dz.addEventListener("drop", (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (file) handleUploadedFile(file);
    });

    $("btn-clear").addEventListener("click", () => {
      state.requestId++;
      setActiveSampleButton(null);
      clearAnalysisView(true);
    });

    $("cam-target-select").addEventListener("change", drawCanvases);
    $("opacity-slider").addEventListener("input", drawCanvases);
    $("btn-download-png").addEventListener("click", downloadThreePanelPng);

    $("btn-export-log").addEventListener("click", exportLogCsv);
    $("btn-clear-log").addEventListener("click", () => { state.sessionLog = []; renderLog(); });

    $("lightbox-close").addEventListener("click", closeLightbox);
    $("lightbox").addEventListener("click", (e) => { if (e.target === $("lightbox")) closeLightbox(); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeLightbox(); });
  }

  async function init() {
    wireEvents();
    if (window.location.protocol === "file:") {
      $("protocol-warning").classList.remove("hidden");
      setStatus("error", "Local server required");
      return;
    }

    try {
      setStatus("loading", "Loading metadata & assets…");
      const [meta, ood, gradcamW, guidance, samples] = await Promise.all([
        fetch("data/model_metadata.json").then((r) => { if (!r.ok) throw new Error(`model_metadata.json HTTP ${r.status}`); return r.json(); }),
        fetch("data/ood_config.json").then((r) => { if (!r.ok) throw new Error(`ood_config.json HTTP ${r.status}`); return r.json(); }),
        fetch("data/gradcam_weights.json").then((r) => { if (!r.ok) throw new Error(`gradcam_weights.json HTTP ${r.status}`); return r.json(); }),
        fetch("data/guidance_library.json").then((r) => { if (!r.ok) throw new Error(`guidance_library.json HTTP ${r.status}`); return r.json(); }),
        fetch("data/samples_manifest.json").then((r) => { if (!r.ok) throw new Error(`samples_manifest.json HTTP ${r.status}`); return r.json(); }),
      ]);
      state.meta = meta;
      state.ood = ood;
      state.gradcamW = gradcamW;
      state.guidance = guidance;
      state.samples = samples;

      // Populate Grad-CAM target class dropdown
      $("cam-target-select").innerHTML = meta.classes.map((c, idx) =>
        `<option value="${idx}">${escapeHtml(meta.display_labels[c] || c)}</option>`
      ).join("");

      populateSamples();
      populateMetricsTab();
      populateDatasetTab();
      populateQaTab();

      // Single-threaded WASM for rock-solid Hugging Face Static Space compatibility
      setStatus("loading", `Loading ONNX model (${meta.onnx.onnx_size_mb.toFixed(2)} MB)…`);
      if (typeof ort === "undefined") {
        throw new Error("ONNX Runtime Web script failed to load from CDN.");
      }
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/";

      state.session = await ort.InferenceSession.create(meta.onnx.onnx_file, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      setStatus("ready", `Ready (${meta.onnx.onnx_size_mb.toFixed(2)} MB local WASM)`);
    } catch (err) {
      console.error("Initialization error:", err);
      setStatus("error", "Model load failed — see console");
      $("analysis-empty").innerHTML = `
        <p class="empty-title" style="color:#b91c1c">Failed to initialize web app</p>
        <p class="muted">${escapeHtml(err.message || String(err))}</p>
      `;
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();

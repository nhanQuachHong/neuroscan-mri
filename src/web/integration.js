(() => {
  const $ = id => document.getElementById(id);

  const LABEL_META = {
    'Glioma': {
      vi: 'U thần kinh đệm',
      severity: 'tumor',
      note: 'Khối u phát sinh từ tế bào thần kinh đệm, thường có vùng tổn thương không đồng nhất trên lát cắt MRI T1.',
    },
    'Meningioma': {
      vi: 'U màng não',
      severity: 'tumor',
      note: 'Khối u bám màng não sát rìa vỏ sọ; các u nhỏ dễ bị mô hình CNN truyền thống nhầm với mô bình thường.',
    },
    'Pituitary Tumor': {
      vi: 'U tuyến yên',
      severity: 'tumor',
      note: 'Khối u nằm ở vùng hố yên (sella turcica), thường quan sát rõ nhất trên mặt phẳng Sagittal và Coronal.',
    },
    'No Tumor': {
      vi: 'Không phát hiện khối u',
      severity: 'normal',
      note: 'Không ghi nhận dấu hiệu khối u nội sọ bất thường trên lát cắt MRI đang xét.',
    },
  };

  const DEMO_PREDICTIONS = {
    'Swin Transformer': [96.8, 2.1, 0.8, 0.3],
    'EfficientNetB0': [93.4, 4.1, 1.7, 0.8],
    'ResNet50': [89.6, 6.2, 3.1, 1.1],
  };
  const DEMO_NAMES = ['Glioma', 'Meningioma', 'Pituitary Tumor', 'No Tumor'];

  const PAGE_META = {
    analysis: ['Phân tích ảnh MRI não', 'Tải ảnh MRI T1, chạy suy luận trực tiếp và quan sát bản đồ chú ý Grad-CAM.'],
    compare: ['So sánh đa mô hình', 'Đối chiếu kết quả dự đoán, mức đồng thuận và phân bố xác suất giữa các kiến trúc.'],
    evaluation: ['Đánh giá & Đối chứng thực nghiệm', 'Tổng hợp chỉ số Test BRISC 2025, Pretrained vs. From Scratch (60 epoch) và Learning Curves.'],
    about: ['Dữ liệu BRISC 2025 & Thông tin dự án', 'Quy trình làm sạch dữ liệu, chống rò rỉ Train–Test và phân công nhóm nghiên cứu.'],
  };

  const modeEl = $('mode');
  const modelEl = $('model');
  const previewEl = $('preview');
  const resizedImgEl = $('resized-img');
  const runBtn = $('run');
  const runInfo = $('run-info');
  const resultEl = $('result');
  const emptyEl = $('empty');
  const noticeEl = $('notice');
  const errEl = $('err');

  let models = [];
  let samples = [];
  let benchmarksData = null;
  let currentBlob = null;
  let currentUrl = null;
  let currentName = '';
  let currentDims = '';
  let lastPrediction = null;
  let lastExplain = null;
  let xaiOpacity = 58;
  let xaiVisible = false;
  let scanTicket = 0;
  let evalTicket = 0;
  let previewTicket = 0;
  const sessionHistory = [];

  const esc = v => String(v ?? '').replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  const pct = p => p != null ? new Intl.NumberFormat('vi-VN', { style: 'percent', minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(p) : '—';
  const pct1 = p => p != null ? new Intl.NumberFormat('vi-VN', { style: 'percent', minimumFractionDigits: 1, maximumFractionDigits: 1 }).format(p) : '—';
  const num = (v, d = 2) => v != null ? new Intl.NumberFormat('vi-VN', { maximumFractionDigits: d }).format(v) : '—';
  const fmtMin = s => s != null ? num(s / 60, 1) + ' phút' : '—';
  const fmtMs = v => v != null ? num(v, 2) + ' ms' : '—';
  const isReal = () => modeEl.value === 'real';
  const readyModels = () => models.filter(m => m.ready);

  async function apiJson(path, init) {
    const res = await fetch(path, init);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Yêu cầu thất bại.');
    return data;
  }

  /* Navigation */
  document.querySelectorAll('.nav').forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll('.nav').forEach(x => x.classList.remove('active'));
      btn.classList.add('active');
      document.querySelectorAll('.section').forEach(x => x.classList.remove('visible'));
      const page = btn.dataset.page;
      $(page).classList.add('visible');
      $('title').textContent = PAGE_META[page][0];
      $('subtitle').textContent = PAGE_META[page][1];
      $('breadcrumb').textContent = btn.textContent.trim();
    };
  });

  function confidenceBadge(prob) {
    if (prob >= 0.90) return '<span class="pill ok">Độ tin cậy cao</span>';
    if (prob >= 0.70) return '<span class="pill warn">Độ tin cậy trung bình</span>';
    return '<span class="pill danger">Độ tin cậy thấp · Cần xem kỹ</span>';
  }

  /* Sidebar & Header Sync */
  function renderSidebarStatus() {
    const sideList = $('side-model-list');
    const sideBadge = $('side-mode-badge');
    if (!isReal()) {
      sideList.innerHTML = Object.keys(DEMO_PREDICTIONS).map(n =>
        '<div class="model-chip"><span><i class="dot demo"></i>' + esc(n) + '</span><span>Giả lập</span></div>'
      ).join('');
      sideBadge.textContent = '● Chế độ minh họa';
      return;
    }
    const DISPLAY_FALLBACK = { resnet50: 'ResNet50', efficientnet_b0: 'EfficientNetB0', swin: 'Swin Transformer' };
    const ready = readyModels().length;
    sideList.innerHTML = models.map(m => {
      const label = (m.name === m.id && DISPLAY_FALLBACK[m.id]) ? DISPLAY_FALLBACK[m.id] : m.name;
      return '<div class="model-chip" title="' + esc(m.error || 'Sẵn sàng suy luận') + '">' +
        '<span class="model-chip-name"><i class="dot ' + (m.ready ? 'ok' : 'warn') + '"></i>' + esc(label) + '</span>' +
        '<span class="model-chip-state ' + (m.ready ? '' : 'warn') + '">' + (m.ready ? '✓' : 'Thiếu .pth') + '</span>' +
      '</div>';
    }).join('') || '<div class="model-chip"><span class="model-chip-name"><i class="dot warn"></i>Chưa có mô hình</span></div>';
    sideBadge.textContent = ready ? ('● Mô hình thật · ' + ready + '/' + models.length) : '● Chờ file .pth';
  }

  function syncControls() {
    renderSidebarStatus();
    $('demo-sample-row').hidden = isReal() && samples.length > 0;
    $('sample').hidden = isReal();
    $('preset-bar').hidden = !isReal() || !samples.length;

    if (!isReal()) {
      noticeEl.className = 'notice';
      noticeEl.innerHTML = 'ⓘ &nbsp; <b>Chế độ minh họa</b> · Kết quả giả lập dùng để xem bố cục giao diện. Chuyển sang <b>Mô hình thật</b> để chạy suy luận trên checkpoint PyTorch đã huấn luyện.';
      $('stat-models').innerHTML = '<small>Mô hình đối chuẩn</small><strong>03 <span style="font-size:13px;font-weight:400">kiến trúc</span></strong><em>Chế độ dữ liệu mẫu</em>';
      $('stat-status').innerHTML = '<small>Trạng thái hệ thống</small><strong style="font-size:20px;color:var(--amber)">Minh họa</strong><em>Chưa chạy trọng số thật</em>';
      runBtn.textContent = 'Chạy minh họa kết quả →';
      runBtn.disabled = !currentUrl;
      runInfo.textContent = '';
      return;
    }

    const ready = readyModels();
    noticeEl.className = 'notice real';
    noticeEl.innerHTML = '✓ &nbsp; <b>Chế độ Mô hình thật (Live Local Inference)</b> · Ảnh MRI được xử lý trực tiếp trên máy cục bộ và không lưu xuống đĩa. Chỉ phục vụ mục đích nghiên cứu học thuật, không thay thế chẩn đoán y khoa.';
    $('stat-models').innerHTML = '<small>Mô hình sẵn sàng</small><strong>' + ready.length + '/' + models.length +
      ' <span style="font-size:13px;font-weight:400">mô hình</span></strong><em>Đọc trực tiếp từ models/</em>';
    $('stat-status').innerHTML = '<small>Trạng thái hệ thống</small><strong style="font-size:20px;color:var(--teal)">' +
      (ready.length ? 'Live Inference' : 'Chờ checkpoint') + '</strong><em>Hỗ trợ Grad-CAM XAI</em>';
    runBtn.textContent = 'Chạy dự đoán & Grad-CAM →';
    runBtn.disabled = !currentBlob || !modelEl.value;
    const missing = models.filter(m => !m.ready).map(m => m.name + ': ' + m.error);
    runInfo.textContent = ready.length
      ? [ready.length + ' mô hình PyTorch sẵn sàng.', ...missing].join(' · ')
      : 'Chưa có file model.pth trong models/. Đặt checkpoint vào models/<tên>/model.pth để kích hoạt.';
  }

  /* Image Loading & Side-by-side 224x224 Preview */
  function resetResultPanel() {
    ++scanTicket;
    lastPrediction = null;
    lastExplain = null;
    xaiVisible = false;
    resultEl.hidden = true;
    emptyEl.hidden = false;
  }

  function updateCompareBar() {
    const thumb = $('compare-thumb');
    if (currentUrl) {
      thumb.src = currentUrl;
      thumb.hidden = false;
      $('compare-img-name').textContent = currentName + (currentDims ? ' (' + currentDims + ')' : '');
      $('compare-img-hint').textContent = 'Nhấn "Chạy so sánh tất cả mô hình" để đối chiếu kết quả và biểu đồ xác suất 4 lớp.';
    } else {
      thumb.hidden = true;
      $('compare-img-name').textContent = 'Chưa chọn ảnh MRI';
      $('compare-img-hint').textContent = 'Chọn ảnh MRI từ máy hoặc bấm nhanh một ảnh mẫu BRISC 2025 bên phải.';
    }
  }

  async function refreshPreprocessedPreview() {
    const ticket = ++previewTicket;
    if (!currentUrl) return;
    $('resized-meta').textContent = 'Đang tiền xử lý 224 × 224…';
    try {
      if (!isReal() || !currentBlob || !modelEl.value) {
        const canvas = document.createElement('canvas');
        canvas.width = canvas.height = 224;
        await previewEl.decode();
        if (ticket !== previewTicket) return;
        canvas.getContext('2d').drawImage(previewEl, 0, 0, 224, 224);
        resizedImgEl.src = canvas.toDataURL('image/png');
        $('resized-meta').textContent = 'Sau tiền xử lý · 224 × 224 RGB';
        return;
      }
      const res = await fetch('/api/preview/' + encodeURIComponent(modelEl.value), { method: 'POST', body: currentBlob });
      if (!res.ok) throw new Error('Không thể tiền xử lý ảnh.');
      const blob = await res.blob();
      if (ticket !== previewTicket) return;
      const old = resizedImgEl.dataset.blobUrl;
      if (old) URL.revokeObjectURL(old);
      const nextUrl = URL.createObjectURL(blob);
      resizedImgEl.dataset.blobUrl = nextUrl;
      resizedImgEl.src = nextUrl;
      $('resized-meta').textContent = 'Sau tiền xử lý (Backend) · 224 × 224 RGB';
    } catch {
      if (ticket === previewTicket) $('resized-meta').textContent = '224 × 224 RGB';
    }
  }

  function setLoadedImage(blob, name) {
    errEl.textContent = '';
    const nextUrl = URL.createObjectURL(blob);
    const probe = new Image();
    probe.onload = () => {
      if (currentUrl && !sessionHistory.some(h => h.url === currentUrl)) URL.revokeObjectURL(currentUrl);
      currentBlob = blob;
      currentUrl = nextUrl;
      currentName = name;
      currentDims = probe.naturalWidth + ' × ' + probe.naturalHeight + ' px';
      previewEl.src = nextUrl;
      $('orig-meta').textContent = 'Ảnh gốc · ' + currentDims;
      $('placeholder').hidden = true;
      $('preview-pair').hidden = false;
      resetResultPanel();
      updateCompareBar();
      syncControls();
      refreshPreprocessedPreview();
      $('compare-output').innerHTML = '';
      $('compare-consensus').innerHTML = '';
      $('compare-chart').innerHTML = '';
    };
    probe.onerror = () => {
      URL.revokeObjectURL(nextUrl);
      errEl.textContent = 'Không thể đọc ảnh. Vui lòng chọn tệp JPG hoặc PNG hợp lệ.';
    };
    probe.src = nextUrl;
  }

  function handleFile(file) {
    if (!file) return;
    if (!['image/png', 'image/jpeg'].includes(file.type)) {
      errEl.textContent = 'Chỉ hỗ trợ định dạng ảnh JPG hoặc PNG.';
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      errEl.textContent = 'Ảnh vượt quá giới hạn tối đa 10 MB.';
      return;
    }
    setLoadedImage(file, file.name);
  }

  async function loadPresetSample(sampleItem) {
    errEl.textContent = '';
    try {
      const res = await fetch('/api/samples/' + encodeURIComponent(sampleItem.id));
      if (!res.ok) throw new Error('Không tải được ảnh mẫu.');
      const blob = await res.blob();
      setLoadedImage(blob, sampleItem.title);
    } catch (e) {
      errEl.textContent = e.message;
    }
  }

  function clearImage() {
    if (currentUrl && !sessionHistory.some(h => h.url === currentUrl)) URL.revokeObjectURL(currentUrl);
    currentBlob = null;
    currentUrl = null;
    currentName = '';
    currentDims = '';
    $('file').value = '';
    $('preview-pair').hidden = true;
    $('placeholder').hidden = false;
    errEl.textContent = '';
    resetResultPanel();
    updateCompareBar();
    syncControls();
  }

  /* Session History Strip (in-memory only) */
  function pushHistory(prediction) {
    if (!currentUrl || !currentBlob) return;
    const top = prediction.ranked[0];
    const existingIdx = sessionHistory.findIndex(h => h.name === currentName && h.model === prediction.model);
    if (existingIdx >= 0) sessionHistory.splice(existingIdx, 1);
    sessionHistory.unshift({
      name: currentName,
      dims: currentDims,
      url: currentUrl,
      blob: currentBlob,
      model: prediction.model,
      label: top.label,
      prob: top.probability,
    });
    if (sessionHistory.length > 6) sessionHistory.pop();
    renderHistory();
  }

  function renderHistory() {
    const card = $('history-card');
    const strip = $('history-strip');
    if (!sessionHistory.length) { card.hidden = true; return; }
    card.hidden = false;
    strip.innerHTML = sessionHistory.map((h, i) =>
      '<button type="button" class="history-item" data-hidx="' + i + '">' +
        '<img src="' + h.url + '" alt="' + esc(h.name) + '">' +
        '<div><strong>' + esc(h.label) + ' · ' + pct1(h.prob) + '</strong>' +
        '<small>' + esc(h.model) + '</small>' +
        '<small title="' + esc(h.name) + '">' + esc(h.name) + '</small></div>' +
      '</button>'
    ).join('');
    strip.querySelectorAll('.history-item').forEach(btn => {
      btn.onclick = () => {
        const item = sessionHistory[Number(btn.dataset.hidx)];
        if (item) setLoadedImage(item.blob, item.name);
      };
    });
  }

  /* Prediction + Interactive Grad-CAM XAI */
  function renderPredictionCard(d, explainData = null) {
    const top = d.ranked[0];
    const meta = LABEL_META[top.label] || { vi: '', severity: 'tumor', note: '' };
    const diagClass = meta.severity === 'normal' ? 'diagnosis normal' : 'diagnosis tumor';
    const isDemo = d.mode !== 'real';

    const xaiHtml = !isDemo ? (
      '<div class="xai-panel">' +
        '<div class="xai-head">' +
          '<div><b>Bản đồ giải thích AI (Grad-CAM Heatmap)</b>' +
          '<div class="subtle" id="xai-method">' + (explainData ? esc(explainData.method) + ' · ' + fmtMs(explainData.explain_ms) : 'Hiển thị vùng giải phẫu ảnh hưởng lớn nhất tới quyết định của mô hình') + '</div></div>' +
          '<button type="button" class="btn ' + (xaiVisible ? '' : 'primary') + '" id="xai-toggle">' +
            (xaiVisible ? 'Ẩn Grad-CAM' : 'Bật Grad-CAM Heatmap') +
          '</button>' +
        '</div>' +
        '<div id="xai-body" ' + (xaiVisible && explainData ? '' : 'hidden') + '>' +
          (explainData ? (
            '<div class="xai-stage">' +
              '<div class="xai-canvas">' +
                '<img src="' + explainData.preview_data_url + '" alt="MRI 224x224">' +
                '<img id="xai-heat-layer" src="' + explainData.heatmap_data_url + '" alt="Grad-CAM Heatmap" style="opacity:' + (xaiOpacity / 100) + '">' +
              '</div>' +
              '<div class="xai-controls">' +
                '<label for="xai-opacity">Độ mờ lớp nhiệt (Opacity): <span id="xai-opacity-val">' + xaiOpacity + '%</span></label>' +
                '<input id="xai-opacity" type="range" min="0" max="100" value="' + xaiOpacity + '">' +
                '<div class="colorbar"></div>' +
                '<div class="colorbar-labels"><span>Ít ảnh hưởng</span><span>Trung bình</span><span>Tập trung cao</span></div>' +
                '<p class="subtle" style="margin-top:10px">Mục tiêu giải thích: <b>' + esc(explainData.target_label) + '</b>. Vùng màu đỏ/vàng thể hiện khu vực mô hình chú ý mạnh nhất.</p>' +
                '<button type="button" class="btn" id="xai-download" style="margin-top:8px">↓ Tải ảnh Overlay PNG</button>' +
              '</div>' +
            '</div>'
          ) : '') +
        '</div>' +
        '<div id="xai-status" class="subtle" style="margin-top:6px"></div>' +
      '</div>'
    ) : '';

    resultEl.innerHTML =
      '<div class="resultlabel">' + (isDemo ? 'KẾT QUẢ GIẢ LẬP · ' : 'DỰ ĐOÁN MÔ HÌNH THẬT · ') + esc(d.model) + '</div>' +
      '<div class="' + diagClass + '">' +
        '<div><small>Nhãn dự đoán Top-1</small><strong>' + esc(top.label) + '</strong>' +
        '<span class="vi-sub">' + esc(meta.vi) + '</span></div>' +
        '<div class="score">' + pct(top.probability) + '</div>' +
      '</div>' +
      '<div class="meta-row">' +
        confidenceBadge(top.probability) +
        (d.inference_ms != null ? '<span class="pill">Suy luận: ' + esc(d.inference_ms) + ' ms</span>' : '') +
        '<span class="pill">' + esc(currentName || 'Ảnh MRI') + '</span>' +
      '</div>' +
      '<p class="subtle" style="margin-bottom:14px">' + esc(meta.note) + '</p>' +
      '<h3>Phân bố xác suất 4 lớp (Top-3 ở 3 hàng đầu)</h3>' +
      d.ranked.map((r, i) => {
        const rm = LABEL_META[r.label];
        return '<div class="rank"><div class="rankline">' +
          '<span><b>#' + (i + 1) + '</b> ' + esc(r.label) + (rm ? ' <span class="subtle">(' + esc(rm.vi) + ')</span>' : '') + '</span>' +
          '<b>' + pct(r.probability) + '</b></div>' +
          '<div class="track"><div class="bar ' + (i === 0 ? 'top' : '') + '" style="width:' + (r.probability * 100).toFixed(2) + '%;opacity:' + (1 - i * 0.18) + '"></div></div></div>';
      }).join('') +
      xaiHtml +
      '<div class="actions-row">' +
        '<button type="button" class="btn" id="download-json">↓ Tải kết quả JSON</button>' +
        '<button type="button" class="btn" id="print-sheet">🖨 In / Lưu phiếu PDF</button>' +
      '</div>' +
      '<p class="subtle" style="margin-top:10px">Kết quả chỉ phục vụ nghiên cứu học thuật, không sử dụng để chẩn đoán lâm sàng.</p>';

    emptyEl.hidden = true;
    resultEl.hidden = false;

    $('download-json').onclick = () => {
      const payload = { image: currentName, dimensions: currentDims, ...d };
      const u = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' }));
      const a = document.createElement('a');
      a.href = u;
      a.download = 'neuroscan_' + (modelEl.value || 'result') + '.json';
      a.click();
      setTimeout(() => URL.revokeObjectURL(u), 1000);
    };

    $('print-sheet').onclick = () => window.print();

    const toggleBtn = $('xai-toggle');
    if (toggleBtn) {
      toggleBtn.onclick = async () => {
        if (lastExplain) {
          xaiVisible = !xaiVisible;
          renderPredictionCard(lastPrediction, lastExplain);
          return;
        }
        await computeGradCam();
      };
    }

    const slider = $('xai-opacity');
    if (slider) {
      slider.oninput = () => {
        xaiOpacity = Number(slider.value);
        $('xai-opacity-val').textContent = xaiOpacity + '%';
        const layer = $('xai-heat-layer');
        if (layer) layer.style.opacity = String(xaiOpacity / 100);
      };
    }

    const dlOverlay = $('xai-download');
    if (dlOverlay && explainData) {
      dlOverlay.onclick = () => {
        const a = document.createElement('a');
        a.href = explainData.overlay_data_url;
        a.download = 'gradcam_' + (modelEl.value || 'model') + '.png';
        a.click();
      };
    }
  }

  async function computeGradCam() {
    if (!isReal() || !currentBlob || !modelEl.value) return;
    const ticket = scanTicket;
    const status = $('xai-status');
    const toggleBtn = $('xai-toggle');
    if (toggleBtn) toggleBtn.disabled = true;
    if (status) status.textContent = 'Đang tính bản đồ chú ý Grad-CAM…';
    try {
      const ex = await apiJson('/api/explain/' + encodeURIComponent(modelEl.value), {
        method: 'POST',
        body: currentBlob,
      });
      if (ticket !== scanTicket || !isReal()) return;
      lastExplain = ex;
      xaiVisible = true;
      renderPredictionCard(lastPrediction, lastExplain);
    } catch (e) {
      if (ticket === scanTicket && status) status.textContent = 'Lỗi Grad-CAM: ' + e.message;
      if (toggleBtn) toggleBtn.disabled = false;
    }
  }

  async function runPrediction() {
    if (!currentUrl) return;
    if (!isReal()) {
      const m = modelEl.value;
      const arr = DEMO_PREDICTIONS[m] || DEMO_PREDICTIONS['ResNet50'];
      const d = {
        mode: 'demo',
        model: m,
        inference_ms: 9.4,
        ranked: DEMO_NAMES.map((l, i) => ({ label: l, probability: arr[i] / 100 })),
      };
      lastPrediction = d;
      renderPredictionCard(d);
      return;
    }
    if (!currentBlob || !modelEl.value) return;
    const ticket = ++scanTicket;
    const id = modelEl.value;
    lastPrediction = null;
    lastExplain = null;
    xaiVisible = false;
    errEl.textContent = '';
    runBtn.disabled = true;
    runBtn.innerHTML = '<span class="spinner"></span> Đang suy luận &amp; tính Grad-CAM…';
    try {
      const d = await apiJson('/api/predict/' + encodeURIComponent(id), { method: 'POST', body: currentBlob });
      if (ticket !== scanTicket || !isReal() || modelEl.value !== id) return;
      lastPrediction = d;
      pushHistory(d);
      renderPredictionCard(d);
      // Automatically compute Grad-CAM immediately so XAI heatmap is ready on first click
      await computeGradCam();
    } catch (e) {
      if (ticket === scanTicket) errEl.textContent = e.message;
    } finally {
      if (ticket === scanTicket) {
        runBtn.textContent = 'Chạy dự đoán & Grad-CAM →';
        syncControls();
      }
    }
  }

  /* Pure SVG Charts (Zero CDN dependencies) */
  function svgGroupedBarChart(categories, series, opts = {}) {
    const W = 620, H = opts.height || 265;
    const pad = { top: 34, right: 18, bottom: 44, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const minY = opts.minY ?? 0;
    const maxY = opts.maxY ?? 100;
    const yScale = v => pad.top + plotH - ((Math.max(minY, Math.min(maxY, v)) - minY) / (maxY - minY)) * plotH;

    const ticks = opts.ticks || [0, 25, 50, 75, 100];
    let out = '<svg class="svg-chart" viewBox="0 0 ' + W + ' ' + H + '" role="img">';
    // Legend
    const legStep = Math.min(185, plotW / Math.max(1, series.length));
    series.forEach((s, i) => {
      const lx = pad.left + i * legStep;
      out += '<rect x="' + lx + '" y="8" width="11" height="11" rx="2.5" fill="' + s.color + '"/>';
      out += '<text x="' + (lx + 16) + '" y="17.5" font-size="11" fill="#355160" font-weight="600">' + esc(s.name) + '</text>';
    });
    // Horizontal grid
    ticks.forEach(t => {
      const y = yScale(t);
      out += '<line x1="' + pad.left + '" y1="' + y + '" x2="' + (W - pad.right) + '" y2="' + y + '" stroke="#e6eef0" stroke-dasharray="3 3"/>';
      out += '<text x="' + (pad.left - 8) + '" y="' + (y + 3.5) + '" font-size="10.5" fill="#647782" text-anchor="end">' + t + '%</text>';
    });
    // Bars
    const groupW = plotW / categories.length;
    const barGap = 5;
    const barW = Math.min(34, (groupW * 0.72 - barGap * (series.length - 1)) / series.length);
    const totalBarsW = barW * series.length + barGap * (series.length - 1);

    categories.forEach((cat, ci) => {
      const gx = pad.left + ci * groupW + (groupW - totalBarsW) / 2;
      series.forEach((s, si) => {
        const val = s.values[ci];
        if (val == null) return;
        const x = gx + si * (barW + barGap);
        const y = yScale(val);
        const bh = Math.max(2, yScale(minY) - y);
        out += '<rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + barW.toFixed(1) + '" height="' + bh.toFixed(1) + '" rx="3.5" fill="' + s.color + '"><title>' + esc(s.name + ' · ' + cat + ': ' + num(val, 2) + '%') + '</title></rect>';
        if (val > minY + 1) {
          out += '<text x="' + (x + barW / 2).toFixed(1) + '" y="' + (y - 4).toFixed(1) + '" font-size="9.5" font-weight="700" fill="#102e42" text-anchor="middle">' + num(val, opts.decimals ?? 1) + '</text>';
        }
      });
      out += '<text x="' + (pad.left + ci * groupW + groupW / 2).toFixed(1) + '" y="' + (H - 16) + '" font-size="11.5" font-weight="600" fill="#102e42" text-anchor="middle">' + esc(cat) + '</text>';
    });
    out += '<line x1="' + pad.left + '" y1="' + yScale(minY) + '" x2="' + (W - pad.right) + '" y2="' + yScale(minY) + '" stroke="#c7d6dc"/>';
    out += '</svg>';
    return out;
  }

  function svgLearningCurves(histories) {
    const W = 620, H = 265;
    const pad = { top: 34, right: 18, bottom: 40, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const maxEp = 25, minY = 84, maxY = 100.5;
    const xScale = ep => pad.left + ((ep - 1) / (maxEp - 1)) * plotW;
    const yScale = v => pad.top + plotH - ((v - minY) / (maxY - minY)) * plotH;

    const specs = [
      { key: 'swin', color: '#2b5c8f', label: 'Swin-Tiny (best 13)' },
      { key: 'efficientnet_b0', color: '#0e9f6e', label: 'EfficientNetB0 (best 20)' },
      { key: 'resnet50', color: '#d95f02', label: 'ResNet50 (best 9)' },
    ];
    let out = '<svg class="svg-chart" viewBox="0 0 ' + W + ' ' + H + '" role="img">';
    specs.forEach((s, i) => {
      const lx = pad.left + i * 185;
      out += '<line x1="' + lx + '" y1="14" x2="' + (lx + 18) + '" y2="14" stroke="' + s.color + '" stroke-width="2.5"/>';
      out += '<circle cx="' + (lx + 9) + '" cy="14" r="3" fill="' + s.color + '"/>';
      out += '<text x="' + (lx + 23) + '" y="17.5" font-size="10.5" fill="#355160" font-weight="600">' + s.label + '</text>';
    });
    [85, 90, 95, 100].forEach(t => {
      const y = yScale(t);
      out += '<line x1="' + pad.left + '" y1="' + y + '" x2="' + (W - pad.right) + '" y2="' + y + '" stroke="#e6eef0" stroke-dasharray="3 3"/>';
      out += '<text x="' + (pad.left - 8) + '" y="' + (y + 3.5) + '" font-size="10.5" fill="#647782" text-anchor="end">' + t + '%</text>';
    });
    [1, 5, 10, 15, 20, 25].forEach(ep => {
      const x = xScale(ep);
      out += '<text x="' + x.toFixed(1) + '" y="' + (H - 14) + '" font-size="10.5" fill="#647782" text-anchor="middle">Ep ' + ep + '</text>';
    });
    // Unfreeze vertical line at epoch 3.5
    const ux = xScale(3.5);
    out += '<line x1="' + ux.toFixed(1) + '" y1="' + pad.top + '" x2="' + ux.toFixed(1) + '" y2="' + (H - pad.bottom) + '" stroke="#94a3b8" stroke-dasharray="4 3" stroke-width="1.5"/>';
    out += '<text x="' + (ux + 5).toFixed(1) + '" y="' + (H - pad.bottom - 6) + '" font-size="10" fill="#647782">Mở băng (Ep 4)</text>';

    specs.forEach(s => {
      const h = histories[s.key];
      if (!h || !h.epochs.length) return;
      const pts = h.epochs.map(e => xScale(e.epoch).toFixed(1) + ',' + yScale(e.val_macro_f1 * 100).toFixed(1)).join(' ');
      out += '<polyline fill="none" stroke="' + s.color + '" stroke-width="2.2" points="' + pts + '"/>';
      h.epochs.forEach(e => {
        const cx = xScale(e.epoch).toFixed(1), cy = yScale(e.val_macro_f1 * 100).toFixed(1);
        const isBest = e.epoch === h.best_epoch;
        out += '<circle cx="' + cx + '" cy="' + cy + '" r="' + (isBest ? 4.5 : 2.5) + '" fill="' + s.color + '" stroke="#ffffff" stroke-width="' + (isBest ? 1.5 : 0.7) + '"><title>' + esc(h.model + ' · Epoch ' + e.epoch + ': Val F1 ' + num(e.val_macro_f1 * 100, 2) + '%') + '</title></circle>';
      });
    });
    out += '</svg>';
    return out;
  }

  /* Tab 2: Multi-Model Comparison */
  async function runCompare() {
    const outEl = $('compare-output');
    const consEl = $('compare-consensus');
    const chartEl = $('compare-chart');
    consEl.innerHTML = '';
    chartEl.innerHTML = '';

    if (!isReal()) {
      const rows = Object.entries(DEMO_PREDICTIONS).map(([m, vals]) => ({
        model: m,
        inference_ms: 9.5,
        ranked: DEMO_NAMES.map((l, i) => ({ label: l, probability: vals[i] / 100 })),
      }));
      renderCompareResults(rows);
      return;
    }

    if (!currentBlob || !readyModels().length) {
      outEl.innerHTML = '<p class="error">Vui lòng chọn một ảnh MRI JPG/PNG (hoặc bấm nút ảnh mẫu) và đảm bảo có ít nhất 1 mô hình sẵn sàng.</p>';
      return;
    }

    const btn = $('compare-run');
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Đang chạy đối chiếu…';
    outEl.textContent = 'Đang chạy suy luận đồng thời trên các mô hình…';
    try {
      const { results } = await apiJson('/api/compare', { method: 'POST', body: currentBlob });
      renderCompareResults(results);
    } catch (e) {
      outEl.innerHTML = '<p class="error">' + esc(e.message) + '</p>';
    } finally {
      btn.disabled = false;
      btn.textContent = 'Chạy so sánh tất cả mô hình';
    }
  }

  function renderCompareResults(results) {
    const okRows = results.filter(r => !r.error && Array.isArray(r.ranked));
    const uniqueTop1 = [...new Set(okRows.map(r => r.ranked[0].label))];
    if (okRows.length >= 2) {
      if (uniqueTop1.length === 1) {
        const lbl = uniqueTop1[0];
        const m = LABEL_META[lbl];
        $('compare-consensus').innerHTML = '<div class="consensus agree">✓ Các mô hình sẵn sàng ĐỒNG THUẬN dự đoán: <b>' + esc(lbl) + (m ? ' (' + esc(m.vi) + ')' : '') + '</b></div>';
      } else {
        $('compare-consensus').innerHTML = '<div class="consensus disagree">⚠ Các mô hình cho nhãn Top-1 KHÁC NHAU (' +
          okRows.map(r => esc(r.model + ': ' + r.ranked[0].label + ' ' + pct1(r.ranked[0].probability))).join(' · ') +
          ') — Đây là ca biên khó, nên kiểm tra thêm Grad-CAM ở Tab 1!</div>';
      }
    }

    $('compare-output').innerHTML =
      '<table><thead><tr><th>Mô hình</th><th>Top-1 dự đoán</th><th>Độ tin cậy</th><th>Top-2</th><th>Thời gian (CPU)</th><th>Trạng thái</th></tr></thead><tbody>' +
      results.map(d => {
        if (d.error) {
          return '<tr><td><b>' + esc(d.model) + '</b></td><td>—</td><td>—</td><td>—</td><td>—</td><td><span class="pill warn">' + esc(d.error) + '</span></td></tr>';
        }
        const t1 = d.ranked[0], t2 = d.ranked[1];
        const meta = LABEL_META[t1.label];
        return '<tr><td><b>' + esc(d.model) + '</b></td>' +
          '<td><b>' + esc(t1.label) + '</b>' + (meta ? ' <span class="subtle">(' + esc(meta.vi) + ')</span>' : '') + '</td>' +
          '<td><b>' + pct(t1.probability) + '</b></td>' +
          '<td>' + esc(t2.label) + ' (' + pct1(t2.probability) + ')</td>' +
          '<td>' + esc(d.inference_ms) + ' ms</td>' +
          '<td><span class="pill ok">Thành công</span></td></tr>';
      }).join('') + '</tbody></table>';

    if (okRows.length) {
      const colors = ['#d95f02', '#0e9f6e', '#2b5c8f'];
      const classes = ['Glioma', 'Meningioma', 'Pituitary Tumor', 'No Tumor'];
      const series = okRows.map((r, i) => ({
        name: r.model,
        color: colors[i % colors.length],
        values: classes.map(c => {
          const found = r.ranked.find(x => x.label === c);
          return found ? found.probability * 100 : 0;
        }),
      }));
      $('compare-chart').innerHTML = '<h3>Biểu đồ so sánh phân bố xác suất 4 lớp</h3>' + svgGroupedBarChart(classes, series, { minY: 0, maxY: 100, decimals: 1 });
    }
  }

  /* Tab 3: Evaluation, Benchmarks & Learning Curves */
  function renderBenchmarks(b) {
    if (!b) return;
    // Chart 1: Pretrained vs From Scratch
    const cats = ['ResNet50', 'EfficientNetB0', 'Swin Transformer'];
    const pAcc = cats.map(c => {
      const r = b.pretrained.find(x => x.model === c);
      return r ? r.accuracy * 100 : null;
    });
    const sAcc = cats.map(c => {
      const r = b.from_scratch.find(x => x.model === c);
      return r ? r.accuracy * 100 : null;
    });
    $('chart-scratch').innerHTML = svgGroupedBarChart(
      ['ResNet50', 'EfficientNetB0', 'Swin-Tiny'],
      [
        { name: 'Pretrained ImageNet (30 ep)', color: '#2b5c8f', values: pAcc },
        { name: 'From Scratch (60 ep)', color: '#94a3b8', values: sAcc },
      ],
      { minY: 60, maxY: 102, ticks: [60, 70, 80, 90, 100], decimals: 2 }
    );

    // Chart 2: Learning Curves
    $('chart-learning').innerHTML = svgLearningCurves(b.histories || {});

    // Full comparison table (Pretrained + From Scratch)
    const allRows = [...b.pretrained, ...b.from_scratch];
    $('metrics-overview').innerHTML =
      '<table><thead><tr><th>Chế độ</th><th>Mô hình</th><th>Best / Tổng Ep</th><th>Accuracy</th><th>Precision M.</th><th>Recall M.</th><th>Macro F1</th><th>Tham số</th><th>Train (T4)</th><th>Lat. B=1 (T4)</th></tr></thead><tbody>' +
      allRows.map(r => {
        const isPre = r.mode === 'pretrained';
        return '<tr>' +
          '<td><span class="pill ' + (isPre ? 'ok' : '') + '">' + (isPre ? 'Pretrained' : 'From Scratch') + '</span></td>' +
          '<td><b>' + esc(r.model) + '</b></td>' +
          '<td>' + esc((r.best_epoch ?? '—') + ' / ' + (r.epochs_run ?? '—')) + '</td>' +
          '<td><b>' + pct(r.accuracy) + '</b></td>' +
          '<td>' + pct(r.precision_macro) + '</td>' +
          '<td>' + pct(r.recall_macro) + '</td>' +
          '<td><b>' + pct(r.f1_macro) + '</b></td>' +
          '<td>' + esc(num(r.num_params_million, 2) + 'M') + '</td>' +
          '<td>' + esc(fmtMin(r.train_time_sec)) + '</td>' +
          '<td>' + esc(fmtMs(r.inference_ms_single)) + '</td>' +
        '</tr>';
      }).join('') + '</tbody></table>';

    // Tab 4 Dataset split table
    if (b.dataset && Array.isArray(b.dataset.classes)) {
      const ds = b.dataset;
      $('dataset-split-table').innerHTML =
        '<table><thead><tr><th>Lớp tổn thương</th><th>Ảnh gốc</th><th>Trùng đã loại</th><th>Train (70,6%)</th><th>Val (12,5%)</th><th>Test (16,9%)</th><th>Class Weight (Train)</th></tr></thead><tbody>' +
        ds.classes.map(c =>
          '<tr><td><b>' + esc(c.label) + '</b></td><td>' + num(c.raw, 0) + '</td><td>' + c.dup + '</td><td>' + num(c.train, 0) + '</td><td>' + c.val + '</td><td>' + c.test + '</td><td>' + num(c.weight, 4) + '</td></tr>'
        ).join('') +
        '<tr style="background:#f5f9fa;font-weight:700"><td>Tổng cộng</td><td>' + num(ds.raw_total, 0) + '</td><td>' + ds.duplicates_removed + '</td><td>' + num(ds.splits.train, 0) + '</td><td>' + ds.splits.val + '</td><td>' + ds.splits.test + '</td><td>IR = ' + num(ds.imbalance_ratio_train, 3) + '</td></tr>' +
        '</tbody></table>';
    }
  }

  async function renderModelDetail(modelId) {
    const ticket = ++evalTicket;
    const target = $('metrics-output');
    if (!modelId) { target.textContent = 'Chưa có mô hình để hiển thị.'; return; }
    target.textContent = 'Đang tải chi tiết đánh giá…';
    try {
      const d = await apiJson('/api/metrics/' + encodeURIComponent(modelId));
      if (ticket !== evalTicket) return;
      const eff = d.efficiency || {};
      const scoresHtml = '<div class="stats" style="margin:12px 0 16px">' +
        Object.entries(d.scores).map(([k, v]) =>
          '<div class="stat"><small>' + esc(k) + '</small><strong style="color:var(--teal)">' + pct(v) + '</strong><em>' + esc(d.test_set_id) + '</em></div>'
        ).join('') + '</div>';

      const effHtml = Object.keys(eff).length ? (
        '<div class="meta-row" style="margin-bottom:14px">' +
          '<span class="pill">Train: ' + esc(fmtMin(eff.train_time_sec)) + '</span>' +
          '<span class="pill">Latency B=1 (T4): ' + esc(fmtMs(eff.inference_ms_per_image_single)) + '</span>' +
          '<span class="pill">Tham số: ' + esc(num(eff.num_params_million, 2) + 'M') + '</span>' +
          '<span class="pill">Best / Tổng epoch: ' + esc((eff.best_epoch ?? '—') + ' / ' + (eff.epochs_run ?? '—')) + '</span>' +
        '</div>'
      ) : '';

      const perClassHtml = Array.isArray(d.per_class) ? (
        '<div><h3>Chỉ số theo từng lớp</h3><div class="tablewrap"><table><thead><tr><th>Lớp</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Số ảnh</th></tr></thead><tbody>' +
        d.per_class.map(c => '<tr><td><b>' + esc(c.label) + '</b></td><td>' + pct(c.precision) + '</td><td>' + pct(c.recall) + '</td><td><b>' + pct(c.f1) + '</b></td><td>' + c.support + '</td></tr>').join('') +
        '</tbody></table></div></div>'
      ) : '';

      const cmHtml =
        '<div><h3>Confusion Matrix Heatmap (' + d.samples + ' ảnh Test)</h3>' +
        '<p class="subtle">Hàng: nhãn thực · Cột: nhãn dự đoán · Số lượng &amp; % theo hàng</p>' +
        '<div class="tablewrap"><table><thead><tr><th>Thực \\ Dự đoán</th>' +
        d.labels.map(l => '<th>' + esc(l) + '</th>').join('') + '</tr></thead><tbody>' +
        d.confusion_matrix.map((row, i) => {
          const sum = row.reduce((a, b) => a + b, 0) || 1;
          return '<tr><th>' + esc(d.labels[i]) + '</th>' + row.map((n, j) => {
            const r = n / sum;
            const bg = i === j
              ? 'rgba(8,127,131,' + (0.18 + r * 0.74).toFixed(2) + ')'
              : (n > 0 ? 'rgba(196,91,63,' + (0.10 + r * 0.58).toFixed(2) + ')' : '#fafcfd');
            const fg = i === j && r > 0.55 ? '#ffffff' : '#102e42';
            return '<td style="background:' + bg + ';color:' + fg + ';font-weight:' + (i === j ? '700' : '500') + '">' +
              n + ' <span style="font-size:10.5px;opacity:.85">(' + pct1(r) + ')</span></td>';
          }).join('') + '</tr>';
        }).join('') + '</tbody></table></div></div>';

      target.innerHTML = scoresHtml + effHtml + '<div class="grid-2">' + cmHtml + perClassHtml + '</div>';
    } catch (e) {
      if (ticket === evalTicket) target.innerHTML = '<p class="error">' + esc(e.message) + '</p>';
    }
  }

  /* Preset Sample Buttons */
  function renderPresets() {
    const html = samples.map((s, idx) =>
      '<button type="button" class="preset-btn ' + (s.id.includes('00487') ? 'hard' : '') + '" data-sidx="' + idx + '" title="' + esc(s.subtitle) + '">' +
        esc(s.title) +
      '</button>'
    ).join('');
    $('preset-list').innerHTML = html;
    $('compare-presets').innerHTML = html;
    document.querySelectorAll('.preset-btn').forEach(btn => {
      btn.onclick = () => loadPresetSample(samples[Number(btn.dataset.sidx)]);
    });
  }

  /* Event Bindings */
  $('choose').onclick = () => $('file').click();
  $('compare-choose').onclick = () => $('file').click();
  $('file').onchange = e => handleFile(e.target.files[0]);
  $('reset').onclick = clearImage;
  $('reset-demo').onclick = clearImage;
  $('drop').ondragover = e => { e.preventDefault(); $('drop').classList.add('over'); };
  $('drop').ondragleave = () => $('drop').classList.remove('over');
  $('drop').ondrop = e => { e.preventDefault(); $('drop').classList.remove('over'); handleFile(e.dataTransfer.files[0]); };

  $('sample').onclick = () => {
    const c = document.createElement('canvas');
    c.width = c.height = 420;
    const x = c.getContext('2d');
    x.fillStyle = '#101a22'; x.fillRect(0, 0, 420, 420);
    x.fillStyle = '#243e4d'; x.beginPath(); x.ellipse(210, 195, 110, 143, 0, 0, Math.PI * 2); x.fill();
    x.strokeStyle = '#77939a'; x.lineWidth = 2;
    for (let i = 0; i < 8; i++) { x.beginPath(); x.ellipse(210, 190, 30 + i * 10, 48 + i * 12, 0, 0, Math.PI * 2); x.stroke(); }
    x.fillStyle = '#101a22'; x.fillRect(206, 55, 8, 280);
    x.fillStyle = '#c2e6df'; x.font = '14px Arial'; x.textAlign = 'center';
    x.fillText('HÌNH MÔ PHỎNG • KHÔNG PHẢI ẢNH MRI', 210, 385);
    c.toBlob(blob => { if (blob) setLoadedImage(blob, 'Hinh_mo_phong.png'); }, 'image/png');
  };

  runBtn.onclick = runPrediction;
  $('compare-run').onclick = runCompare;
  modelEl.onchange = () => { resetResultPanel(); syncControls(); refreshPreprocessedPreview(); };
  $('metrics-model').onchange = e => renderModelDetail(e.target.value);

  modeEl.onchange = () => {
    resetResultPanel();
    if (!isReal()) {
      modelEl.innerHTML = Object.keys(DEMO_PREDICTIONS).map(n => '<option value="' + esc(n) + '">' + esc(n) + '</option>').join('');
      modelEl.disabled = false;
    } else {
      const ready = readyModels();
      modelEl.innerHTML = ready.map(m => '<option value="' + esc(m.id) + '">' + esc(m.name) + '</option>').join('') ||
        '<option value="">Chưa có mô hình</option>';
      modelEl.disabled = !ready.length;
    }
    syncControls();
    refreshPreprocessedPreview();
  };

  /* Boot: Auto-detect live models, benchmarks, and demo presets immediately */
  async function init() {
    try {
      const [mData, sData, bData] = await Promise.all([
        apiJson('/api/models'),
        apiJson('/api/samples').catch(() => ({ samples: [] })),
        apiJson('/api/benchmarks').catch(() => null),
      ]);
      models = mData.models || [];
      samples = sData.samples || [];
      benchmarksData = bData;

      renderPresets();
      renderBenchmarks(benchmarksData);

      // Populate Evaluation model detail picker (all 3 models have metrics.json)
      const picker = $('metrics-model');
      picker.innerHTML = models.map(m => '<option value="' + esc(m.id) + '">' + esc(m.name) + '</option>').join('');
      if (models.length) {
        const swinIdx = models.findIndex(m => m.id === 'swin');
        picker.value = swinIdx >= 0 ? 'swin' : models[0].id;
        renderModelDetail(picker.value);
      }

      // Auto-select Real Mode whenever >= 1 real checkpoint is ready
      const ready = readyModels();
      if (ready.length > 0) {
        modeEl.value = 'real';
        modelEl.innerHTML = ready.map(m => '<option value="' + esc(m.id) + '">' + esc(m.name) + '</option>').join('');
        // Prefer Swin Transformer as default when available (best accuracy 97.56%)
        if (ready.some(m => m.id === 'swin')) modelEl.value = 'swin';
        modelEl.disabled = false;
      } else {
        modeEl.value = 'demo';
        modelEl.innerHTML = Object.keys(DEMO_PREDICTIONS).map(n => '<option value="' + esc(n) + '">' + esc(n) + '</option>').join('');
      }
      syncControls();
    } catch {
      modeEl.value = 'demo';
      syncControls();
    }
  }

  init();
})();

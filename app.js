// Các thuật toán phân ngưỡng chuyển thể trực tiếp từ THRESHOLDING.py

function toGrayscale(imageData) {
  const { data, width, height } = imageData;
  const gray = new Uint8ClampedArray(width * height);
  for (let i = 0, p = 0; i < data.length; i += 4, p += 1) {
    // Chuẩn luminance tương tự cv2.IMREAD_GRAYSCALE
    gray[p] = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
  }
  return gray;
}

function threshBinary(gray, thresh, maxval = 255) {
  const result = new Uint8ClampedArray(gray.length);
  for (let i = 0; i < gray.length; i += 1) {
    result[i] = gray[i] > thresh ? maxval : 0;
  }
  return result;
}

function threshBinaryInv(gray, thresh, maxval = 255) {
  const result = new Uint8ClampedArray(gray.length);
  for (let i = 0; i < gray.length; i += 1) {
    result[i] = gray[i] > thresh ? 0 : maxval;
  }
  return result;
}

function threshTrunc(gray, thresh) {
  const result = new Uint8ClampedArray(gray.length);
  for (let i = 0; i < gray.length; i += 1) {
    result[i] = gray[i] > thresh ? thresh : gray[i];
  }
  return result;
}

function threshToZero(gray, thresh) {
  const result = new Uint8ClampedArray(gray.length);
  for (let i = 0; i < gray.length; i += 1) {
    result[i] = gray[i] > thresh ? gray[i] : 0;
  }
  return result;
}

function threshToZeroInv(gray, thresh) {
  const result = new Uint8ClampedArray(gray.length);
  for (let i = 0; i < gray.length; i += 1) {
    result[i] = gray[i] > thresh ? 0 : gray[i];
  }
  return result;
}

function threshOtsu(gray, maxval = 255) {
  const hist = new Array(256).fill(0);
  for (let i = 0; i < gray.length; i += 1) {
    hist[gray[i]] += 1;
  }

  const totalPixels = gray.length;
  let totalSum = 0;
  for (let i = 0; i < 256; i += 1) {
    totalSum += i * hist[i];
  }

  let w0Count = 0;
  let sum0 = 0;
  let maxVar = -1.0;
  let bestThresh = 0;

  for (let t = 0; t < 256; t += 1) {
    w0Count += hist[t];
    if (w0Count === 0) continue;

    const w1Count = totalPixels - w0Count;
    if (w1Count === 0) break;

    sum0 += t * hist[t];
    const w0 = w0Count / totalPixels;
    const w1 = w1Count / totalPixels;
    const mu0 = sum0 / w0Count;
    const mu1 = (totalSum - sum0) / w1Count;

    const betweenVar = w0 * w1 * (mu0 - mu1) ** 2;
    if (betweenVar > maxVar) {
      maxVar = betweenVar;
      bestThresh = t;
    }
  }

  const result = threshBinary(gray, bestThresh, maxval);
  return { bestThresh, result };
}

function renderGrayToCanvas(canvas, gray, width, height) {
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(width, height);
  const data = imgData.data;

  for (let i = 0, p = 0; p < gray.length; p += 1, i += 4) {
    const v = gray[p];
    data[i] = v;
    data[i + 1] = v;
    data[i + 2] = v;
    data[i + 3] = 255;
  }

  ctx.putImageData(imgData, 0, 0);
}

function downloadCanvas(canvas, filename) {
  const link = document.createElement("a");
  link.download = filename;
  link.href = canvas.toDataURL("image/png");
  link.click();
}

const ALGO_DESCRIPTIONS = {
  all: "Hiển thị đồng thời toàn bộ 6 kết quả phân ngưỡng để so sánh trực quan.",
  binary: "Phân ngưỡng nhị phân (Binary): pixel > ngưỡng gán maxval, ngược lại 0.",
  binary_inv: "Phân ngưỡng nhị phân đảo (Binary Inverted): pixel > ngưỡng gán 0, ngược lại maxval.",
  trunc: "Phân ngưỡng cắt ngọn (Truncate): pixel > ngưỡng giữ ở mức ngưỡng, ngược lại giữ nguyên.",
  tozero: "Phân ngưỡng về 0 (To Zero): pixel > ngưỡng giữ nguyên, ngược lại gán 0.",
  tozero_inv: "Phân ngưỡng về 0 đảo (To Zero Inverted): pixel > ngưỡng gán 0, ngược lại giữ nguyên.",
  otsu: "Phân ngưỡng tự động Otsu: tự tìm ngưỡng tối ưu dựa trên phương sai giữa 2 lớp và áp dụng Binary."
};

const ALGO_TITLES = {
  binary: "1. Binary",
  binary_inv: "2. Binary Inverted",
  trunc: "3. Truncate",
  tozero: "4. To Zero",
  tozero_inv: "5. To Zero Inverted",
  otsu: "6. Otsu"
};

// Trạng thái ứng dụng
const state = {
  gray: null,
  width: 0,
  height: 0,
  baseName: "image"
};

// DOM elements
const fileInput = document.getElementById("fileInput");
const dropZone = document.getElementById("dropZone");
const btnSample = document.getElementById("btnSample");
const imageInfo = document.getElementById("imageInfo");
const fileNameEl = document.getElementById("fileName");
const imgDimensionsEl = document.getElementById("imgDimensions");

const algoSelect = document.getElementById("algoSelect");
const threshField = document.getElementById("threshField");
const maxvalField = document.getElementById("maxvalField");
const threshRange = document.getElementById("threshRange");
const maxvalRange = document.getElementById("maxvalRange");
const threshVal = document.getElementById("threshVal");
const maxvalVal = document.getElementById("maxvalVal");
const otsuResultBox = document.getElementById("otsuResultBox");
const otsuThreshVal = document.getElementById("otsuThreshVal");
const algoDesc = document.getElementById("algoDesc");

const emptyState = document.getElementById("emptyState");
const singleView = document.getElementById("singleView");
const allView = document.getElementById("allView");
const allGrid = document.getElementById("allGrid");

const canvasGray = document.getElementById("canvasGray");
const canvasSingleOutput = document.getElementById("canvasSingleOutput");
const singleOutputTitle = document.getElementById("singleOutputTitle");
const btnDownloadGray = document.getElementById("btnDownloadGray");
const btnDownloadSingle = document.getElementById("btnDownloadSingle");

function updateControlStates() {
  const algo = algoSelect.value;
  algoDesc.textContent = ALGO_DESCRIPTIONS[algo];

  // Otsu tự tìm ngưỡng nên vô hiệu hóa thanh thresh khi chỉ chọn Otsu
  const disableThresh = algo === "otsu";
  threshField.classList.toggle("disabled", disableThresh);

  // Truncate, To Zero, To Zero Inv không dùng maxval
  const usesMaxval = algo === "all" || algo === "binary" || algo === "binary_inv" || algo === "otsu";
  maxvalField.classList.toggle("disabled", !usesMaxval);
}

function processAndRender() {
  if (!state.gray) return;

  const algo = algoSelect.value;
  const thresh = Number(threshRange.value);
  const maxval = Number(maxvalRange.value);

  emptyState.classList.add("hidden");

  const otsuData = threshOtsu(state.gray, maxval);
  otsuThreshVal.textContent = `T = ${otsuData.bestThresh}`;
  otsuResultBox.classList.toggle("hidden", algo !== "otsu" && algo !== "all");

  if (algo === "all") {
    singleView.classList.add("hidden");
    allView.classList.remove("hidden");
    renderAllGrid(thresh, maxval, otsuData);
  } else {
    allView.classList.add("hidden");
    singleView.classList.remove("hidden");

    renderGrayToCanvas(canvasGray, state.gray, state.width, state.height);

    let outputGray;
    let title = ALGO_TITLES[algo];
    if (algo === "binary") outputGray = threshBinary(state.gray, thresh, maxval);
    else if (algo === "binary_inv") outputGray = threshBinaryInv(state.gray, thresh, maxval);
    else if (algo === "trunc") outputGray = threshTrunc(state.gray, thresh);
    else if (algo === "tozero") outputGray = threshToZero(state.gray, thresh);
    else if (algo === "tozero_inv") outputGray = threshToZeroInv(state.gray, thresh);
    else if (algo === "otsu") {
      outputGray = otsuData.result;
      title = `6. Otsu (T=${otsuData.bestThresh})`;
    }

    singleOutputTitle.textContent = `Output — ${title}`;
    renderGrayToCanvas(canvasSingleOutput, outputGray, state.width, state.height);
  }
}

function renderAllGrid(thresh, maxval, otsuData) {
  const items = [
    { key: "grayscale", title: "Input: Ảnh xám gốc", data: state.gray },
    { key: "binary", title: "1. Binary", data: threshBinary(state.gray, thresh, maxval) },
    { key: "binary_inv", title: "2. Binary Inverted", data: threshBinaryInv(state.gray, thresh, maxval) },
    { key: "trunc", title: "3. Truncate", data: threshTrunc(state.gray, thresh) },
    { key: "tozero", title: "4. To Zero", data: threshToZero(state.gray, thresh) },
    { key: "tozero_inv", title: "5. To Zero Inverted", data: threshToZeroInv(state.gray, thresh) },
    { key: "otsu", title: `6. Otsu (T=${otsuData.bestThresh})`, data: otsuData.result }
  ];

  allGrid.innerHTML = "";

  items.forEach((item) => {
    const card = document.createElement("div");
    card.className = "image-card";

    const header = document.createElement("div");
    header.className = "card-header";

    const h3 = document.createElement("h3");
    h3.textContent = item.title;

    const dlBtn = document.createElement("button");
    dlBtn.type = "button";
    dlBtn.className = item.key === "grayscale" ? "btn btn-sm btn-outline" : "btn btn-sm btn-primary";
    dlBtn.textContent = "Tải về";

    const wrap = document.createElement("div");
    wrap.className = "canvas-wrap";

    const canvas = document.createElement("canvas");
    renderGrayToCanvas(canvas, item.data, state.width, state.height);

    dlBtn.addEventListener("click", () => {
      downloadCanvas(canvas, `${state.baseName}_${item.key}.png`);
    });

    header.appendChild(h3);
    header.appendChild(dlBtn);
    wrap.appendChild(canvas);
    card.appendChild(header);
    card.appendChild(wrap);
    allGrid.appendChild(card);
  });
}

function loadImageFromSource(img, filename) {
  const tempCanvas = document.createElement("canvas");
  tempCanvas.width = img.width;
  tempCanvas.height = img.height;
  const ctx = tempCanvas.getContext("2d");
  ctx.drawImage(img, 0, 0);

  const imageData = ctx.getImageData(0, 0, img.width, img.height);
  state.gray = toGrayscale(imageData);
  state.width = img.width;
  state.height = img.height;
  state.baseName = filename.replace(/\.[^.]+$/, "") || "image";

  fileNameEl.textContent = filename;
  imgDimensionsEl.textContent = `${img.width} × ${img.height} px`;
  imageInfo.classList.remove("hidden");

  processAndRender();
}

function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    alert("Vui lòng chọn một file ảnh hợp lệ (PNG, JPG, WEBP, BMP...).");
    return;
  }
  const reader = new FileReader();
  reader.onload = (e) => {
    const img = new Image();
    img.onload = () => loadImageFromSource(img, file.name);
    img.src = e.target.result;
  };
  reader.readAsDataURL(file);
}

function createSampleImage() {
  const width = 480;
  const height = 360;
  const c = document.createElement("canvas");
  c.width = width;
  c.height = height;
  const ctx = c.getContext("2d");

  // Nền gradient từ tối sang sáng
  const grad = ctx.createLinearGradient(0, 0, width, height);
  grad.addColorStop(0, "#111827");
  grad.addColorStop(0.5, "#6b7280");
  grad.addColorStop(1, "#f3f4f6");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  // Các hình khối và chữ tương phản để thử nghiệm phân ngưỡng rõ ràng
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(40, 40, 140, 140);

  ctx.fillStyle = "#1f2937";
  ctx.fillRect(65, 65, 90, 90);

  ctx.fillStyle = "#e5e7eb";
  ctx.beginPath();
  ctx.arc(340, 120, 70, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#000000";
  ctx.font = "bold 40px sans-serif";
  ctx.fillText("XLA OTSU", 130, 290);

  const img = new Image();
  img.onload = () => loadImageFromSource(img, "anh_mau.png");
  img.src = c.toDataURL("image/png");
}

// Sự kiện
fileInput.addEventListener("change", (e) => {
  if (e.target.files.length > 0) handleFile(e.target.files[0]);
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
});

btnSample.addEventListener("click", createSampleImage);

document.querySelectorAll(".btn-sample-chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    const sampleUrl = btn.getAttribute("data-sample");
    const suggestedThresh = btn.getAttribute("data-thresh");
    if (suggestedThresh) {
      threshRange.value = suggestedThresh;
      threshVal.textContent = suggestedThresh;
    }
    const img = new Image();
    img.onload = () => {
      const name = sampleUrl.split("/").pop();
      loadImageFromSource(img, name);
    };
    img.onerror = () => {
      alert("Không tải được ảnh mẫu. Nếu đang mở trực tiếp file://, hãy chạy qua máy chủ web hoặc GitHub Pages.");
    };
    img.src = sampleUrl;
  });
});

algoSelect.addEventListener("change", () => {
  updateControlStates();
  processAndRender();
});

threshRange.addEventListener("input", () => {
  threshVal.textContent = threshRange.value;
  processAndRender();
});

maxvalRange.addEventListener("input", () => {
  maxvalVal.textContent = maxvalRange.value;
  processAndRender();
});

btnDownloadGray.addEventListener("click", () => {
  if (state.gray) downloadCanvas(canvasGray, `${state.baseName}_grayscale.png`);
});

btnDownloadSingle.addEventListener("click", () => {
  if (state.gray) downloadCanvas(canvasSingleOutput, `${state.baseName}_${algoSelect.value}.png`);
});

// Khởi tạo ban đầu
updateControlStates();

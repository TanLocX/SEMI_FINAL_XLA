// Các thuật toán phân ngưỡng chuyển thể trực tiếp từ THRESHOLDING.py & THRESHOLDING_OPENCV.py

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

function threshAdaptiveMean(gray, width, height, maxval = 255, blockSize = 15, c = 5) {
  const half = Math.floor(blockSize / 2);
  const temp = new Float64Array(width * height);
  const result = new Uint8ClampedArray(width * height);

  // Lượt 1: Trung bình theo chiều ngang (BORDER_REPLICATE)
  for (let y = 0; y < height; y += 1) {
    const rowOffset = y * width;
    for (let x = 0; x < width; x += 1) {
      let rowSum = 0;
      for (let dx = -half; dx <= half; dx += 1) {
        const nx = Math.min(Math.max(x + dx, 0), width - 1);
        rowSum += gray[rowOffset + nx];
      }
      temp[rowOffset + x] = rowSum / blockSize;
    }
  }

  // Lượt 2: Trung bình theo chiều dọc & so sánh ngưỡng cục bộ
  for (let y = 0; y < height; y += 1) {
    const rowOffset = y * width;
    for (let x = 0; x < width; x += 1) {
      let colSum = 0;
      for (let dy = -half; dy <= half; dy += 1) {
        const ny = Math.min(Math.max(y + dy, 0), height - 1);
        colSum += temp[ny * width + x];
      }
      const localMean = colSum / blockSize;
      result[rowOffset + x] = gray[rowOffset + x] > localMean - c ? maxval : 0;
    }
  }

  return result;
}

function threshAdaptiveGaussian(gray, width, height, maxval = 255, blockSize = 15, c = 5) {
  const half = Math.floor(blockSize / 2);
  const sigma = 0.3 * ((blockSize - 1) * 0.5 - 1) + 0.8;
  const kernel = new Float64Array(blockSize);
  let weightSum = 0;

  for (let i = 0; i < blockSize; i += 1) {
    const k = i - half;
    const w = Math.exp(-(k * k) / (2 * sigma * sigma));
    kernel[i] = w;
    weightSum += w;
  }
  for (let i = 0; i < blockSize; i += 1) {
    kernel[i] /= weightSum;
  }

  const temp = new Float64Array(width * height);
  const result = new Uint8ClampedArray(width * height);

  // Lượt 1: Tích chập Gauss theo chiều ngang
  for (let y = 0; y < height; y += 1) {
    const rowOffset = y * width;
    for (let x = 0; x < width; x += 1) {
      let acc = 0;
      for (let i = 0; i < blockSize; i += 1) {
        const nx = Math.min(Math.max(x + (i - half), 0), width - 1);
        acc += gray[rowOffset + nx] * kernel[i];
      }
      temp[rowOffset + x] = acc;
    }
  }

  // Lượt 2: Tích chập Gauss theo chiều dọc & phân ngưỡng cục bộ
  for (let y = 0; y < height; y += 1) {
    const rowOffset = y * width;
    for (let x = 0; x < width; x += 1) {
      let localGauss = 0;
      for (let i = 0; i < blockSize; i += 1) {
        const ny = Math.min(Math.max(y + (i - half), 0), height - 1);
        localGauss += temp[ny * width + x] * kernel[i];
      }
      result[rowOffset + x] = gray[rowOffset + x] > localGauss - c ? maxval : 0;
    }
  }

  return result;
}

function rgbToHsv(rByte, gByte, bByte) {
  const r = rByte / 255;
  const g = gByte / 255;
  const b = bByte / 255;

  const cMax = Math.max(r, g, b);
  const cMin = Math.min(r, g, b);
  const delta = cMax - cMin;

  let hDeg = 0;
  if (delta !== 0) {
    if (cMax === r) hDeg = 60 * ((g - b) / delta);
    else if (cMax === g) hDeg = 60 * ((b - r) / delta + 2);
    else hDeg = 60 * ((r - g) / delta + 4);
  }
  if (hDeg < 0) hDeg += 360;

  const h = Math.round(hDeg / 2) % 180;
  const s = cMax === 0 ? 0 : Math.round((delta / cMax) * 255);
  const v = Math.round(cMax * 255);
  return [h, s, v];
}

function threshHsvInRange(imageData, lower, upper) {
  const { data, width, height } = imageData;
  const mask = new Uint8ClampedArray(width * height);
  const maskedData = new Uint8ClampedArray(data.length);

  const [hMin, sMin, vMin] = lower;
  const [hMax, sMax, vMax] = upper;

  for (let i = 0, p = 0; p < mask.length; p += 1, i += 4) {
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];
    const [h, s, v] = rgbToHsv(r, g, b);

    const matched = h >= hMin && h <= hMax && s >= sMin && s <= sMax && v >= vMin && v <= vMax;
    if (matched) {
      mask[p] = 255;
      maskedData[i] = r;
      maskedData[i + 1] = g;
      maskedData[i + 2] = b;
      maskedData[i + 3] = 255;
    } else {
      mask[p] = 0;
      maskedData[i] = 0;
      maskedData[i + 1] = 0;
      maskedData[i + 2] = 0;
      maskedData[i + 3] = 255;
    }
  }

  return { mask, maskedData };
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

function renderRgbaToCanvas(canvas, rgbaData, width, height) {
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(width, height);
  imgData.data.set(rgbaData);
  ctx.putImageData(imgData, 0, 0);
}

function downloadCanvas(canvas, filename) {
  const link = document.createElement("a");
  link.download = filename;
  link.href = canvas.toDataURL("image/png");
  link.click();
}

const HSV_PRESETS = {
  green: [35, 85, 50, 255, 50, 255],
  blue: [95, 135, 60, 255, 50, 255],
  yellow: [18, 35, 80, 255, 80, 255],
  red: [0, 12, 80, 255, 50, 255]
};

// Cấu hình mô tả, công thức và mã nguồn Python (cả bản Thủ công & OpenCV)
const ALGO_CONFIG = {
  all: {
    title: "Xem tất cả 9 thuật toán",
    desc: "Hiển thị đồng thời toàn bộ 9 thuật toán phân ngưỡng (Global, Otsu, Adaptive, HSV inRange) kèm mã nguồn logic."
  },
  binary: {
    title: "1. Binary (Nhị phân)",
    desc: "Phân ngưỡng nhị phân (Binary): pixel > ngưỡng gán maxval, ngược lại gán 0.",
    formula: "g(x,y) = maxval nếu f(x,y) > T, ngược lại 0",
    manual: {
      filename: "THRESHOLDING.py · thresh_binary()",
      highlightLines: [8, 9, 10, 11],
      code: [
        'def thresh_binary(img, thresh, maxval=255):',
        '    """Phân ngưỡng nhị phân (Binary): lớn hơn ngưỡng gán maxval, ngược lại 0."""',
        '    height, width = img.shape',
        '    result = np.zeros_like(img)',
        '    for y in range(height):',
        '        for x in range(width):',
        '            pixel_value = img[y, x]',
        '            if pixel_value > thresh:',
        '                result[y, x] = maxval',
        '            else:',
        '                result[y, x] = 0',
        '    return result'
      ].join("\n")
    },
    opencv: {
      filename: "THRESHOLDING_OPENCV.py · thresh_binary()",
      highlightLines: [3],
      code: [
        'def thresh_binary(img, thresh, maxval=255):',
        '    """Phân ngưỡng nhị phân (Binary): lớn hơn ngưỡng gán maxval, ngược lại 0."""',
        '    _, result = cv2.threshold(img, thresh, maxval, cv2.THRESH_BINARY)',
        '    return result'
      ].join("\n")
    }
  },
  binary_inv: {
    title: "2. Binary Inverted (Nhị phân đảo)",
    desc: "Phân ngưỡng nhị phân đảo (Binary Inverted): pixel > ngưỡng gán 0, ngược lại gán maxval.",
    formula: "g(x,y) = 0 nếu f(x,y) > T, ngược lại maxval",
    manual: {
      filename: "THRESHOLDING.py · thresh_binary_inv()",
      highlightLines: [8, 9, 10, 11],
      code: [
        'def thresh_binary_inv(img, thresh, maxval=255):',
        '    """Phân ngưỡng nhị phân đảo (Binary Inverted): lớn hơn ngưỡng gán 0, ngược lại maxval."""',
        '    height, width = img.shape',
        '    result = np.zeros_like(img)',
        '    for y in range(height):',
        '        for x in range(width):',
        '            pixel_value = img[y, x]',
        '            if pixel_value > thresh:',
        '                result[y, x] = 0',
        '            else:',
        '                result[y, x] = maxval',
        '    return result'
      ].join("\n")
    },
    opencv: {
      filename: "THRESHOLDING_OPENCV.py · thresh_binary_inv()",
      highlightLines: [3],
      code: [
        'def thresh_binary_inv(img, thresh, maxval=255):',
        '    """Phân ngưỡng nhị phân đảo (Binary Inverted): lớn hơn ngưỡng gán 0, ngược lại maxval."""',
        '    _, result = cv2.threshold(img, thresh, maxval, cv2.THRESH_BINARY_INV)',
        '    return result'
      ].join("\n")
    }
  },
  trunc: {
    title: "3. Truncate (Cắt ngọn)",
    desc: "Phân ngưỡng cắt ngọn (Truncate): pixel > ngưỡng giữ ở mức thresh, ngược lại giữ nguyên giá trị gốc.",
    formula: "g(x,y) = T nếu f(x,y) > T, ngược lại f(x,y)",
    manual: {
      filename: "THRESHOLDING.py · thresh_trunc()",
      highlightLines: [8, 9, 10, 11],
      code: [
        'def thresh_trunc(img, thresh):',
        '    """Phân ngưỡng cắt ngọn (Truncate): lớn hơn ngưỡng giữ ở mức thresh, ngược lại giữ nguyên."""',
        '    height, width = img.shape',
        '    result = np.zeros_like(img)',
        '    for y in range(height):',
        '        for x in range(width):',
        '            pixel_value = img[y, x]',
        '            if pixel_value > thresh:',
        '                result[y, x] = thresh',
        '            else:',
        '                result[y, x] = pixel_value',
        '    return result'
      ].join("\n")
    },
    opencv: {
      filename: "THRESHOLDING_OPENCV.py · thresh_trunc()",
      highlightLines: [3],
      code: [
        'def thresh_trunc(img, thresh):',
        '    """Phân ngưỡng cắt ngọn (Truncate): lớn hơn ngưỡng giữ ở mức thresh, ngược lại giữ nguyên."""',
        '    _, result = cv2.threshold(img, thresh, 255, cv2.THRESH_TRUNC)',
        '    return result'
      ].join("\n")
    }
  },
  tozero: {
    title: "4. To Zero (Về 0)",
    desc: "Phân ngưỡng về 0 (To Zero): pixel > ngưỡng giữ nguyên giá trị gốc, ngược lại gán 0.",
    formula: "g(x,y) = f(x,y) nếu f(x,y) > T, ngược lại 0",
    manual: {
      filename: "THRESHOLDING.py · thresh_tozero()",
      highlightLines: [8, 9, 10, 11],
      code: [
        'def thresh_tozero(img, thresh):',
        '    """Phân ngưỡng về 0 (To Zero): lớn hơn ngưỡng giữ nguyên, ngược lại gán 0."""',
        '    height, width = img.shape',
        '    result = np.zeros_like(img)',
        '    for y in range(height):',
        '        for x in range(width):',
        '            pixel_value = img[y, x]',
        '            if pixel_value > thresh:',
        '                result[y, x] = pixel_value',
        '            else:',
        '                result[y, x] = 0',
        '    return result'
      ].join("\n")
    },
    opencv: {
      filename: "THRESHOLDING_OPENCV.py · thresh_tozero()",
      highlightLines: [3],
      code: [
        'def thresh_tozero(img, thresh):',
        '    """Phân ngưỡng về 0 (To Zero): lớn hơn ngưỡng giữ nguyên, ngược lại gán 0."""',
        '    _, result = cv2.threshold(img, thresh, 255, cv2.THRESH_TOZERO)',
        '    return result'
      ].join("\n")
    }
  },
  tozero_inv: {
    title: "5. To Zero Inverted (Về 0 đảo)",
    desc: "Phân ngưỡng về 0 đảo (To Zero Inverted): pixel > ngưỡng gán 0, ngược lại giữ nguyên giá trị gốc.",
    formula: "g(x,y) = 0 nếu f(x,y) > T, ngược lại f(x,y)",
    manual: {
      filename: "THRESHOLDING.py · thresh_tozero_inv()",
      highlightLines: [8, 9, 10, 11],
      code: [
        'def thresh_tozero_inv(img, thresh):',
        '    """Phân ngưỡng về 0 đảo (To Zero Inverted): lớn hơn ngưỡng gán 0, ngược lại giữ nguyên."""',
        '    height, width = img.shape',
        '    result = np.zeros_like(img)',
        '    for y in range(height):',
        '        for x in range(width):',
        '            pixel_value = img[y, x]',
        '            if pixel_value > thresh:',
        '                result[y, x] = 0',
        '            else:',
        '                result[y, x] = pixel_value',
        '    return result'
      ].join("\n")
    },
    opencv: {
      filename: "THRESHOLDING_OPENCV.py · thresh_tozero_inv()",
      highlightLines: [3],
      code: [
        'def thresh_tozero_inv(img, thresh):',
        '    """Phân ngưỡng về 0 đảo (To Zero Inverted): lớn hơn ngưỡng gán 0, ngược lại giữ nguyên."""',
        '    _, result = cv2.threshold(img, thresh, 255, cv2.THRESH_TOZERO_INV)',
        '    return result'
      ].join("\n")
    }
  },
  otsu: {
    title: "6. Otsu (Phân ngưỡng tự động)",
    desc: "Phân ngưỡng tự động Otsu: tự quét Histogram tìm ngưỡng tối ưu T* tối đa hóa phương sai giữa 2 lớp.",
    formula: "T* = argmax( w0 · w1 · (μ0 - μ1)² )",
    manual: {
      filename: "THRESHOLDING.py · thresh_otsu()",
      highlightLines: [37, 38, 39, 40, 43],
      code: [
        'def thresh_otsu(img, maxval=255):',
        '    """Phân ngưỡng tự động Otsu: tối đa hóa phương sai giữa 2 lớp và trả về (ngưỡng, ảnh nhị phân)."""',
        '    height, width = img.shape',
        '',
        '    # Bước 1: Tự tính histogram mức xám [0..255] bằng vòng lặp for',
        '    hist = [0] * 256',
        '    for y in range(height):',
        '        for x in range(width):',
        '            hist[int(img[y, x])] += 1',
        '',
        '    # Bước 2: Tính tổng số pixel và tổng trọng số mức xám toàn ảnh',
        '    total_pixels = height * width',
        '    total_sum = 0',
        '    for i in range(256):',
        '        total_sum += i * hist[i]',
        '',
        '    # Bước 3: Duyệt mọi ngưỡng ứng viên t từ 0..255 để tìm phương sai giữa 2 lớp lớn nhất',
        '    w0_count = 0',
        '    sum0 = 0',
        '    max_var = -1.0',
        '    best_thresh = 0',
        '',
        '    for t in range(256):',
        '        w0_count += hist[t]',
        '        if w0_count == 0:',
        '            continue',
        '        w1_count = total_pixels - w0_count',
        '        if w1_count == 0:',
        '            break',
        '',
        '        sum0 += t * hist[t]',
        '        w0 = w0_count / total_pixels',
        '        w1 = w1_count / total_pixels',
        '        mu0 = sum0 / w0_count',
        '        mu1 = (total_sum - sum0) / w1_count',
        '',
        '        between_var = w0 * w1 * (mu0 - mu1) ** 2',
        '        if between_var > max_var:',
        '            max_var = between_var',
        '            best_thresh = t',
        '',
        '    # Bước 4: Áp dụng ngưỡng tối ưu vừa tìm được bằng hàm thresh_binary',
        '    result = thresh_binary(img, best_thresh, maxval)',
        '    return best_thresh, result'
      ].join("\n")
    },
    opencv: {
      filename: "THRESHOLDING_OPENCV.py · thresh_otsu()",
      highlightLines: [3, 4],
      code: [
        'def thresh_otsu(img, maxval=255):',
        '    """Phân ngưỡng tự động Otsu: tối đa hóa phương sai giữa 2 lớp và trả về (ngưỡng, ảnh nhị phân)."""',
        '    best_thresh, result = cv2.threshold(img, 0, maxval, cv2.THRESH_BINARY + cv2.THRESH_OTSU)',
        '    return int(best_thresh), result'
      ].join("\n")
    }
  },
  adaptive_mean: {
    title: "7. Adaptive Mean (Thích nghi trung bình)",
    desc: "Tính ngưỡng cục bộ T(x,y) bằng trung bình cộng vùng lân cận block_size × block_size trừ đi C; xử lý tốt ảnh đổ bóng.",
    formula: "T(x,y) = Mean(cửa sổ b×b) - C",
    manual: {
      filename: "THRESHOLDING.py · thresh_adaptive_mean()",
      highlightLines: [26, 27, 28],
      code: [
        'def thresh_adaptive_mean(img, maxval=255, block_size=11, c=2):',
        '    """Phân ngưỡng thích nghi theo trung bình cục bộ (Adaptive Mean) dùng vòng lặp for."""',
        '    if block_size < 3 or block_size % 2 == 0:',
        '        raise ValueError("block_size phải là số lẻ >= 3")',
        '',
        '    height, width = img.shape',
        '    half = block_size // 2',
        '    temp = np.zeros((height, width), dtype=np.float64)',
        '    result = np.zeros_like(img)',
        '',
        '    # Lượt 1: Tính trung bình theo chiều ngang với biên lặp (BORDER_REPLICATE)',
        '    for y in range(height):',
        '        for x in range(width):',
        '            row_sum = 0.0',
        '            for dx in range(-half, half + 1):',
        '                nx = min(max(x + dx, 0), width - 1)',
        '                row_sum += float(img[y, nx])',
        '            temp[y, x] = row_sum / block_size',
        '',
        '    # Lượt 2: Tính trung bình theo chiều dọc và so sánh ngưỡng cục bộ',
        '    for y in range(height):',
        '        for x in range(width):',
        '            col_sum = 0.0',
        '            for dy in range(-half, half + 1):',
        '                ny = min(max(y + dy, 0), height - 1)',
        '                col_sum += temp[ny, x]',
        '            local_mean = col_sum / block_size',
        '            local_thresh = local_mean - c',
        '            result[y, x] = maxval if img[y, x] > local_thresh else 0',
        '',
        '    return result'
      ].join("\n")
    },
    opencv: {
      filename: "THRESHOLDING_OPENCV.py · thresh_adaptive_mean()",
      highlightLines: [3, 4, 5],
      code: [
        'def thresh_adaptive_mean(img, maxval=255, block_size=11, c=2):',
        '    """Phân ngưỡng thích nghi theo trung bình cục bộ (Adaptive Mean) dùng OpenCV."""',
        '    return cv2.adaptiveThreshold(',
        '        img, maxval, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block_size, c',
        '    )'
      ].join("\n")
    }
  },
  adaptive_gaussian: {
    title: "8. Adaptive Gaussian (Thích nghi Gauss)",
    desc: "Tính ngưỡng cục bộ T(x,y) bằng tổng có trọng số phân bố Gauss quanh tâm pixel trừ đi C; biên mượt và ít nhiễu hơn Mean.",
    formula: "T(x,y) = Σ G(i,j)·f(x+i,y+j) - C",
    manual: {
      filename: "THRESHOLDING.py · thresh_adaptive_gaussian()",
      highlightLines: [11, 35, 36, 37],
      code: [
        'def thresh_adaptive_gaussian(img, maxval=255, block_size=11, c=2):',
        '    """Phân ngưỡng thích nghi theo trọng số Gauss cục bộ (Adaptive Gaussian) dùng vòng lặp for."""',
        '    if block_size < 3 or block_size % 2 == 0:',
        '        raise ValueError("block_size phải là số lẻ >= 3")',
        '',
        '    height, width = img.shape',
        '    half = block_size // 2',
        '',
        '    # Tự tạo kernel Gauss 1D theo công thức chuẩn của OpenCV',
        '    sigma = 0.3 * ((block_size - 1) * 0.5 - 1) + 0.8',
        '    kernel = []',
        '    weight_sum = 0.0',
        '    for k in range(-half, half + 1):',
        '        w = math.exp(-(k * k) / (2 * sigma * sigma))',
        '        kernel.append(w)',
        '        weight_sum += w',
        '    for i in range(block_size):',
        '        kernel[i] /= weight_sum',
        '',
        '    temp = np.zeros((height, width), dtype=np.float64)',
        '    result = np.zeros_like(img)',
        '',
        '    # Lượt 1: Tích chập Gauss theo chiều ngang',
        '    for y in range(height):',
        '        for x in range(width):',
        '            acc = 0.0',
        '            for idx, dx in enumerate(range(-half, half + 1)):',
        '                nx = min(max(x + dx, 0), width - 1)',
        '                acc += float(img[y, nx]) * kernel[idx]',
        '            temp[y, x] = acc',
        '',
        '    # Lượt 2: Tích chập Gauss theo chiều dọc và phân ngưỡng cục bộ',
        '    for y in range(height):',
        '        for x in range(width):',
        '            local_gauss = 0.0',
        '            for idx, dy in enumerate(range(-half, half + 1)):',
        '                ny = min(max(y + dy, 0), height - 1)',
        '                local_gauss += temp[ny, x] * kernel[idx]',
        '            local_thresh = local_gauss - c',
        '            result[y, x] = maxval if img[y, x] > local_thresh else 0',
        '',
        '    return result'
      ].join("\n")
    },
    opencv: {
      filename: "THRESHOLDING_OPENCV.py · thresh_adaptive_gaussian()",
      highlightLines: [3, 4, 5],
      code: [
        'def thresh_adaptive_gaussian(img, maxval=255, block_size=11, c=2):',
        '    """Phân ngưỡng thích nghi theo trọng số Gauss cục bộ (Adaptive Gaussian) dùng OpenCV."""',
        '    return cv2.adaptiveThreshold(',
        '        img, maxval, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, c',
        '    )'
      ].join("\n")
    }
  },
  hsv_inrange: {
    title: "9. HSV & inRange (Phân ngưỡng theo màu)",
    desc: "Chuyển ảnh màu BGR/RGB sang không gian HSV (Hue-Saturation-Value) rồi lọc các pixel nằm trong khoảng [lower_hsv, upper_hsv].",
    formula: "mask(x,y) = 255 nếu lower ≤ HSV(x,y) ≤ upper, ngược lại 0",
    manual: {
      filename: "THRESHOLDING.py · bgr_to_hsv() & thresh_hsv_inrange()",
      highlightLines: [49, 50, 51, 52],
      code: [
        'def bgr_to_hsv(img_bgr):',
        '    """Chuyển đổi ảnh màu BGR sang không gian màu HSV chuẩn OpenCV (H: 0..179, S/V: 0..255)."""',
        '    height, width, _ = img_bgr.shape',
        '    hsv = np.zeros((height, width, 3), dtype=np.uint8)',
        '    for y in range(height):',
        '        for x in range(width):',
        '            b = int(img_bgr[y, x, 0]) / 255.0',
        '            g = int(img_bgr[y, x, 1]) / 255.0',
        '            r = int(img_bgr[y, x, 2]) / 255.0',
        '            c_max, c_min = max(r, g, b), min(r, g, b)',
        '            delta = c_max - c_min',
        '            if delta == 0.0:',
        '                h_deg = 0.0',
        '            elif c_max == r:',
        '                h_deg = 60.0 * ((g - b) / delta)',
        '            elif c_max == g:',
        '                h_deg = 60.0 * ((b - r) / delta + 2.0)',
        '            else:',
        '                h_deg = 60.0 * ((r - g) / delta + 4.0)',
        '            if h_deg < 0.0:',
        '                h_deg += 360.0',
        '            hsv[y, x, 0] = int(round(h_deg / 2.0)) % 180',
        '            hsv[y, x, 1] = 0 if c_max == 0.0 else int(round((delta / c_max) * 255.0))',
        '            hsv[y, x, 2] = int(round(c_max * 255.0))',
        '    return hsv',
        '',
        'def thresh_hsv_inrange(img_bgr, lower_hsv, upper_hsv):',
        '    """Lọc màu theo dải ngưỡng trong không gian HSV bằng vòng lặp for, trả về mask nhị phân."""',
        '    hsv = bgr_to_hsv(img_bgr)',
        '    height, width, _ = hsv.shape',
        '    mask = np.zeros((height, width), dtype=np.uint8)',
        '    h_min, s_min, v_min = lower_hsv',
        '    h_max, s_max, v_max = upper_hsv',
        '    for y in range(height):',
        '        for x in range(width):',
        '            h, s, v = int(hsv[y, x, 0]), int(hsv[y, x, 1]), int(hsv[y, x, 2])',
        '            if (h_min <= h <= h_max) and (s_min <= s <= s_max) and (v_min <= v <= v_max):',
        '                mask[y, x] = 255',
        '            else:',
        '                mask[y, x] = 0',
        '    return mask'
      ].join("\n")
    },
    opencv: {
      filename: "THRESHOLDING_OPENCV.py · thresh_hsv_inrange()",
      highlightLines: [3, 6],
      code: [
        'def thresh_hsv_inrange(img_bgr, lower_hsv, upper_hsv):',
        '    """Lọc màu theo dải ngưỡng trong không gian HSV dùng OpenCV cv2.cvtColor và cv2.inRange."""',
        '    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)',
        '    lower = np.array(lower_hsv, dtype=np.uint8)',
        '    upper = np.array(upper_hsv, dtype=np.uint8)',
        '    return cv2.inRange(hsv, lower, upper)'
      ].join("\n")
    }
  }
};

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

// Single-pass tokenizer RegExp tô màu cú pháp Python an toàn
const PY_TOKEN_REGEX =
  /("""[\s\S]*?""")|(#.*$)|(\bdef)(\s+)([a-zA-Z_]\w*)|(\b(?:def|for|in|if|else|elif|return|continue|break|and|or|not|raise)\b)|(\b(?:range|int|float|round|min|max|enumerate|ValueError|np|cv2|math)\b)|(\b(?:img|img_bgr|hsv|mask|lower_hsv|upper_hsv|lower|upper|block_size|c|thresh|maxval|pixel_value|result|best_thresh|between_var|hist|w0_count|w1_count|w0|w1|mu0|mu1|total_pixels|total_sum|max_var|sum0|height|width|local_mean|local_gauss|local_thresh|kernel|sigma|h_min|h_max|s_min|s_max|v_min|v_max)\b)|(\b\d+(?:\.\d+)?\b)/gm;

function highlightPythonLine(line) {
  if (!line) return " ";
  let out = "";
  let lastIdx = 0;
  PY_TOKEN_REGEX.lastIndex = 0;

  let match;
  while ((match = PY_TOKEN_REGEX.exec(line)) !== null) {
    if (match.index > lastIdx) {
      out += escapeHtml(line.slice(lastIdx, match.index));
    }

    if (match[1]) {
      out += `<span class="tok-str">${escapeHtml(match[1])}</span>`;
    } else if (match[2]) {
      out += `<span class="tok-cmt">${escapeHtml(match[2])}</span>`;
    } else if (match[3]) {
      out += `<span class="tok-kw">${escapeHtml(match[3])}</span>${escapeHtml(match[4])}<span class="tok-fn">${escapeHtml(match[5])}</span>`;
    } else if (match[6]) {
      out += `<span class="tok-kw">${escapeHtml(match[6])}</span>`;
    } else if (match[7]) {
      out += `<span class="tok-builtin">${escapeHtml(match[7])}</span>`;
    } else if (match[8]) {
      out += `<span class="tok-param">${escapeHtml(match[8])}</span>`;
    } else if (match[9]) {
      out += `<span class="tok-num">${escapeHtml(match[9])}</span>`;
    }

    lastIdx = PY_TOKEN_REGEX.lastIndex;
  }

  if (lastIdx < line.length) {
    out += escapeHtml(line.slice(lastIdx));
  }

  return out;
}

function copyTextToClipboard(text, buttonEl) {
  const markCopied = () => {
    const oldText = buttonEl.textContent;
    buttonEl.textContent = "Đã sao chép!";
    buttonEl.classList.add("copied");
    setTimeout(() => {
      buttonEl.textContent = oldText;
      buttonEl.classList.remove("copied");
    }, 1500);
  };

  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(markCopied).catch(() => fallbackCopy(text, markCopied));
  } else {
    fallbackCopy(text, markCopied);
  }
}

function fallbackCopy(text, onSuccess) {
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  try {
    document.execCommand("copy");
    onSuccess();
  } finally {
    document.body.removeChild(ta);
  }
}

// Tạo cửa sổ hiển thị mã nguồn phong cách macOS hỗ trợ chuyển đổi Thủ công | OpenCV và ẩn/hiện code
function createCodeWindow({
  algoKey,
  codeMode,
  compact = false,
  collapsible = false,
  initiallyVisible = true,
  onModeChange,
  onToggleVisible
}) {
  const algoCfg = ALGO_CONFIG[algoKey];
  const variant = algoCfg[codeMode];

  let visible = initiallyVisible;

  const win = document.createElement("div");
  win.className = [
    "code-window",
    compact ? "compact" : "",
    visible ? "" : "is-collapsed"
  ]
    .filter(Boolean)
    .join(" ");

  const bar = document.createElement("div");
  bar.className = "code-window-bar";

  const dots = document.createElement("div");
  dots.className = "code-dots";
  dots.innerHTML =
    '<span class="code-dot red"></span>' +
    '<span class="code-dot yellow"></span>' +
    '<span class="code-dot green"></span>';

  const barRight = document.createElement("div");
  barRight.className = "code-bar-right";

  const fileLabel = document.createElement("span");
  fileLabel.className = "code-filename";
  fileLabel.textContent = variant.filename;

  const modeSwitch = document.createElement("div");
  modeSwitch.className = "code-mode-switch";

  const btnManual = document.createElement("button");
  btnManual.type = "button";
  btnManual.className = codeMode === "manual" ? "code-mode-btn active" : "code-mode-btn";
  btnManual.textContent = "Thủ công";
  btnManual.addEventListener("click", () => {
    if (codeMode !== "manual" && onModeChange) onModeChange("manual");
  });

  const btnOpenCV = document.createElement("button");
  btnOpenCV.type = "button";
  btnOpenCV.className = codeMode === "opencv" ? "code-mode-btn active" : "code-mode-btn";
  btnOpenCV.textContent = "OpenCV";
  btnOpenCV.addEventListener("click", () => {
    if (codeMode !== "opencv" && onModeChange) onModeChange("opencv");
  });

  modeSwitch.appendChild(btnManual);
  modeSwitch.appendChild(btnOpenCV);

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "btn-copy";
  copyBtn.textContent = "Sao chép";
  copyBtn.addEventListener("click", () => copyTextToClipboard(variant.code, copyBtn));

  const toggleVisBtn = document.createElement("button");
  toggleVisBtn.type = "button";
  toggleVisBtn.className = visible ? "btn-toggle-code" : "btn-toggle-code is-collapsed";
  toggleVisBtn.textContent = visible ? "Thu gọn ▲" : "Xem code ▼";
  toggleVisBtn.addEventListener("click", () => {
    visible = !visible;
    win.classList.toggle("is-collapsed", !visible);
    toggleVisBtn.classList.toggle("is-collapsed", !visible);
    toggleVisBtn.textContent = visible ? "Thu gọn ▲" : "Xem code ▼";
    if (onToggleVisible) onToggleVisible(visible);
  });

  barRight.appendChild(fileLabel);
  barRight.appendChild(modeSwitch);
  barRight.appendChild(copyBtn);
  barRight.appendChild(toggleVisBtn);
  bar.appendChild(dots);
  bar.appendChild(barRight);

  const body = document.createElement("div");
  const shouldCollapse = collapsible && codeMode === "manual";
  body.className = shouldCollapse ? "code-body collapsible" : "code-body";

  const highlightSet = new Set(variant.highlightLines || []);
  const lines = variant.code.split("\n");
  lines.forEach((lineText, idx) => {
    const lineNum = idx + 1;
    const row = document.createElement("div");
    row.className = highlightSet.has(lineNum) ? "code-line is-highlight" : "code-line";

    const numSpan = document.createElement("span");
    numSpan.className = "line-num";
    numSpan.textContent = String(lineNum);

    const codeSpan = document.createElement("span");
    codeSpan.className = "line-text";
    codeSpan.innerHTML = highlightPythonLine(lineText);

    row.appendChild(numSpan);
    row.appendChild(codeSpan);
    body.appendChild(row);
  });

  win.appendChild(bar);
  win.appendChild(body);

  if (shouldCollapse && lines.length > 14) {
    const footer = document.createElement("div");
    footer.className = "code-expand-footer";

    const toggleBtn = document.createElement("button");
    toggleBtn.type = "button";
    toggleBtn.className = "btn-expand-code";
    toggleBtn.textContent = `Mở rộng toàn bộ (${lines.length} dòng)`;
    toggleBtn.addEventListener("click", () => {
      const isCollapsed = body.classList.toggle("collapsible");
      toggleBtn.textContent = isCollapsed ? `Mở rộng toàn bộ (${lines.length} dòng)` : "Thu gọn code";
    });

    footer.appendChild(toggleBtn);
    win.appendChild(footer);
  }

  return win;
}

function renderHistogram(canvas, gray, currentThresh, otsuThresh, showManualThresh) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const hist = new Array(256).fill(0);
  for (let i = 0; i < gray.length; i += 1) {
    hist[gray[i]] += 1;
  }

  let maxCount = 1;
  for (let i = 0; i < 256; i += 1) {
    if (hist[i] > maxCount) maxCount = hist[i];
  }

  const padBottom = 4;
  const plotH = h - padBottom - 8;
  const barW = w / 256;

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);

  for (let i = 0; i < 256; i += 1) {
    const ratio = hist[i] / maxCount;
    const barH = Math.max(ratio * plotH, hist[i] > 0 ? 1 : 0);
    const x = i * barW;
    const y = h - padBottom - barH;
    ctx.fillStyle = i > (showManualThresh ? currentThresh : otsuThresh) ? "#93c5fd" : "#64748b";
    ctx.fillRect(x, y, Math.ceil(barW), barH);
  }

  const xOtsu = Math.min(w - 1, Math.max(1, (otsuThresh / 255) * w));
  ctx.save();
  ctx.strokeStyle = "#059669";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(xOtsu, 4);
  ctx.lineTo(xOtsu, h - padBottom);
  ctx.stroke();
  ctx.restore();

  if (showManualThresh) {
    const xManual = Math.min(w - 1, Math.max(1, (currentThresh / 255) * w));
    ctx.save();
    ctx.strokeStyle = "#dc2626";
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(xManual, 4);
    ctx.lineTo(xManual, h - padBottom);
    ctx.stroke();
    ctx.restore();
  }
}

// Trạng thái ứng dụng
const state = {
  algo: "binary",
  codeMode: "manual",
  codeVisible: true,
  hsvShowMasked: false,
  gray: null,
  colorData: null,
  width: 0,
  height: 0,
  baseName: "image"
};

// DOM elements
const fileInput = document.getElementById("fileInput");
const dropZone = document.getElementById("dropZone");
const btnSample = document.getElementById("btnSample");
const btnUploadTop = document.getElementById("btnUploadTop");
const imageInfo = document.getElementById("imageInfo");
const fileNameEl = document.getElementById("fileName");
const imgDimensionsEl = document.getElementById("imgDimensions");

const algoTabs = document.getElementById("algoTabs");
const tabButtons = Array.from(algoTabs.querySelectorAll(".algo-tab"));

const globalParams = document.getElementById("globalParams");
const adaptiveParams = document.getElementById("adaptiveParams");
const hsvParams = document.getElementById("hsvParams");
const histogramGroup = document.getElementById("histogramGroup");

const threshField = document.getElementById("threshField");
const maxvalField = document.getElementById("maxvalField");
const threshRange = document.getElementById("threshRange");
const maxvalRange = document.getElementById("maxvalRange");
const threshVal = document.getElementById("threshVal");
const maxvalVal = document.getElementById("maxvalVal");
const otsuResultBox = document.getElementById("otsuResultBox");
const otsuThreshVal = document.getElementById("otsuThreshVal");

const blockSizeRange = document.getElementById("blockSizeRange");
const blockSizeVal = document.getElementById("blockSizeVal");
const adaptiveCRange = document.getElementById("adaptiveCRange");
const adaptiveCVal = document.getElementById("adaptiveCVal");

const hsvPresetBtns = Array.from(document.querySelectorAll(".hsv-preset-btn"));
const hueWindow = document.getElementById("hueWindow");
const hMinRange = document.getElementById("hMinRange");
const hMaxRange = document.getElementById("hMaxRange");
const sMinRange = document.getElementById("sMinRange");
const sMaxRange = document.getElementById("sMaxRange");
const vMinRange = document.getElementById("vMinRange");
const vMaxRange = document.getElementById("vMaxRange");
const hMinVal = document.getElementById("hMinVal");
const hMaxVal = document.getElementById("hMaxVal");
const sMinVal = document.getElementById("sMinVal");
const sMaxVal = document.getElementById("sMaxVal");
const vMinVal = document.getElementById("vMinVal");
const vMaxVal = document.getElementById("vMaxVal");

const algoDesc = document.getElementById("algoDesc");

const canvasHistogram = document.getElementById("canvasHistogram");
const histLegendThresh = document.getElementById("histLegendThresh");
const histThreshNum = document.getElementById("histThreshNum");
const histOtsuNum = document.getElementById("histOtsuNum");

const emptyState = document.getElementById("emptyState");
const singleView = document.getElementById("singleView");
const allView = document.getElementById("allView");
const allGrid = document.getElementById("allGrid");

const canvasGray = document.getElementById("canvasGray");
const canvasSingleOutput = document.getElementById("canvasSingleOutput");
const singleInputTitle = document.getElementById("singleInputTitle");
const singleOutputTitle = document.getElementById("singleOutputTitle");
const singleFormula = document.getElementById("singleFormula");
const singleParamBadge = document.getElementById("singleParamBadge");
const singleCodeContainer = document.getElementById("singleCodeContainer");
const btnDownloadGray = document.getElementById("btnDownloadGray");
const btnDownloadSingle = document.getElementById("btnDownloadSingle");
const btnToggleHsvMode = document.getElementById("btnToggleHsvMode");

const canvasAllGray = document.getElementById("canvasAllGray");
const btnDownloadAllGray = document.getElementById("btnDownloadAllGray");

function getHsvBounds() {
  return {
    lower: [Number(hMinRange.value), Number(sMinRange.value), Number(vMinRange.value)],
    upper: [Number(hMaxRange.value), Number(sMaxRange.value), Number(vMaxRange.value)]
  };
}

function updateHueWindow() {
  const hMin = Number(hMinRange.value);
  const hMax = Number(hMaxRange.value);
  const leftPct = (hMin / 179) * 100;
  const widthPct = Math.max(((hMax - hMin) / 179) * 100, 1.5);
  hueWindow.style.left = `${leftPct.toFixed(2)}%`;
  hueWindow.style.width = `${widthPct.toFixed(2)}%`;
}

function setActiveAlgo(algo) {
  state.algo = algo;
  tabButtons.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.algo === algo);
  });
  updateControlStates();
  processAndRender();
}

function updateControlStates() {
  const algo = state.algo;
  algoDesc.textContent = ALGO_CONFIG[algo].desc;

  const isAdaptive = algo === "adaptive_mean" || algo === "adaptive_gaussian";
  const isHsv = algo === "hsv_inrange";
  const isAll = algo === "all";
  const isGlobal = !isAdaptive && !isHsv;

  globalParams.classList.toggle("hidden", !isGlobal && !isAll);
  adaptiveParams.classList.toggle("hidden", !isAdaptive && !isAll);
  hsvParams.classList.toggle("hidden", !isHsv && !isAll);
  histogramGroup.classList.toggle("hidden", isHsv);

  // Otsu tự tìm ngưỡng nên vô hiệu hóa thanh thresh khi chỉ chọn Otsu
  threshField.classList.toggle("disabled", algo === "otsu");

  // Truncate, To Zero, To Zero Inv không dùng maxval
  const usesMaxval =
    isAll || algo === "binary" || algo === "binary_inv" || algo === "otsu" || isAdaptive;
  maxvalField.classList.toggle("disabled", !usesMaxval);

  btnToggleHsvMode.classList.toggle("hidden", !isHsv);
  btnToggleHsvMode.textContent = state.hsvShowMasked ? "Xem Mask nhị phân" : "Xem ảnh màu đã lọc";
}

function formatParamBadge(algo, thresh, maxval, otsuThresh, blockSize, adaptiveC, hsvBounds) {
  if (algo === "otsu") return `T_Otsu = ${otsuThresh} · maxval = ${maxval}`;
  if (algo === "binary" || algo === "binary_inv") return `thresh = ${thresh} · maxval = ${maxval}`;
  if (algo === "adaptive_mean" || algo === "adaptive_gaussian") {
    return `block_size = ${blockSize} · C = ${adaptiveC} · maxval = ${maxval}`;
  }
  if (algo === "hsv_inrange") {
    return `lower = (${hsvBounds.lower.join(", ")}) · upper = (${hsvBounds.upper.join(", ")})`;
  }
  return `thresh = ${thresh}`;
}

function renderSingleCode() {
  const cfg = ALGO_CONFIG[state.algo];
  if (!cfg || state.algo === "all") return;
  singleCodeContainer.innerHTML = "";
  singleCodeContainer.appendChild(
    createCodeWindow({
      algoKey: state.algo,
      codeMode: state.codeMode,
      compact: false,
      collapsible: false,
      initiallyVisible: state.codeVisible,
      onModeChange: (newMode) => {
        state.codeMode = newMode;
        processAndRender();
      },
      onToggleVisible: (v) => {
        state.codeVisible = v;
      }
    })
  );
}

function processAndRender() {
  if (!state.gray || !state.colorData) return;

  const algo = state.algo;
  const thresh = Number(threshRange.value);
  const maxval = Number(maxvalRange.value);
  const blockSize = Number(blockSizeRange.value);
  const adaptiveC = Number(adaptiveCRange.value);
  const hsvBounds = getHsvBounds();

  emptyState.classList.add("hidden");

  const otsuData = threshOtsu(state.gray, maxval);
  otsuThreshVal.textContent = `T = ${otsuData.bestThresh}`;
  otsuResultBox.classList.toggle("hidden", algo !== "otsu" && algo !== "all");

  if (algo !== "hsv_inrange") {
    const showManualThresh = algo !== "otsu" && algo !== "adaptive_mean" && algo !== "adaptive_gaussian";
    histThreshNum.textContent = String(thresh);
    histOtsuNum.textContent = String(otsuData.bestThresh);
    histLegendThresh.classList.toggle("hidden", !showManualThresh);
    renderHistogram(canvasHistogram, state.gray, thresh, otsuData.bestThresh, showManualThresh);
  }

  if (algo === "all") {
    singleView.classList.add("hidden");
    allView.classList.remove("hidden");
    renderGrayToCanvas(canvasAllGray, state.gray, state.width, state.height);
    renderAllGrid(thresh, maxval, otsuData, blockSize, adaptiveC, hsvBounds);
  } else {
    allView.classList.add("hidden");
    singleView.classList.remove("hidden");

    let title = ALGO_CONFIG[algo].title;

    if (algo === "hsv_inrange") {
      singleInputTitle.textContent = "Input (Ảnh màu RGB gốc)";
      renderRgbaToCanvas(canvasGray, state.colorData.data, state.width, state.height);

      const hsvResult = threshHsvInRange(state.colorData, hsvBounds.lower, hsvBounds.upper);
      if (state.hsvShowMasked) {
        singleOutputTitle.textContent = `Output — ${title} (Ảnh màu đã lọc)`;
        renderRgbaToCanvas(canvasSingleOutput, hsvResult.maskedData, state.width, state.height);
      } else {
        singleOutputTitle.textContent = `Output — ${title} (Mask nhị phân)`;
        renderGrayToCanvas(canvasSingleOutput, hsvResult.mask, state.width, state.height);
      }
    } else {
      singleInputTitle.textContent = "Input (Ảnh xám Grayscale)";
      renderGrayToCanvas(canvasGray, state.gray, state.width, state.height);

      let outputGray;
      if (algo === "binary") outputGray = threshBinary(state.gray, thresh, maxval);
      else if (algo === "binary_inv") outputGray = threshBinaryInv(state.gray, thresh, maxval);
      else if (algo === "trunc") outputGray = threshTrunc(state.gray, thresh);
      else if (algo === "tozero") outputGray = threshToZero(state.gray, thresh);
      else if (algo === "tozero_inv") outputGray = threshToZeroInv(state.gray, thresh);
      else if (algo === "otsu") {
        outputGray = otsuData.result;
        title = `6. Otsu (T = ${otsuData.bestThresh})`;
      } else if (algo === "adaptive_mean") {
        outputGray = threshAdaptiveMean(state.gray, state.width, state.height, maxval, blockSize, adaptiveC);
      } else if (algo === "adaptive_gaussian") {
        outputGray = threshAdaptiveGaussian(state.gray, state.width, state.height, maxval, blockSize, adaptiveC);
      }

      singleOutputTitle.textContent = `Output — ${title}`;
      renderGrayToCanvas(canvasSingleOutput, outputGray, state.width, state.height);
    }

    const cfg = ALGO_CONFIG[algo];
    singleFormula.textContent = cfg.formula;
    singleParamBadge.textContent = formatParamBadge(
      algo,
      thresh,
      maxval,
      otsuData.bestThresh,
      blockSize,
      adaptiveC,
      hsvBounds
    );

    renderSingleCode();
  }
}

function renderAllGrid(thresh, maxval, otsuData, blockSize, adaptiveC, hsvBounds) {
  const hsvRes = threshHsvInRange(state.colorData, hsvBounds.lower, hsvBounds.upper);

  const items = [
    { key: "binary", title: "1. Binary (Nhị phân)", data: threshBinary(state.gray, thresh, maxval) },
    { key: "binary_inv", title: "2. Binary Inverted (Nhị phân đảo)", data: threshBinaryInv(state.gray, thresh, maxval) },
    { key: "trunc", title: "3. Truncate (Cắt ngọn)", data: threshTrunc(state.gray, thresh) },
    { key: "tozero", title: "4. To Zero (Về 0)", data: threshToZero(state.gray, thresh) },
    { key: "tozero_inv", title: "5. To Zero Inverted (Về 0 đảo)", data: threshToZeroInv(state.gray, thresh) },
    { key: "otsu", title: `6. Otsu (T = ${otsuData.bestThresh})`, data: otsuData.result },
    {
      key: "adaptive_mean",
      title: `7. Adaptive Mean (b=${blockSize}, C=${adaptiveC})`,
      data: threshAdaptiveMean(state.gray, state.width, state.height, maxval, blockSize, adaptiveC)
    },
    {
      key: "adaptive_gaussian",
      title: `8. Adaptive Gaussian (b=${blockSize}, C=${adaptiveC})`,
      data: threshAdaptiveGaussian(state.gray, state.width, state.height, maxval, blockSize, adaptiveC)
    },
    {
      key: "hsv_inrange",
      title: "9. HSV & inRange (Mask lọc màu)",
      data: hsvRes.mask
    }
  ];

  const longAlgos = new Set(["otsu", "adaptive_mean", "adaptive_gaussian", "hsv_inrange"]);

  allGrid.innerHTML = "";

  items.forEach((item) => {
    const cfg = ALGO_CONFIG[item.key];
    const card = document.createElement("div");
    card.className = "image-card all-algo-card";

    const header = document.createElement("div");
    header.className = "card-header";

    const h3 = document.createElement("h3");
    h3.textContent = item.title;

    const actions = document.createElement("div");
    actions.className = "card-actions";

    const detailBtn = document.createElement("button");
    detailBtn.type = "button";
    detailBtn.className = "btn btn-sm btn-outline";
    detailBtn.textContent = "Chi tiết";
    detailBtn.addEventListener("click", () => {
      setActiveAlgo(item.key);
      const algoBar = algoTabs.closest(".algo-bar") || algoTabs;
      algoBar.scrollIntoView({ behavior: "smooth", block: "start" });
    });

    const dlBtn = document.createElement("button");
    dlBtn.type = "button";
    dlBtn.className = "btn btn-sm btn-primary";
    dlBtn.textContent = "Tải về";

    actions.appendChild(detailBtn);
    actions.appendChild(dlBtn);
    header.appendChild(h3);
    header.appendChild(actions);

    const wrap = document.createElement("div");
    wrap.className = "canvas-wrap";

    const canvas = document.createElement("canvas");
    renderGrayToCanvas(canvas, item.data, state.width, state.height);

    dlBtn.addEventListener("click", () => {
      downloadCanvas(canvas, `${state.baseName}_${item.key}.png`);
    });

    wrap.appendChild(canvas);

    // Khe hiển thị logic code macOS ở phía trên ảnh kết quả
    const codeSlot = document.createElement("div");
    codeSlot.className = "all-code-slot";

    const formulaLine = document.createElement("div");
    formulaLine.className = "all-card-formula";
    formulaLine.textContent = cfg.formula;

    const codeWin = createCodeWindow({
      algoKey: item.key,
      codeMode: state.codeMode,
      compact: true,
      collapsible: longAlgos.has(item.key),
      initiallyVisible: true,
      onModeChange: (newMode) => {
        state.codeMode = newMode;
        processAndRender();
      }
    });

    codeSlot.appendChild(formulaLine);
    codeSlot.appendChild(codeWin);

    card.appendChild(header);
    card.appendChild(codeSlot);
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
  state.colorData = imageData;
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

  // Nền gradient từ tối sang sáng (mô phỏng chiếu sáng không đều cho Adaptive)
  const grad = ctx.createLinearGradient(0, 0, width, height);
  grad.addColorStop(0, "#1e293b");
  grad.addColorStop(0.5, "#94a3b8");
  grad.addColorStop(1, "#f8fafc");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  // Các khối màu sắc rực rỡ để thử trực tiếp HSV & inRange
  ctx.fillStyle = "#16a34a"; // Xanh lá
  ctx.beginPath();
  ctx.arc(95, 95, 52, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#2563eb"; // Xanh dương
  ctx.fillRect(190, 48, 100, 96);

  ctx.fillStyle = "#dc2626"; // Đỏ
  ctx.beginPath();
  ctx.arc(385, 95, 50, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#eab308"; // Vàng
  ctx.fillRect(50, 195, 110, 70);

  // Khung trắng + chữ tương phản trên vùng chuyển sắc
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(205, 195, 230, 80);

  ctx.fillStyle = "#0f172a";
  ctx.font = "bold 34px sans-serif";
  ctx.fillText("XLA DEMO", 232, 247);

  ctx.fillStyle = "#111827";
  ctx.font = "bold 24px sans-serif";
  ctx.fillText("Adaptive & HSV Thresholding", 55, 325);

  const img = new Image();
  img.onload = () => loadImageFromSource(img, "anh_mau.png");
  img.src = c.toDataURL("image/png");
}

function bindMinMaxPair(minInput, maxInput, minLabel, maxLabel, onChange) {
  minInput.addEventListener("input", () => {
    if (Number(minInput.value) > Number(maxInput.value)) {
      maxInput.value = minInput.value;
    }
    minLabel.textContent = minInput.value;
    maxLabel.textContent = maxInput.value;
    onChange();
  });

  maxInput.addEventListener("input", () => {
    if (Number(maxInput.value) < Number(minInput.value)) {
      minInput.value = maxInput.value;
    }
    minLabel.textContent = minInput.value;
    maxLabel.textContent = maxInput.value;
    onChange();
  });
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
btnUploadTop.addEventListener("click", () => fileInput.click());

tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    setActiveAlgo(btn.dataset.algo);
  });
});

document.querySelectorAll(".btn-sample-chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    const sampleUrl = btn.getAttribute("data-sample");
    const suggestedThresh = btn.getAttribute("data-thresh");
    const suggestedAlgo = btn.getAttribute("data-algo");
    if (suggestedThresh) {
      threshRange.value = suggestedThresh;
      threshVal.textContent = suggestedThresh;
    }
    const img = new Image();
    img.onload = () => {
      const name = sampleUrl.split("/").pop();
      if (suggestedAlgo && ALGO_CONFIG[suggestedAlgo]) {
        state.algo = suggestedAlgo;
        tabButtons.forEach((b) => b.classList.toggle("active", b.dataset.algo === suggestedAlgo));
        updateControlStates();
      }
      loadImageFromSource(img, name);
    };
    img.onerror = () => {
      alert("Không tải được ảnh mẫu. Nếu đang mở trực tiếp file://, hãy chạy qua máy chủ web hoặc GitHub Pages.");
    };
    img.src = sampleUrl;
  });
});

threshRange.addEventListener("input", () => {
  threshVal.textContent = threshRange.value;
  processAndRender();
});

maxvalRange.addEventListener("input", () => {
  maxvalVal.textContent = maxvalRange.value;
  processAndRender();
});

blockSizeRange.addEventListener("input", () => {
  blockSizeVal.textContent = blockSizeRange.value;
  processAndRender();
});

adaptiveCRange.addEventListener("input", () => {
  adaptiveCVal.textContent = adaptiveCRange.value;
  processAndRender();
});

function clearPresetActive() {
  hsvPresetBtns.forEach((b) => b.classList.remove("active"));
}

const onHsvChange = () => {
  clearPresetActive();
  updateHueWindow();
  processAndRender();
};

bindMinMaxPair(hMinRange, hMaxRange, hMinVal, hMaxVal, onHsvChange);
bindMinMaxPair(sMinRange, sMaxRange, sMinVal, sMaxVal, onHsvChange);
bindMinMaxPair(vMinRange, vMaxRange, vMinVal, vMaxVal, onHsvChange);

hsvPresetBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    const preset = HSV_PRESETS[btn.dataset.preset];
    if (!preset) return;
    const [hMin, hMax, sMin, sMax, vMin, vMax] = preset;
    hMinRange.value = hMin;
    hMaxRange.value = hMax;
    sMinRange.value = sMin;
    sMaxRange.value = sMax;
    vMinRange.value = vMin;
    vMaxRange.value = vMax;

    hMinVal.textContent = String(hMin);
    hMaxVal.textContent = String(hMax);
    sMinVal.textContent = String(sMin);
    sMaxVal.textContent = String(sMax);
    vMinVal.textContent = String(vMin);
    vMaxVal.textContent = String(vMax);

    hsvPresetBtns.forEach((b) => b.classList.toggle("active", b === btn));
    updateHueWindow();
    processAndRender();
  });
});

btnToggleHsvMode.addEventListener("click", () => {
  state.hsvShowMasked = !state.hsvShowMasked;
  updateControlStates();
  processAndRender();
});

btnDownloadGray.addEventListener("click", () => {
  if (state.gray) {
    const suffix = state.algo === "hsv_inrange" ? "rgb" : "grayscale";
    downloadCanvas(canvasGray, `${state.baseName}_${suffix}.png`);
  }
});

btnDownloadAllGray.addEventListener("click", () => {
  if (state.gray) downloadCanvas(canvasAllGray, `${state.baseName}_grayscale.png`);
});

btnDownloadSingle.addEventListener("click", () => {
  if (state.gray) downloadCanvas(canvasSingleOutput, `${state.baseName}_${state.algo}.png`);
});

// Khởi tạo ban đầu & tự động tải ảnh mẫu
updateHueWindow();
updateControlStates();
createSampleImage();

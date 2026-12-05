import os
import math
import cv2
import numpy as np


def thresh_binary(img, thresh, maxval=255):
    """Phân ngưỡng nhị phân (Binary): lớn hơn ngưỡng gán maxval, ngược lại 0."""
    height, width = img.shape
    result = np.zeros_like(img)
    for y in range(height):
        for x in range(width):
            pixel_value = img[y, x]
            if pixel_value > thresh:
                result[y, x] = maxval
            else:
                result[y, x] = 0
    return result


def thresh_binary_inv(img, thresh, maxval=255):
    """Phân ngưỡng nhị phân đảo (Binary Inverted): lớn hơn ngưỡng gán 0, ngược lại maxval."""
    height, width = img.shape
    result = np.zeros_like(img)
    for y in range(height):
        for x in range(width):
            pixel_value = img[y, x]
            if pixel_value > thresh:
                result[y, x] = 0
            else:
                result[y, x] = maxval
    return result


def thresh_trunc(img, thresh):
    """Phân ngưỡng cắt ngọn (Truncate): lớn hơn ngưỡng giữ ở mức thresh, ngược lại giữ nguyên."""
    height, width = img.shape
    result = np.zeros_like(img)
    for y in range(height):
        for x in range(width):
            pixel_value = img[y, x]
            if pixel_value > thresh:
                result[y, x] = thresh
            else:
                result[y, x] = pixel_value
    return result


def thresh_tozero(img, thresh):
    """Phân ngưỡng về 0 (To Zero): lớn hơn ngưỡng giữ nguyên, ngược lại gán 0."""
    height, width = img.shape
    result = np.zeros_like(img)
    for y in range(height):
        for x in range(width):
            pixel_value = img[y, x]
            if pixel_value > thresh:
                result[y, x] = pixel_value
            else:
                result[y, x] = 0
    return result


def thresh_tozero_inv(img, thresh):
    """Phân ngưỡng về 0 đảo (To Zero Inverted): lớn hơn ngưỡng gán 0, ngược lại giữ nguyên."""
    height, width = img.shape
    result = np.zeros_like(img)
    for y in range(height):
        for x in range(width):
            pixel_value = img[y, x]
            if pixel_value > thresh:
                result[y, x] = 0
            else:
                result[y, x] = pixel_value
    return result


def thresh_otsu(img, maxval=255):
    """Phân ngưỡng tự động Otsu: tối đa hóa phương sai giữa 2 lớp và trả về (ngưỡng, ảnh nhị phân)."""
    height, width = img.shape

    # Bước 1: Tự tính histogram mức xám [0..255] bằng vòng lặp for
    hist = [0] * 256
    for y in range(height):
        for x in range(width):
            hist[int(img[y, x])] += 1

    # Bước 2: Tính tổng số pixel và tổng trọng số mức xám toàn ảnh
    total_pixels = height * width
    total_sum = 0
    for i in range(256):
        total_sum += i * hist[i]

    # Bước 3: Duyệt mọi ngưỡng ứng viên t từ 0..255 để tìm phương sai giữa 2 lớp lớn nhất
    w0_count = 0
    sum0 = 0
    max_var = -1.0
    best_thresh = 0

    for t in range(256):
        w0_count += hist[t]
        if w0_count == 0:
            continue
        w1_count = total_pixels - w0_count
        if w1_count == 0:
            break

        sum0 += t * hist[t]
        w0 = w0_count / total_pixels
        w1 = w1_count / total_pixels
        mu0 = sum0 / w0_count
        mu1 = (total_sum - sum0) / w1_count

        between_var = w0 * w1 * (mu0 - mu1) ** 2
        if between_var > max_var:
            max_var = between_var
            best_thresh = t

    # Bước 4: Áp dụng ngưỡng tối ưu vừa tìm được bằng hàm thresh_binary
    result = thresh_binary(img, best_thresh, maxval)
    return best_thresh, result


def thresh_adaptive_mean(img, maxval=255, block_size=11, c=2):
    """Phân ngưỡng thích nghi theo trung bình cục bộ (Adaptive Mean) dùng vòng lặp for."""
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size phải là số lẻ >= 3")

    height, width = img.shape
    half = block_size // 2
    temp = np.zeros((height, width), dtype=np.float64)
    result = np.zeros_like(img)

    # Lượt 1: Tính trung bình theo chiều ngang với biên lặp (BORDER_REPLICATE)
    for y in range(height):
        for x in range(width):
            row_sum = 0.0
            for dx in range(-half, half + 1):
                nx = min(max(x + dx, 0), width - 1)
                row_sum += float(img[y, nx])
            temp[y, x] = row_sum / block_size

    # Lượt 2: Tính trung bình theo chiều dọc và so sánh ngưỡng cục bộ
    for y in range(height):
        for x in range(width):
            col_sum = 0.0
            for dy in range(-half, half + 1):
                ny = min(max(y + dy, 0), height - 1)
                col_sum += temp[ny, x]
            local_mean = col_sum / block_size
            local_thresh = local_mean - c
            result[y, x] = maxval if img[y, x] > local_thresh else 0

    return result


def thresh_adaptive_gaussian(img, maxval=255, block_size=11, c=2):
    """Phân ngưỡng thích nghi theo trọng số Gauss cục bộ (Adaptive Gaussian) dùng vòng lặp for."""
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size phải là số lẻ >= 3")

    height, width = img.shape
    half = block_size // 2

    # Tự tạo kernel Gauss 1D theo công thức chuẩn của OpenCV
    sigma = 0.3 * ((block_size - 1) * 0.5 - 1) + 0.8
    kernel = []
    weight_sum = 0.0
    for k in range(-half, half + 1):
        w = math.exp(-(k * k) / (2.0 * sigma * sigma))
        kernel.append(w)
        weight_sum += w
    for i in range(block_size):
        kernel[i] /= weight_sum

    temp = np.zeros((height, width), dtype=np.float64)
    result = np.zeros_like(img)

    # Lượt 1: Tích chập Gauss theo chiều ngang
    for y in range(height):
        for x in range(width):
            acc = 0.0
            for idx, dx in enumerate(range(-half, half + 1)):
                nx = min(max(x + dx, 0), width - 1)
                acc += float(img[y, nx]) * kernel[idx]
            temp[y, x] = acc

    # Lượt 2: Tích chập Gauss theo chiều dọc và phân ngưỡng cục bộ
    for y in range(height):
        for x in range(width):
            local_gauss = 0.0
            for idx, dy in enumerate(range(-half, half + 1)):
                ny = min(max(y + dy, 0), height - 1)
                local_gauss += temp[ny, x] * kernel[idx]
            local_thresh = local_gauss - c
            result[y, x] = maxval if img[y, x] > local_thresh else 0

    return result


def bgr_to_hsv(img_bgr):
    """Chuyển đổi ảnh màu BGR sang không gian màu HSV chuẩn OpenCV (H: 0..179, S/V: 0..255)."""
    height, width, _ = img_bgr.shape
    hsv = np.zeros((height, width, 3), dtype=np.uint8)

    for y in range(height):
        for x in range(width):
            b = int(img_bgr[y, x, 0]) / 255.0
            g = int(img_bgr[y, x, 1]) / 255.0
            r = int(img_bgr[y, x, 2]) / 255.0

            c_max = max(r, g, b)
            c_min = min(r, g, b)
            delta = c_max - c_min

            if delta == 0.0:
                h_deg = 0.0
            elif c_max == r:
                h_deg = 60.0 * ((g - b) / delta)
            elif c_max == g:
                h_deg = 60.0 * ((b - r) / delta + 2.0)
            else:
                h_deg = 60.0 * ((r - g) / delta + 4.0)

            if h_deg < 0.0:
                h_deg += 360.0

            h = int(round(h_deg / 2.0)) % 180
            s = 0 if c_max == 0.0 else int(round((delta / c_max) * 255.0))
            v = int(round(c_max * 255.0))

            hsv[y, x, 0] = h
            hsv[y, x, 1] = s
            hsv[y, x, 2] = v

    return hsv


def thresh_hsv_inrange(img_bgr, lower_hsv, upper_hsv):
    """Lọc màu theo dải ngưỡng trong không gian HSV bằng vòng lặp for, trả về mask nhị phân."""
    hsv = bgr_to_hsv(img_bgr)
    height, width, _ = hsv.shape
    mask = np.zeros((height, width), dtype=np.uint8)

    h_min, s_min, v_min = lower_hsv
    h_max, s_max, v_max = upper_hsv

    for y in range(height):
        for x in range(width):
            h = int(hsv[y, x, 0])
            s = int(hsv[y, x, 1])
            v = int(hsv[y, x, 2])

            if (h_min <= h <= h_max) and (s_min <= s <= s_max) and (v_min <= v <= v_max):
                mask[y, x] = 255
            else:
                mask[y, x] = 0

    return mask


if __name__ == "__main__":
    img_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qr.jpg")
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None or img_bgr is None:
        raise FileNotFoundError("Không tìm thấy file ảnh! Kiểm tra lại tên file hoặc đường dẫn.")

    thresh = 127
    maxval = 255

    res_binary = thresh_binary(img, thresh, maxval)
    res_binary_inv = thresh_binary_inv(img, thresh, maxval)
    res_trunc = thresh_trunc(img, thresh)
    res_tozero = thresh_tozero(img, thresh)
    res_tozero_inv = thresh_tozero_inv(img, thresh)
    otsu_t, res_otsu = thresh_otsu(img, maxval)
    res_adapt_mean = thresh_adaptive_mean(img, maxval, block_size=15, c=5)
    res_adapt_gauss = thresh_adaptive_gaussian(img, maxval, block_size=15, c=5)
    res_hsv_mask = thresh_hsv_inrange(img_bgr, (35, 50, 50), (85, 255, 255))

    print(f"Ngưỡng Otsu tự động tìm được: {otsu_t}")

    cv2.imshow("Anh xam goc", img)
    cv2.imshow("1. Binary", res_binary)
    cv2.imshow("2. Binary Inverted", res_binary_inv)
    cv2.imshow("3. Truncate", res_trunc)
    cv2.imshow("4. To Zero", res_tozero)
    cv2.imshow("5. To Zero Inverted", res_tozero_inv)
    cv2.imshow(f"6. Otsu (T={otsu_t})", res_otsu)
    cv2.imshow("7. Adaptive Mean", res_adapt_mean)
    cv2.imshow("8. Adaptive Gaussian", res_adapt_gauss)
    cv2.imshow("9. HSV inRange Mask", res_hsv_mask)

    cv2.waitKey(0)           # Giữ cửa sổ mở cho đến khi bấm phím bất kỳ
    cv2.destroyAllWindows()  # Đóng tất cả cửa sổ sau khi bấm phím

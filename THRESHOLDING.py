import os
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


if __name__ == "__main__":
    img_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qr.jpg")
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError("Không tìm thấy file ảnh! Kiểm tra lại tên file hoặc đường dẫn.")

    thresh = 127
    maxval = 255

    res_binary = thresh_binary(img, thresh, maxval)
    res_binary_inv = thresh_binary_inv(img, thresh, maxval)
    res_trunc = thresh_trunc(img, thresh)
    res_tozero = thresh_tozero(img, thresh)
    res_tozero_inv = thresh_tozero_inv(img, thresh)
    otsu_t, res_otsu = thresh_otsu(img, maxval)

    print(f"Ngưỡng Otsu tự động tìm được: {otsu_t}")

    cv2.imshow("Anh xam goc", img)
    cv2.imshow("1. Binary", res_binary)
    cv2.imshow("2. Binary Inverted", res_binary_inv)
    cv2.imshow("3. Truncate", res_trunc)
    cv2.imshow("4. To Zero", res_tozero)
    cv2.imshow("5. To Zero Inverted", res_tozero_inv)
    cv2.imshow(f"6. Otsu (T={otsu_t})", res_otsu)

    cv2.waitKey(0)           # Giữ cửa sổ mở cho đến khi bấm phím bất kỳ
    cv2.destroyAllWindows()  # Đóng tất cả cửa sổ sau khi bấm phím

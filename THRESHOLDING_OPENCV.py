import os
import cv2
import numpy as np


def thresh_binary(img, thresh, maxval=255):
    """Phân ngưỡng nhị phân (Binary): lớn hơn ngưỡng gán maxval, ngược lại 0."""
    _, result = cv2.threshold(img, thresh, maxval, cv2.THRESH_BINARY)
    return result


def thresh_binary_inv(img, thresh, maxval=255):
    """Phân ngưỡng nhị phân đảo (Binary Inverted): lớn hơn ngưỡng gán 0, ngược lại maxval."""
    _, result = cv2.threshold(img, thresh, maxval, cv2.THRESH_BINARY_INV)
    return result


def thresh_trunc(img, thresh):
    """Phân ngưỡng cắt ngọn (Truncate): lớn hơn ngưỡng giữ ở mức thresh, ngược lại giữ nguyên."""
    _, result = cv2.threshold(img, thresh, 255, cv2.THRESH_TRUNC)
    return result


def thresh_tozero(img, thresh):
    """Phân ngưỡng về 0 (To Zero): lớn hơn ngưỡng giữ nguyên, ngược lại gán 0."""
    _, result = cv2.threshold(img, thresh, 255, cv2.THRESH_TOZERO)
    return result


def thresh_tozero_inv(img, thresh):
    """Phân ngưỡng về 0 đảo (To Zero Inverted): lớn hơn ngưỡng gán 0, ngược lại giữ nguyên."""
    _, result = cv2.threshold(img, thresh, 255, cv2.THRESH_TOZERO_INV)
    return result


def thresh_otsu(img, maxval=255):
    """Phân ngưỡng tự động Otsu: tối đa hóa phương sai giữa 2 lớp và trả về (ngưỡng, ảnh nhị phân)."""
    best_thresh, result = cv2.threshold(img, 0, maxval, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return int(best_thresh), result


def thresh_adaptive_mean(img, maxval=255, block_size=11, c=2):
    """Phân ngưỡng thích nghi theo trung bình cục bộ (Adaptive Mean) dùng OpenCV."""
    return cv2.adaptiveThreshold(
        img, maxval, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block_size, c
    )


def thresh_adaptive_gaussian(img, maxval=255, block_size=11, c=2):
    """Phân ngưỡng thích nghi theo trọng số Gauss cục bộ (Adaptive Gaussian) dùng OpenCV."""
    return cv2.adaptiveThreshold(
        img, maxval, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, c
    )


def thresh_hsv_inrange(img_bgr, lower_hsv, upper_hsv):
    """Lọc màu theo dải ngưỡng trong không gian HSV dùng OpenCV cv2.cvtColor và cv2.inRange."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array(lower_hsv, dtype=np.uint8)
    upper = np.array(upper_hsv, dtype=np.uint8)
    return cv2.inRange(hsv, lower, upper)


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

    print(f"Ngưỡng Otsu tự động tìm được (OpenCV): {otsu_t}")

    cv2.imshow("Anh xam goc", img)
    cv2.imshow("1. Binary (OpenCV)", res_binary)
    cv2.imshow("2. Binary Inverted (OpenCV)", res_binary_inv)
    cv2.imshow("3. Truncate (OpenCV)", res_trunc)
    cv2.imshow("4. To Zero (OpenCV)", res_tozero)
    cv2.imshow("5. To Zero Inverted (OpenCV)", res_tozero_inv)
    cv2.imshow(f"6. Otsu OpenCV (T={otsu_t})", res_otsu)
    cv2.imshow("7. Adaptive Mean (OpenCV)", res_adapt_mean)
    cv2.imshow("8. Adaptive Gaussian (OpenCV)", res_adapt_gauss)
    cv2.imshow("9. HSV inRange Mask (OpenCV)", res_hsv_mask)

    cv2.waitKey(0)           # Giữ cửa sổ mở cho đến khi bấm phím bất kỳ
    cv2.destroyAllWindows()  # Đóng tất cả cửa sổ sau khi bấm phím

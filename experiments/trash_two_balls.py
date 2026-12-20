import cv2
import numpy as np


def detect_trash(frame, left=None, right=None):
    """
    检测车前障碍物。两套并行检测:
      A) 荧光黄绿球 - HSV 颜色过滤
      B) 普通(非荧光)球 - 高通滤波 + 低饱和 + 排除蓝色
    任一检测到即返回 True。
    """
    debug = frame.copy()
    h, w = frame.shape[:2]

    # ============ 共享预处理 ============
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # ============ 共享 ROI(梯形,模拟车前透视视野) ============
    vertices = np.array([[
        (int(0.34 * w), 0),
        (int(0.66 * w), 0),
        (int(1.0  * w), int(1.0 * h)),
        (0,             int(1.0 * h))
    ]], dtype=np.int32)
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi_mask, vertices, 255)

    # 如果传入了车道线,把它们从 ROI 里挖掉(给检测器 A 用,防止荧光胶带误报)
    line_thickness = 20
    if left is not None:
        cv2.line(roi_mask, (left[0],  left[1]),  (left[2],  left[3]),  0, line_thickness)
    if right is not None:
        cv2.line(roi_mask, (right[0], right[1]), (right[2], right[3]), 0, line_thickness)

    # =========================================================
    # 检测器 A:荧光黄绿球(HSV 颜色过滤)
    # =========================================================
    # 荧光黄绿在 OpenCV HSV 里 H 大约 30-65,饱和度和亮度都很高
    lower_fluor = np.array([30, 100, 150])
    upper_fluor = np.array([65, 255, 255])
    mask_A = cv2.inRange(hsv, lower_fluor, upper_fluor)

    # 形态学清理
    kernel_A = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_A = cv2.morphologyEx(mask_A, cv2.MORPH_OPEN,  kernel_A, iterations=1)
    mask_A = cv2.morphologyEx(mask_A, cv2.MORPH_CLOSE, kernel_A, iterations=2)

    # 限定到 ROI(并且已经挖掉了车道线)
    mask_A = cv2.bitwise_and(mask_A, roi_mask)

    contours_A, _ = cv2.findContours(mask_A, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found_A = False
    best_A, best_area_A = None, 0
    for cnt in contours_A:
        area = cv2.contourArea(cnt)
        if area < 300 or area > 0.4 * h * w:
            continue
        # circularity 验证是圆形,挡掉万一漏进来的胶带条
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity < 0.5:
            continue
        if area > best_area_A:
            best_area_A = area
            best_A = cnt

    if best_A is not None:
        found_A = True
        (cx, cy), radius = cv2.minEnclosingCircle(best_A)
        cv2.circle(debug, (int(cx), int(cy)), int(radius), (0, 255, 255), 3)  # 黄色圆
        cv2.putText(debug, "FLUOR BALL",
                    (int(cx - radius), max(int(cy - radius - 10), 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # =========================================================
    # 检测器 B:普通球(高通滤波 + 低饱和 + 排除蓝色)
    # =========================================================
    background = cv2.GaussianBlur(gray, (151, 151), 0)
    diff = cv2.subtract(gray, background)
    _, mask_B = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

    low_sat = cv2.inRange(hsv, (0, 0, 0), (180, 80, 255))
    mask_B = cv2.bitwise_and(mask_B, low_sat)

    blue_mask = cv2.inRange(hsv, (90, 80, 50), (130, 255, 255))
    mask_B = cv2.bitwise_and(mask_B, cv2.bitwise_not(blue_mask))

    kernel_B_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_B = cv2.morphologyEx(mask_B, cv2.MORPH_OPEN, kernel_B_small, iterations=1)
    kernel_B_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    mask_B = cv2.morphologyEx(mask_B, cv2.MORPH_CLOSE, kernel_B_big, iterations=2)

    mask_B = cv2.bitwise_and(mask_B, roi_mask)

    contours_B, _ = cv2.findContours(mask_B, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found_B = False
    best_B, best_area_B = None, 0
    for cnt in contours_B:
        area = cv2.contourArea(cnt)
        if 500 < area < 0.25 * h * w:
            if area > best_area_B:
                best_area_B = area
                best_B = cnt

    if best_B is not None:
        found_B = True
        x, y, rw, rh = cv2.boundingRect(best_B)
        cv2.rectangle(debug, (x, y), (x + rw, y + rh), (0, 165, 255), 3)  # 橙色框
        cv2.putText(debug, f"BALL a={int(best_area_B)}",
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

    # =========================================================
    # 合并结果
    # =========================================================
    trash_exists = found_A or found_B
    mask_combined = cv2.bitwise_or(mask_A, mask_B)

    return trash_exists, debug, mask_combined

obstacle = cv2.imread('3434.jpg')
trash_exists, debug, mask = detect_trash(obstacle)
cv2.imshow("debug", debug)
cv2.imshow("mask", mask)
cv2.waitKey(0)
cv2.destroyAllWindows()
print(trash_exists)

import cv2
import numpy as np


def detect_trash(frame):
    """
    检测画面里有没有白色纸团（垃圾）
    思路：找"比周围明显亮的局部白色区域"
    """
    debug = frame.copy()
    h, w = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 第1步：用一个超大的模糊核来估算"局部背景亮度"
    # 这相当于：把每个像素周围一大圈的平均亮度算出来
    # 纸团周围的平均亮度 = 地面亮度
    background = cv2.GaussianBlur(gray, (151, 151), 0)

    # 第2步：算"局部对比" = 当前像素 - 周围平均
    # 纸团：自己很亮，周围地面没那么亮 → 差值大
    # 地面：自己和周围差不多亮 → 差值小
    diff = cv2.subtract(gray, background)

    # 第3步：差值 > 25 的像素认为是"局部突出的亮区"
    _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

    # 第4步：再加一层颜色约束：必须是白色/浅色（饱和度低）
    # 这样能排除黄色、红色等鲜艳的亮物
    low_sat = cv2.inRange(hsv, (0, 0, 0), (180, 80, 255))
    mask = cv2.bitwise_and(mask, low_sat)

    # 第5步：排除蓝色胶带
    blue_mask = cv2.inRange(hsv, (90, 80, 50), (130, 255, 255))
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(blue_mask))

    # 第6步：形态学清理
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    kernel_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_big, iterations=2)

    # 第7步：只看下方 80%
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(roi_mask, (0, int(0.20 * h)), (w, h), 255, -1)
    mask = cv2.bitwise_and(mask, roi_mask)

    # 第8步：找轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    trash_exists = False
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 500 < area < 0.25 * h * w:
            trash_exists = True
            x, y, rw, rh = cv2.boundingRect(cnt)
            cv2.rectangle(debug, (x, y), (x + rw, y + rh), (0, 165, 255), 3)
            cv2.putText(debug, f"TRASH a={int(area)}", (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            break

    return trash_exists, debug, mask


if __name__ == "__main__":
    image_path = "3434.jpg"

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"读不到图片: {image_path}")
        exit()

    trash_exists, debug, mask = detect_trash(frame)

    print("=" * 40)
    print(f"检测结果: {'✅ 有垃圾' if trash_exists else '❌ 没垃圾'}")
    print("=" * 40)

    scale = 0.4
    cv2.imshow("Original", cv2.resize(frame, None, fx=scale, fy=scale))
    cv2.imshow("Detection Result", cv2.resize(debug, None, fx=scale, fy=scale))
    cv2.imshow("Mask", cv2.resize(mask, None, fx=scale, fy=scale))

    print("\n按任意键关闭窗口...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

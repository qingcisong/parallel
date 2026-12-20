import cv2
import numpy as np


def detect_trash(frame):
    """
    检测画面里有没有白色纸团（垃圾）
    返回: (是否有垃圾, 标注好的画面, mask)
    """
    debug = frame.copy()
    h, w = frame.shape[:2]

    # 第1步：转 HSV，抠出白色像素
    # V > 190（够亮），S < 80（颜色不鲜艳，接近白/灰）
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, (0, 0, 160), (180, 80, 255))

    # 第2步：把蓝色胶带排除掉，避免误判
    blue_mask = cv2.inRange(hsv, (90, 80, 50), (130, 255, 255))
    white_mask = cv2.bitwise_and(white_mask, cv2.bitwise_not(blue_mask))

    # 第3步：形态学清理
    # 开运算：去掉地面上零碎的小亮点
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    # 闭运算：把纸团褶皱里的小洞填上，让它变成实心一坨
    kernel_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_big, iterations=2)

    # 第4步：只看画面下方 80%（去掉顶部远景干扰）
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(roi_mask, (0, int(0.20 * h)), (w, h), 255, -1)
    mask = cv2.bitwise_and(mask, roi_mask)

    # 第5步：找轮廓，看有没有面积够大的白块
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    trash_exists = False
    for cnt in contours:
        area = cv2.contourArea(cnt)
        # 面积 > 500 像素就认为是垃圾
        if 500 < area <0.25*h*w:
            trash_exists = True
            x, y, rw, rh = cv2.boundingRect(cnt)
            cv2.rectangle(debug, (x, y), (x + rw, y + rh), (0, 165, 255), 3)
            cv2.putText(debug, f"TRASH a={int(area)}", (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            break  # 找到一个就够了

    return trash_exists, debug, mask


if __name__ == "__main__":
    # ====== 在这里改图片名字 ======
    image_path = "3434.jpg"
    # ============================

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"读不到图片: {image_path}")
        print("确认图片和这个 .py 文件在同一目录")
        exit()

    trash_exists, debug, mask = detect_trash(frame)

    # 打印结果
    print("=" * 40)
    print(f"检测结果: {'✅ 有垃圾' if trash_exists else '❌ 没垃圾'}")
    print("=" * 40)

    # 显示画面（缩小到 40% 避免太大）
    scale = 0.4
    cv2.imshow("Original", cv2.resize(frame, None, fx=scale, fy=scale))
    cv2.imshow("Detection Result", cv2.resize(debug, None, fx=scale, fy=scale))
    cv2.imshow("Mask (white = detected white area)", cv2.resize(mask, None, fx=scale, fy=scale))

    print("\n按任意键关闭窗口...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

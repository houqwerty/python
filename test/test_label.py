import cv2
import numpy as np
import os
def generate_label(file_path
                   # , output_path
                   ):
    print(file_path)
    image = cv2.imread(file_path)
    # print("file:" + output_path)
    if image is None:
        print("无法加载图像")
    else:
        output = image.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_blurred = cv2.GaussianBlur(gray, (5, 5), 2)
        circles = cv2.HoughCircles(
            gray_blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=100,
            param1=40,
            param2=20,
            minRadius=40,
            maxRadius=60
        )
        if circles is not None:
        # 将圆的坐标和半径转换为整数
            circles = np.round(circles[0, :]).astype("int")
            for [x,y,r] in circles:
            # [x, y, r] = circles[0]
                cv2.circle(output, (x, y), r, (255, 0, 255), 4)
                cv2.circle(output, (x, y), 2, (0, 0, 255), 3)
            cv2.imshow("output", output)
            key = cv2.waitKey(0)
            return circles
        else:
            # cv2.imwrite(output_path, output)
            # print(output_path)
            cv2.imshow("output", output)
            key = cv2.waitKey(0)
            return [0.0, 0.0, 0.0, False]
if __name__ == "__main__":
    print(generate_label(r"E:\projects\python\tools\test_50ms_5000\event_frame_36.png"))
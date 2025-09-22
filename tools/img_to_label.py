import os
import cv2
import numpy as np
def generate_label(file_name ,input_path, output_path):
    K = np.array([[1680.1, 0.0, 662.7589],
                  [0.0, 1680.5, 340.5997],
                  [0.0, 0.0, 1.0]])
    # 畸变系数 (Distortion Coefficients) [k1, k2, p1, p2]
    dist_coeffs = np.array([-0.0851, 0.3350, 0.0, 0.0])
    input_path = os.path.join(input_path, file_name)
    image = cv2.imread(input_path)
    image = cv2.undistort(image, K, dist_coeffs, None, None)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    output = image.copy()
    if len(output.shape) > 2:  # If the image has more than one channel (RGB)
        output = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)
    gray_blurred = cv2.GaussianBlur(output, (5, 5), 2)
    circles = cv2.HoughCircles(
        gray_blurred,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=50,
        param1=30,
        param2=15,
        minRadius=5,
        maxRadius=12
    )
    output_path = os.path.join(output_path, file_name)
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        [x,y,r] = circles[0]
        [dx, dy, dr] = [512, 276, 9]
        for [tx,ty,tr] in circles:
            # if ty < y:
            #     [x,y,r] = [tx, ty, tr]
            if abs(tx - dx) < abs(x - dx) and abs(ty - dy) < abs(y - dy):
                [x, y, r] = [tx, ty, tr]
        # [x,y,r] = circles[1]
        # [x,y,r] = [512, 276, 9]
        # print(circles.size)
        # 将圆的坐标和半径转换为整数610, 388, 7
        cv2.circle(output, (x, y), r, (255, 0, 255), 4)
        cv2.circle(output, (x, y), 2, (0, 0, 255), 3)
        cv2.imshow("test", output)
        key = cv2.waitKey(0)

        cv2.imwrite(output_path, output)
        return [x, y, r, True]
    else:
        cv2.imwrite(output_path, output)
        cv2.imshow("test", output)
        key = cv2.waitKey(0)

        return [0.0, 0.0, 0.0, False]
if __name__ == "__main__":
    input_dir = r"E:\projects\python\tools\test_50ms_5000"
    output_dir = r"E:\projects\python\tools\test_50ms_5000_label"
    label_filename = "label.txt"
    label_filename = os.path.join(output_dir, label_filename)
    idx = 1430
    # with open(label_filename, "a+") as f:
    #     for idx in range(1080, 1577):
    file_name = f"event_frame_{idx}.png"
    label =  generate_label(file_name, input_dir, output_dir)
    print(str(idx) + ":" +  str(label))
    #         f.write(str(idx) + ":" + str(label) + "\n")


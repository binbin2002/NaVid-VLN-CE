import cv2
import numpy as np
from agent_navid import NaVid_Agent

# 准备单张RGB图像（HWC, uint8, BGR->RGB）
img_bgr = cv2.imread("test.jpg")
assert img_bgr is not None, "图片路径错误"
rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

print("RGB shape:", rgb.shape)  # 应为 (H, W, 3)

# 伪造 observations 和 info
observations = {
    "rgb": rgb,
    "instruction": {"text": "Go to the washroom and stop at the door."}
}
info = {
    "top_down_map_vlnce": np.zeros((200, 200, 3), dtype=np.uint8)  # 若不需要地图，可直接 require_map=False
}


model_path="/media/yang/T7/navid/model_zoo/navid-7b-full-224-video-fps-1-grid-2-r2r-rxr-training-split"
result_path="./results"

# 初始化代理（不需要地图可视化时设为 False）
agent = NaVid_Agent(model_path, result_path, require_map=False)

# 单步执行（单张图）
out = agent.act(observations, info, episode_id="single_image_test")
print("Pred action:", out)
#!/usr/bin/env python3
import rospy
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2
import numpy as np
from agent_navid import NaVid_Agent
from nav_msgs.msg import Odometry
import math

class NaVidRosNode:
    def __init__(self, model_path, result_path, require_map=False, image_topic="/camera/rgb/image_raw",odom_topic="/Odometry"): 
        self.bridge = CvBridge()
        self.agent = NaVid_Agent(model_path, result_path, require_map=require_map)
        self.episode_id = "ros_stream"
        self.last_action = {"action": 0}
        self.prompt_template = rospy.get_param("~prompt_template", " Imagine you are a robot programmed for navigation tasks. You have been given a video of historical observations and an image of the current observation <image>. Your assigned task is: '{}'. Analyze this series of images to decide your next move, which could involve turning left or right by a specific degree or moving forward a certain distance.")
        self.instruction = rospy.get_param("~instruction", " Imagine you are a robot programmed for navigation tasks. You have been given a video of historical observations and an image of the current observation <image>. Your assigned task is: go to the blue box, turn right and go to the open door.. Analyze this series of images to decide your next move, which could involve turning left or right by a specific degree or moving forward a certain distance.")

       
        # 历史帧窗口长度，0 表示不裁剪（保留全部历史）
        self.max_history = rospy.get_param("~max_history", 32)

        self.require_map = require_map
        self.sub = rospy.Subscriber(image_topic, Image, self.image_cb, queue_size=1)
        # 发布速度的 publisher
        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=10)
        
        # 速度与执行时长参数（可通过 rosparam 调整）
        self.forward_speed = rospy.get_param("~forward_speed", 0.2)   # m/s
        self.turn_speed = rospy.get_param("~turn_speed", 0.2)         # rad/s
        self.move_duration = rospy.get_param("~move_duration", 1.0)   # s
        self.forward_step = rospy.get_param("~forward_step", 0.25)      # m，每步前进距离
        self.turn_step_deg = rospy.get_param("~turn_step_deg", 15.0)    # deg，每步转角
        self.max_cmd_time = rospy.get_param("~max_cmd_time", 100.0)       # s，单步最大执行时间
    

          # 订阅里程计
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_yaw = 0.0
        self.has_odom = False
        self.is_busy = False  # 是否正在执行一次动作
        self.odom_sub = rospy.Subscriber(odom_topic, Odometry, self.odom_cb, queue_size=50)


    def image_cb(self, msg: Image):
        if self.is_busy:
            return
        # ROS Image -> OpenCV BGR -> RGB np.uint8
        bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        
        # resize 图片
        rgb = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_AREA)
        # 规范化为连续 uint8 HWC
        # rgb = np.ascontiguousarray(rgb, dtype=np.uint8)

        # # 严格校验
        # if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        #     rospy.logerr(f"Invalid RGB ndim/shape: type={type(rgb)}, shape={getattr(rgb, 'shape', None)}")
        #     return

        # 打印新获得到的图片
        rospy.loginfo(f"Received image of shape: {rgb.shape}")

        # 在调用 act 前可控历史窗口大小（裁剪 agent.rgb_list）
        if self.max_history and self.max_history > 0:
            # 仅保留最近 max_history-1 帧，当前帧会在 act 内追加
            if len(self.agent.rgb_list) > self.max_history - 1:
                self.agent.rgb_list = self.agent.rgb_list[-(self.max_history - 1):]
                # 同步清空已缓存的视频张量，避免历史错配引发 1D 形状错误
                if hasattr(self.agent, "history_rgb_tensor"):
                        self.agent.history_rgb_tensor = None
                
        observations = {
            "rgb": rgb,
            "instruction": {"text": self.instruction}
        }
        # 若不使用地图，可给一个占位；使用地图时需从另一个话题或环境生成
        info = {"top_down_map_vlnce": np.zeros((rgb.shape[0], rgb.shape[1], 3), dtype=np.uint8)}

        try:
            self.is_busy = True  # 标记忙碌，直到本次运动结束
            rospy.loginfo(rgb.shape)
            action = self.agent.act(observations, info, episode_id=self.episode_id)
            self.last_action = action
            rospy.loginfo(f"NaVid action: {action}")
            self.send_cmd(action.get("action", 0))

        except Exception as e:
            rospy.logerr(f"NaVid act failed: {e}")
            self.send_cmd(0)  # 失败时停止
        finally:
            self.is_busy = False  # 标记空闲

    def odom_cb(self, msg: Odometry):
        self.odom_x = msg.pose.pose.position.x
        self.odom_y = msg.pose.pose.position.y
        # 计算航向角 yaw
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.odom_yaw = math.atan2(siny_cosp, cosy_cosp)
        self.has_odom = True
    

    
    def angle_diff(self, a, b):
        """计算两个角度的差值，结果在 [-pi, pi] 范围内"""
        return math.atan2(math.sin(a - b), math.cos(a - b))
    
    def send_cmd(self, action_code: int):
        """
        0 → STOP：线速度/角速度都为 0
        1 → MOVE_FORWARD：前进 0.25 m
        2 → TURN_LEFT：左转 30°
        3 → TURN_RIGHT：右转 30°
        """
        # STOP 直接停
        if action_code == 0:
            self.cmd_pub.publish(Twist())
            return

        # 无里程计可用，回退到定时控制，
        if not self.has_odom:
            rospy.logwarn_throttle(2.0, "No odometry yet, fallback to time-based control.")
            twist = Twist()
            if action_code == 1:
                twist.linear.x = self.forward_speed
            elif action_code == 2:
                twist.angular.z = self.turn_speed
            elif action_code == 3:
                twist.angular.z = -self.turn_speed
            start = rospy.Time.now()
            rate = rospy.Rate(10)
            while (rospy.Time.now() - start).to_sec() < self.move_duration and not rospy.is_shutdown():
                self.cmd_pub.publish(twist)
                rate.sleep()
            self.cmd_pub.publish(Twist())
            return

        # 里程计驱动
        rate = rospy.Rate(10)
        twist = Twist()
        start_time = rospy.Time.now()

        if action_code == 1:
            # 前进 until Δs >= forward_step
            x0, y0 = self.odom_x, self.odom_y
            twist.linear.x = self.forward_speed
            while not rospy.is_shutdown():
                dx = self.odom_x - x0
                dy = self.odom_y - y0
                dist = math.hypot(dx, dy)
                if dist >= self.forward_step:
                    break
                if (rospy.Time.now() - start_time).to_sec() > self.max_cmd_time:
                    rospy.logwarn("Forward timeout, stopping.")
                    break
                self.cmd_pub.publish(twist)
                rate.sleep()

        elif action_code in (2, 3):
            # 旋转 until |Δyaw| >= turn_step_rad
            sign = +1.0 if action_code == 2 else -1.0
            target_delta = math.radians(self.turn_step_deg)
            yaw0 = self.odom_yaw
            twist.angular.z = sign * self.turn_speed
            while not rospy.is_shutdown():
                dyaw = self.angle_diff(self.odom_yaw, yaw0)
                if abs(dyaw) >= target_delta:
                    break
                if (rospy.Time.now() - start_time).to_sec() > self.max_cmd_time:
                    rospy.logwarn("Turn timeout, stopping.")
                    break
                self.cmd_pub.publish(twist)
                rate.sleep()

        else:
            rospy.logwarn(f"Unknown action_code {action_code}, stopping.")

        # 停止
        self.cmd_pub.publish(Twist())
    



def main():
    print("Starting NaVid ROS Node...")

    rospy.init_node("navid_ros_node")
    model_path="/home/yang/VLN/navid_ws/NaVid-VLN-CE/model_zoo/navid-7b-full-224-video-fps-1-grid-2-r2r-rxr-training-split"
    result_path="./results"

    require_map = rospy.get_param("~require_map", False)
    image_topic = rospy.get_param("~image_topic", "/left_camera/image")

    node = NaVidRosNode(model_path, result_path, require_map=require_map, image_topic=image_topic)
    rospy.loginfo("NaVid ROS node started.")
    rospy.spin()

if __name__ == "__main__":
    main()
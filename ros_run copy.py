#!/usr/bin/env python3
import rospy
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2
import numpy as np
from agent_navid import NaVid_Agent
from nav_msgs import Odometry
import math

class NaVidRosNode:
    def __init__(self, model_path, result_path, require_map=False, image_topic="/camera/rgb/image_raw"):
        self.bridge = CvBridge()
        self.agent = NaVid_Agent(model_path, result_path, require_map=require_map)
        self.episode_id = "ros_stream"
        self.last_action = {"action": 0}
        self.instruction = rospy.get_param("~instruction", "Go to the bashroom and stop.")
        self.require_map = require_map
        self.sub = rospy.Subscriber(image_topic, Image, self.image_cb, queue_size=1)

        # 发布速度的 publisher
        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=10)
        
        # 速度与执行时长参数（可通过 rosparam 调整）
        self.forward_speed = rospy.get_param("~forward_speed", 0.3)   # m/s
        self.turn_speed = rospy.get_param("~turn_speed", 0.5)         # rad/s
        self.move_duration = rospy.get_param("~move_duration", 1.0)   # s

        self.forward_step = rospy.get_param("~forward_step", 0.25)      # m，每步前进距离
        self.turn_step_deg = rospy.get_param("~turn_step_deg", 30.0)    # deg，每步转角

        self.max_cmd_time = rospy.get_param("~max_cmd_time", 3.0)       # s，单步最大执行时间
        self.odom_topic = rospy.get_param("~odom_topic", "/odom")
          # 订阅里程计
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_yaw = 0.0
        self.has_odom = False
        self.odom_sub = rospy.Subscriber(self.odom_topic, Odometry, self.odom_cb, queue_size=50)


    def image_cb(self, msg: Image):
        # ROS Image -> OpenCV BGR -> RGB np.uint8
        bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # 打印新获得到的图片
        rospy.loginfo(f"Received image of shape: {rgb.shape}")
        observations = {
            "rgb": rgb,
            "instruction": {"text": self.instruction}
        }
        # 若不使用地图，可给一个占位；使用地图时需从另一个话题或环境生成
        info = {"top_down_map_vlnce": np.zeros((rgb.shape[0], rgb.shape[1], 3), dtype=np.uint8)}

        try:
            action = self.agent.act(observations, info, episode_id=self.episode_id)
            self.last_action = action
            rospy.loginfo(f"NaVid action: {action}")
            self.send_cmd(action.get("action", 0))

        except Exception as e:
            rospy.logerr(f"NaVid act failed: {e}")
            self.send_cmd(0)  # 失败时停止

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
        1 → MOVE_FORWARD：linear.x = +forward_speed
        2 → TURN_LEFT：angular.z = +turn_speed
        3 → TURN_RIGHT：angular.z = -turn_speed
        """
        twist = Twist()
        if action_code == 0:
            twist.linear.x = 0.0
            twist.angular.z = 0.0
            self.cmd_pub.publish(twist)
            return

        if action_code == 1:
            twist.linear.x = self.forward_speed
            twist.angular.z = 0.0
        elif action_code == 2:
            twist.linear.x = 0.0
            twist.angular.z = self.turn_speed
        elif action_code == 3:
            twist.linear.x = 0.0
            twist.angular.z = -self.turn_speed
        else:
            # 未知动作：安全停止
            twist.linear.x = 0.0
            twist.angular.z = 0.0

        # 持续 move_duration 后停止
        start = rospy.Time.now()
        rate = rospy.Rate(20)
        while (rospy.Time.now() - start).to_sec() < self.move_duration and not rospy.is_shutdown():
            self.cmd_pub.publish(twist)
            rate.sleep()

        # 停止
        stop = Twist()
        self.cmd_pub.publish(stop)



def main():
    print("Starting NaVid ROS Node...")

    rospy.init_node("navid_ros_node")
    model_path="/media/yang/T7/navid/model_zoo/navid-7b-full-224-video-fps-1-grid-2-r2r-rxr-training-split"
    result_path="./results"

    require_map = rospy.get_param("~require_map", False)
    image_topic = rospy.get_param("~image_topic", "/left_camera/image")

    node = NaVidRosNode(model_path, result_path, require_map=require_map, image_topic=image_topic)
    rospy.loginfo("NaVid ROS node started.")
    rospy.spin()

if __name__ == "__main__":
    main()
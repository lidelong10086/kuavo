#!/usr/bin/env python3
"""
场景一：安全巡检任务脚本（完整实现）
包含视觉识别按钮、手臂按压、导航等功能
"""

import argparse
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../craic_simulator/utils'))
from sim_launcher import SimLauncher

import rospy
import cv2
import numpy as np
from geometry_msgs.msg import Twist, Pose
from sensor_msgs.msg import Image, JointState
from std_srvs.srv import SetBool
from gripper_controller import GripperController
from cv_bridge import CvBridge
from kuavo_msgs.srv import TwoArmHandPoseCmd, TwoArmHandPoseCmdRequest


class SafetyPatrol:
    def __init__(self):
        # 发布器
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        self.arm_traj_pub = rospy.Publisher('/kuavo_arm_traj', JointState, queue_size=10)
        
        # 夹爪
        self.gripper = GripperController()
        self.gripper.open_grippers()
        rospy.sleep(0.5)
        
        # 设置手臂外部模式
        self.set_arm_external_mode()
        
        # 图像处理
        self.bridge = CvBridge()
        self.camera_image = None#保存最新的图像和深度图
        self.depth_image = None              #订阅话题绑定回调函数
        self.image_sub = rospy.Subscriber('/camera/color/image_raw', Image, self.image_callback)
        self.depth_sub = rospy.Subscriber('/camera/depth/image_raw', Image, self.depth_callback)
        
        # 等待第一帧图像
        while self.camera_image is None and not rospy.is_shutdown():
            rospy.sleep(0.05)
        
        rospy.loginfo("安全巡检机器人初始化完成")
    
    def set_arm_external_mode(self):
        try:
            rospy.wait_for_service('/arm_traj_change_mode', timeout=5.0)
            set_mode = rospy.ServiceProxy('/arm_traj_change_mode', SetBool)
            resp = set_mode(True)
            if resp.success:
                rospy.loginfo("手臂控制模式：外部")
            else:
                rospy.logwarn("切换手臂模式失败")
        except Exception as e:
            rospy.logwarn(f"切换手臂模式异常: {e}")
    
    def image_callback(self, msg):
        self.camera_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
    
    def depth_callback(self, msg):
        self.depth_image = self.bridge.imgmsg_to_cv2(msg, "32FC1")
    
    def detect_lit_light_color(self):
        """
        检测当前画面中亮着的灯的颜色
        返回颜色字符串 'red', 'green' 或 None
        """
        if self.camera_image is None:
            return None

        hsv = cv2.cvtColor(self.camera_image, cv2.COLOR_BGR2HSV)

        # 提取高亮度区域（亮度V > 200，假设亮灯很亮）
        # 同时饱和度不能太低（避免白色光）
        lower_high = np.array([0, 100, 200])
        upper_high = np.array([180, 255, 255])
        mask_bright = cv2.inRange(hsv, lower_high, upper_high)

        # 如果亮区太小，可能是没灯亮或识别失败
        if cv2.countNonZero(mask_bright) < 100:
            return None

        # 在亮区中判断主要颜色
        # 提取亮区的Hue值
        bright_hues = hsv[:, :, 0][mask_bright > 0]
        if len(bright_hues) == 0:
            return None

        # 计算平均Hue
        avg_hue = np.mean(bright_hues)

        # 根据Hue值判断颜色（数值需根据实际仿真环境微调）
        if avg_hue < 10 or avg_hue > 160:
            return 'red'
        elif 40 < avg_hue < 80:
            return 'green'
        else:
            return None  # 忽略蓝色或其他颜色
    
    def get_button_3d_position(self, u, v):
        if self.depth_image is not None and v < self.depth_image.shape[0] and u < self.depth_image.shape[1]:
            depth = self.depth_image[v, u]
            if np.isnan(depth) or depth <= 0:
                depth = 0.5
        else:
            depth = 0.5
        
        fx, fy = 525.0, 525.0
        cx, cy = 320.0, 240.0
        
        x_cam = (u - cx) * depth / fx
        y_cam = (v - cy) * depth / fy
        z_cam = depth
        
        # 相机到基座的转换（经验值，需实测）
        base_x = x_cam + 0.2
        base_y = y_cam
        base_z = z_cam + 0.4
        return [base_x, base_y, base_z]
    
    def move_arm_to_pose(self, target_xyz, arm_side='left', duration=1.0):
        try:
            ik_srv = rospy.ServiceProxy('/ik/two_arm_hand_pose_cmd_srv', TwoArmHandPoseCmd)
            req = TwoArmHandPoseCmdRequest()
            pose = Pose()
            pose.position.x = target_xyz[0]
            pose.position.y = target_xyz[1]
            pose.position.z = target_xyz[2]
            pose.orientation.w = 1.0
            if arm_side == 'left':
                req.left_pose = pose
            else:
                req.right_pose = pose
            resp = ik_srv(req)
            arm_msg = JointState()
            arm_msg.header.stamp = rospy.Time.now()
            arm_msg.name = resp.joint_names
            arm_msg.position = resp.q_arm
            self.arm_traj_pub.publish(arm_msg)
            rospy.sleep(duration)
            return True
        except Exception as e:
            rospy.logerr(f"IK运动失败: {e}")
            return False
    
    def move_arm_to_rest_pose(self):
        self.move_arm_to_pose([0.4, 0.0, 0.2], arm_side='left', duration=0.8)
    
    def press_button(self, button_color, arm_side='left'):
        rospy.loginfo(f"等待 {button_color} 按钮出现...")
        start_time = time.time()
        button_pixel = None
        while button_pixel is None and (time.time() - start_time) < 5.0:
            button_pixel = self.detect_button_color(button_color)
            rospy.sleep(0.1)
        
        if button_pixel is None:
            rospy.logwarn(f"未检测到 {button_color} 按钮")
            return False
        
        u, v = button_pixel
        rospy.loginfo(f"检测到按钮中心像素 ({u}, {v})")
        target_xyz = self.get_button_3d_position(u, v)
        rospy.loginfo(f"按钮三维坐标: {target_xyz}")
        
        pre_xyz = [target_xyz[0], target_xyz[1], target_xyz[2] + 0.05]
        self.move_arm_to_pose(pre_xyz, arm_side=arm_side, duration=1.0)
        press_xyz = [target_xyz[0], target_xyz[1], target_xyz[2] - 0.05]
        self.move_arm_to_pose(press_xyz, arm_side=arm_side, duration=0.5)
        rospy.sleep(0.3)
        self.move_arm_to_pose(pre_xyz, arm_side=arm_side, duration=0.5)
        self.move_arm_to_rest_pose()
        rospy.loginfo(f"{button_color} 按钮按压完成")
        return True
    
    def move_forward(self, speed=0.3, duration=2.0):
        cmd = Twist()
        cmd.linear.x = speed
        end_time = time.time() + duration
        while time.time() < end_time and not rospy.is_shutdown():
            self.cmd_vel_pub.publish(cmd)
            rospy.sleep(0.05)
        cmd.linear.x = 0.0
        self.cmd_vel_pub.publish(cmd)
    
    def turn(self, angular_speed=0.5, duration=1.5):
        cmd = Twist()
        cmd.angular.z = angular_speed
        end_time = time.time() + duration
        while time.time() < end_time and not rospy.is_shutdown():
            self.cmd_vel_pub.publish(cmd)
            rospy.sleep(0.05)
        cmd.angular.z = 0.0
        self.cmd_vel_pub.publish(cmd)
    
    def wait_for_stable(self, sec=1.0):
        rospy.sleep(sec)
    
    def navigate_to_operation1(self):
        rospy.loginfo("前往操作台1")
        self.move_forward(0.35, 4.0)
        self.wait_for_stable(0.5)
    
    def navigate_to_operation2(self):
        rospy.loginfo("前往操作台2")
        self.move_forward(0.3, 5.0)
        self.wait_for_stable(0.5)
        self.move_forward(0.3, 3.0)
        self.wait_for_stable(0.5)
        self.move_forward(0.3, 2.0)
        self.wait_for_stable(0.5)
    
    def navigate_to_termination(self):
        rospy.loginfo("前往终点")
        self.move_forward(0.3, 2.0)
    
    def extra_task(self):
        rospy.loginfo("--- 启动附加任务（返回起点） ---")
        self.turn(0.5, 1.8)
        self.move_forward(0.3, 2.0)
        self.wait_for_stable(0.5)
        self.move_forward(0.3, 2.0)
        self.wait_for_stable(0.5)
        self.move_forward(0.3, 5.0)
        self.wait_for_stable(0.5)
        self.move_forward(0.35, 4.0)
        rospy.loginfo("附加任务完成，抵达起点")
    
    def run(self):
        self.navigate_to_operation1()
        rospy.loginfo("到达操作台1，检测亮灯颜色...")
        lit_color = self.detect_lit_light_color()
        if lit_color is not None:
            rospy.loginfo(f"检测到亮灯颜色：{lit_color}，开始按压")
            self.press_button(lit_color)
        else:
            rospy.logwarn("未检测到亮灯，跳过操作台1")
        self.wait_for_stable(1.0)

        self.navigate_to_operation2()
        rospy.loginfo("到达操作台2，检测亮灯颜色...")
        lit_color = self.detect_lit_light_color()
        if lit_color is not None:
            rospy.loginfo(f"检测到亮灯颜色：{lit_color}，开始按压")
            self.press_button(lit_color)
        else:
            rospy.logwarn("未检测到亮灯，跳过操作台2")

        self.navigate_to_termination()
        rospy.loginfo("赛项任务完成")
        
        rospy.loginfo("自主决策：执行附加任务")
        self.extra_task()
        
        rospy.loginfo("全部任务完成")


def main():
    parser = argparse.ArgumentParser(description="场景一：安全巡检")
    parser.add_argument('--seed', type=int, default=0, help='随机种子')
    args = parser.parse_args()
    
    launcher = SimLauncher(scene="scene1", seed=args.seed)
    launcher.start(node_name="scene1_patrol")
    
    # 注意：这里需要再导入一次 rospy 等，因为 launcher.start 初始化了 ROS
    import rospy
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import Image, JointState
    from gripper_controller import GripperController
    
    patrol = SafetyPatrol()
    patrol.run()
    
    rospy.spin()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
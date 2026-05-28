"""
手势识别控制系统 v3.1
功能：
- 食指移动鼠标
- 握拳截图
- 剪刀手右键
- 竖拇指向上滚动
- 四指张开向下滚动
- 比心音量+ / 音量-
- 三指静音

优化：EMA平滑+死区、手势确认机制、FPS显示、音量节流
"""

import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import math
from pycaw.pycaw import AudioUtilities

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01


class VolumeController:
    """音量控制器（带节流）"""

    def __init__(self):
        try:
            speakers = AudioUtilities.GetSpeakers()
            self.volume = speakers.EndpointVolume
            self.enabled = True
            self._cached_volume = self.get_volume()
            self._last_set_time = 0
        except Exception as e:
            self.enabled = False
            self._cached_volume = 50
            print(f"警告: 无法初始化音量控制 - {e}")

    def get_volume(self):
        if not self.enabled:
            return 50
        return int(self.volume.GetMasterVolumeLevelScalar() * 100)

    def set_volume(self, level):
        if not self.enabled:
            return
        level = max(0, min(100, level))
        # 节流：变化小于3%时不调用COM接口
        if abs(level - self._cached_volume) < 3:
            return
        now = time.time()
        if now - self._last_set_time < 0.05:
            return
        self.volume.SetMasterVolumeLevelScalar(level / 100.0, None)
        self._cached_volume = level
        self._last_set_time = now

    def volume_up(self, step=5):
        self.set_volume(self._cached_volume + step)

    def volume_down(self, step=5):
        self.set_volume(self._cached_volume - step)


class GestureDetector:
    """手势检测器 v3.1"""

    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )

        self.screen_w, self.screen_h = pyautogui.size()

        # EMA 鼠标平滑 + 死区
        self.ema_x = None
        self.ema_y = None
        self.ema_alpha = 0.35
        self.dead_zone = 5
        self.last_move_x = 0
        self.last_move_y = 0

        # 手势状态
        self.last_gesture = None
        self.gesture_start_time = 0

        # 手势稳定确认
        self.pending_gesture = None
        self.pending_frames = 0
        self.confirm_threshold = 3

        # 音量控制
        self.volume_ctrl = VolumeController()

        # FPS 计算
        self.fps_time = time.time()
        self.fps_count = 0
        self.fps = 0

    def detect_hands(self, frame):
        """检测手部关键点（缩小帧推理，提升性能）"""
        h, w = frame.shape[:2]
        small_frame = cv2.resize(frame, (w // 2, h // 2))
        rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        landmarks_list = []

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                )
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.append({'x': lm.x, 'y': lm.y, 'z': lm.z})
                landmarks_list.append(landmarks)

        return frame, landmarks_list

    def get_finger_state(self, landmarks):
        """判断每根手指状态（改进版：用距离判断拇指，兼容左右手）"""
        fingers = []

        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        thumb_mcp = landmarks[2]
        wrist = landmarks[0]

        # 拇指：用指尖到掌心距离 vs IP关节到掌心距离判断
        tip_dist = math.sqrt((thumb_tip['x'] - wrist['x'])**2 + (thumb_tip['y'] - wrist['y'])**2)
        ip_dist = math.sqrt((thumb_ip['x'] - wrist['x'])**2 + (thumb_ip['y'] - wrist['y'])**2)
        fingers.append(1 if tip_dist > ip_dist * 1.2 else 0)

        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]
        for tip, pip in zip(finger_tips, finger_pips):
            if landmarks[tip]['y'] < landmarks[pip]['y']:
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers

    def get_distance(self, p1, p2):
        return math.sqrt((p1['x'] - p2['x'])**2 + (p1['y'] - p2['y'])**2)

    def get_gesture(self, landmarks):
        """识别手势"""
        fingers = self.get_finger_state(landmarks)
        total = sum(fingers)

        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_tip = landmarks[12]

        thumb_index_dist = self.get_distance(thumb_tip, index_tip)
        index_middle_dist = self.get_distance(index_tip, middle_tip)

        # 捏合（拇指+食指尖靠近）- 左键点击，优先级最高
        if thumb_index_dist < 0.04 and fingers[2] == 0 and fingers[3] == 0:
            return "pinch"

        if total == 0:
            return "fist"
        if total == 1 and fingers[1] == 1:
            return "point"
        if total == 2 and fingers[1] == 1 and fingers[2] == 1:
            if index_middle_dist > 0.06:
                return "peace"
        if total == 2 and fingers[0] == 1 and fingers[1] == 1:
            return "heart"
        if total == 1 and fingers[0] == 1:
            return "thumb_up"
        if total == 4 and fingers[0] == 0:
            return "four_fingers"
        if total == 3 and fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 1:
            return "three_fingers"

        return "unknown"

    def confirm_gesture(self, gesture):
        """手势稳定确认：连续N帧相同手势才触发"""
        if gesture == "unknown" or gesture is None:
            self.pending_gesture = None
            self.pending_frames = 0
            return None

        # point 和 heart 需要实时响应，跳过确认
        if gesture in ("point", "heart"):
            return gesture

        if gesture == self.pending_gesture:
            self.pending_frames += 1
        else:
            self.pending_gesture = gesture
            self.pending_frames = 1

        if self.pending_frames >= self.confirm_threshold:
            return gesture
        return None

    def smooth_move(self, raw_x, raw_y):
        """EMA 平滑 + 死区"""
        if self.ema_x is None:
            self.ema_x = raw_x
            self.ema_y = raw_y
            self.last_move_x = raw_x
            self.last_move_y = raw_y
            return int(raw_x), int(raw_y)

        self.ema_x = self.ema_alpha * raw_x + (1 - self.ema_alpha) * self.ema_x
        self.ema_y = self.ema_alpha * raw_y + (1 - self.ema_alpha) * self.ema_y

        dx = abs(self.ema_x - self.last_move_x)
        dy = abs(self.ema_y - self.last_move_y)

        if dx > self.dead_zone or dy > self.dead_zone:
            self.last_move_x = self.ema_x
            self.last_move_y = self.ema_y
            return int(self.ema_x), int(self.ema_y)

        return int(self.last_move_x), int(self.last_move_y)

    def map_to_screen(self, hand_x, hand_y):
        """手部坐标映射到屏幕坐标"""
        norm_x = max(0.0, min(1.0, hand_x))
        norm_y = max(0.0, min(1.0, hand_y))
        screen_x = int(norm_x * self.screen_w)
        screen_y = int(norm_y * self.screen_h)
        return screen_x, screen_y

    def execute_gesture(self, gesture, landmarks):
        """执行手势操作"""
        current_time = time.time()
        index_tip = landmarks[8]
        screen_x, screen_y = self.map_to_screen(index_tip['x'], index_tip['y'])
        smooth_x, smooth_y = self.smooth_move(screen_x, screen_y)

        if gesture == "point":
            pyautogui.moveTo(smooth_x, smooth_y, _pause=False)

        elif gesture == "fist":
            if self.last_gesture != "fist" or (current_time - self.gesture_start_time) > 1.0:
                pyautogui.hotkey('win', 'shift', 's')
                self.gesture_start_time = current_time

        elif gesture == "peace":
            if self.last_gesture != "peace":
                pyautogui.rightClick(smooth_x, smooth_y)
                self.gesture_start_time = current_time

        elif gesture == "thumb_up":
            if self.last_gesture != "thumb_up" or (current_time - self.gesture_start_time) > 0.3:
                pyautogui.scroll(3)
                self.gesture_start_time = current_time

        elif gesture == "four_fingers":
            if self.last_gesture != "four_fingers" or (current_time - self.gesture_start_time) > 0.3:
                pyautogui.scroll(-3)
                self.gesture_start_time = current_time

        elif gesture == "heart":
            thumb_tip = landmarks[4]
            index_tip_lm = landmarks[8]
            dist = self.get_distance(thumb_tip, index_tip_lm)
            if dist < 0.03:
                self.volume_ctrl.volume_down(3)
            elif dist > 0.08:
                self.volume_ctrl.volume_up(3)

        elif gesture == "three_fingers":
            if self.last_gesture != "three_fingers" or (current_time - self.gesture_start_time) > 0.5:
                pyautogui.press('volumemute')
                self.gesture_start_time = current_time

        elif gesture == "pinch":
            if self.last_gesture != "pinch":
                pyautogui.click(smooth_x, smooth_y)
                self.gesture_start_time = current_time

        if gesture != self.last_gesture:
            self.last_gesture = gesture

    def update_fps(self):
        """更新FPS计算"""
        self.fps_count += 1
        elapsed = time.time() - self.fps_time
        if elapsed >= 1.0:
            self.fps = self.fps_count / elapsed
            self.fps_count = 0
            self.fps_time = time.time()

    def draw_ui(self, frame, gesture, landmarks):
        """绘制UI"""
        h, w = frame.shape[:2]

        gesture_names = {
            "point": "Move Mouse",
            "pinch": "Left Click",
            "fist": "Screenshot",
            "peace": "Right Click",
            "thumb_up": "Scroll Up",
            "four_fingers": "Scroll Down",
            "heart": "Volume",
            "three_fingers": "Mute",
            "unknown": "...",
            "No Hand": "No Hand"
        }
        gesture_text = gesture_names.get(gesture, gesture)
        cv2.putText(frame, f"Gesture: {gesture_text}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # FPS
        cv2.putText(frame, f"FPS: {int(self.fps)}", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # 音量
        vol = self.volume_ctrl._cached_volume
        cv2.putText(frame, f"Vol: {vol}%", (w - 120, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

        # 帮助信息
        help_texts = [
            "Press 'q' to quit",
            "Heart: Volume | Three: Mute",
            "Thumb Up/Four: Scroll",
            "Fist: Screenshot | Peace: Right Click",
            "Point: Move | Pinch: Left Click",
            "=== Gesture Control v3.1 ===",
        ]
        for i, text in enumerate(help_texts):
            cv2.putText(frame, text, (10, h - 10 - i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

        # 食指尖标记
        if landmarks:
            index_tip = landmarks[0][8]
            cx = int(index_tip['x'] * w)
            cy = int(index_tip['y'] * h)
            cv2.circle(frame, (cx, cy), 8, (0, 255, 255), -1)

        return frame


def main():
    print("=" * 50)
    print("  手势识别控制系统 v3.1")
    print("=" * 50)
    print("\n手势:")
    print("  食指 -> 移动鼠标")
    print("  捏合 -> 左键点击")
    print("  握拳 -> 截图")
    print("  剪刀手 -> 右键")
    print("  竖拇指 -> 向上滚动")
    print("  四指 -> 向下滚动")
    print("  比心 -> 音量控制")
    print("  三指 -> 静音")
    print("\n按 'q' 退出")
    print("=" * 50)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("\n错误: 无法打开摄像头")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    detector = GestureDetector()
    print("\n启动中... 伸手即可开始识别")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame, landmarks_list = detector.detect_hands(frame)

        if landmarks_list:
            landmarks = landmarks_list[0]
            raw_gesture = detector.get_gesture(landmarks)
            gesture = detector.confirm_gesture(raw_gesture)

            if gesture:
                detector.execute_gesture(gesture, landmarks)
            else:
                gesture = raw_gesture

            frame = detector.draw_ui(frame, gesture, landmarks_list)
        else:
            # 手离开时重置EMA状态
            detector.ema_x = None
            detector.ema_y = None
            detector.pending_gesture = None
            detector.pending_frames = 0
            frame = detector.draw_ui(frame, "No Hand", [])

        detector.update_fps()
        cv2.imshow('Gesture Control v3.1', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n已退出")


if __name__ == "__main__":
    main()

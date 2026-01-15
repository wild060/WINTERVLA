import os
import sys
import time
from queue import Queue
import traceback

import mujoco as mj
import cv2
import numpy as np

# 프로젝트 루트에서 utils 가져오기
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..")))
try:
    from utils.mujoco_renderer import MuJoCoViewer
    from utils.object_detector import ObjectDetector
    from utils.lidar import Lidar
except ImportError:
    print("[System] utils 모듈을 찾을 수 없습니다.")
    raise

# 수동 조작을 위한 액션 테이블
ACTION_TABLE = {
    "멈춤": (0.0, 0.0),
    "직진": (8.0, 8.0),
    "후진": (-8.0, -8.0),
    "좌회전": (4.0, 8.0),
    "우회전": (8.0, 4.0),
    "제자리 회전": (4.0, -4.0),
}


class TurtlebotFactorySim:
    """
    [유리벽(길게 가로막는 벽) 회피 + 목표카드 이동]

    개선 포인트:
    - ALONG_WALL에서의 "비상 좌회전" 오탐을 줄이기 위해
      EMERGENCY는 Fw(±30도) 대신 F(±8도)만 사용 (옆벽이 Fw에 걸려 오탐나는 문제 해결)
    - follow_side(좌/우 따라가기) ALONG 진입 시 1회 고정 -> 프레임마다 뒤집힘 방지
    - 옆면 거리 Ls/Rs는 min 대신 percentile(q=15)로 스파이크 완화
    - CLEAR_OUT 전이는 ALONG_WALL 상단에서 즉시 가능(멀리 벗어나는 문제 완화)
    """

    # === 회피 상태 ===
    S_TRACK = 0
    S_TURN_LEFT = 1
    S_ALONG_WALL = 2
    S_CLEAR_OUT = 3
    S_BACKUP = 4

    def __init__(
        self,
        xml_path: str | None = None,
        use_yolo: bool = False,
        yolo_weight_path: str | None = None,
        yolo_conf: float = 0.5,
        command_queue: Queue | None = None,
        fps: int = 60,
        current_action=None,
        action_end_sim_time: float = 0.0,
    ):
        # ===== 경로 설정 =====
        script_path = os.path.abspath(__file__)
        scripts_dir = os.path.dirname(script_path)
        project_root = os.path.dirname(scripts_dir)

        if xml_path is None:
            xml_path = os.path.join(project_root, "asset", "robotis_tb3", "tb3_factory_cards.xml")

        # ===== 상태 변수 =====
        self.search_target_label = None
        self.current_action = current_action
        self.action_end_sim_time = action_end_sim_time

        self.avoid_state = self.S_TRACK
        self.avoid_timer_end = 0.0

        self.front_block_count = 0
        self.front_clear_count = 0
        self.side_clear_count = 0

        self.turn_loops = 0
        self.turn_start_time = 0.0
        self.along_start_time = 0.0

        # ALONG_WALL에서 따라갈 벽 방향 고정 ("L" or "R")
        self.follow_side = None

        self._ema = {"F": 9.9, "Fw": 9.9, "Ls": 9.9, "Rs": 9.9}

        # ===== MuJoCo 로드 =====
        self.model = mj.MjModel.from_xml_path(xml_path)
        self.data = mj.MjData(self.model)
        self.viewer = MuJoCoViewer(self.model, self.data)
        self.latest_frame = None

        # ===== YOLO 설정 =====
        self.use_yolo = use_yolo
        self.detector = None
        self.yolo_window_name = "Robot YOLO View"

        if self.use_yolo:
            if yolo_weight_path is not None and os.path.exists(yolo_weight_path):
                self.detector = ObjectDetector(yolo_weight_path, conf=yolo_conf)
                cv2.namedWindow(self.yolo_window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.yolo_window_name, 640, 480)

        self.command_queue = command_queue if command_queue is not None else Queue()
        self.fps = fps
        self._running = False

    # -----------------------------
    # 기본 루프/렌더
    # -----------------------------
    def step_simulation(self):
        time_prev = self.data.time
        dt = 1.0 / self.fps
        while self.data.time - time_prev < dt:
            self.viewer.step_simulation()

    def render(self):
        self.viewer.render_main(overlay_type="imu")
        self.viewer.render_robot()
        if hasattr(self.viewer, "capture_img"):
            self.latest_frame = self.viewer.capture_img()
        self.viewer.poll_events()

    def yolo_detect_dict(self):
        if (not self.use_yolo) or (self.detector is None) or (self.latest_frame is None):
            return {}
        return self.detector.detect_dict(self.latest_frame)

    # -----------------------------
    # 명령 처리
    # -----------------------------
    def apply_command(self, cmd: str, base_duration: float = 1.0):
        cmd = cmd.strip()
        SEARCH_MAP = {
            "SEARCH_HEART": "heart",
            "SEARCH_SPADE": "spade",
            "SEARCH_DIAMOND": "diamond",
            "SEARCH_CLUB": "club",
        }

        if cmd in SEARCH_MAP:
            self.search_target_label = SEARCH_MAP[cmd]
            self.current_action = cmd
            self.action_end_sim_time = float("inf")
            self._reset_avoid()
            return

        # 수동명령 시 자율/회피 리셋
        self.search_target_label = None
        self._reset_avoid()

        if cmd not in ACTION_TABLE:
            return

        duration = base_duration * (1.6 if "회전" in cmd else 1.0)
        left, right = ACTION_TABLE[cmd]
        self.data.ctrl[0], self.data.ctrl[1] = left, right
        self.current_action = cmd
        self.action_end_sim_time = self.data.time + duration

    def _process_commands(self):
        while not self.command_queue.empty():
            self.apply_command(self.command_queue.get())

    def _reset_avoid(self):
        self.avoid_state = self.S_TRACK
        self.avoid_timer_end = 0.0
        self.front_block_count = 0
        self.front_clear_count = 0
        self.side_clear_count = 0
        self.turn_loops = 0
        self.turn_start_time = self.data.time
        self.along_start_time = self.data.time
        self.follow_side = None
        self._ema = {"F": 9.9, "Fw": 9.9, "Ls": 9.9, "Rs": 9.9}

    # -----------------------------
    # Lidar 섹터
    # -----------------------------
    def _sector_values(self, ranges, deg_from, deg_to):
        if len(ranges) == 0:
            return np.array([], dtype=np.float32)

        n = len(ranges)
        deg_per = 360.0 / n

        def to_idx(d):
            d = d % 360.0
            return int(d / deg_per)

        a = to_idx(deg_from)
        b = to_idx(deg_to)

        if a <= b:
            seg = ranges[a:b] if b > a else ranges[a:a + 1]
        else:
            seg = np.concatenate((ranges[a:], ranges[:b]))

        if seg is None or len(seg) == 0:
            return np.array([], dtype=np.float32)
        return np.asarray(seg, dtype=np.float32)

    def _sector_min(self, ranges, deg_from, deg_to):
        seg = self._sector_values(ranges, deg_from, deg_to)
        if seg.size == 0:
            return 9.9
        return float(np.min(seg))

    def _sector_percentile(self, ranges, deg_from, deg_to, q=15.0):
        """
        min 대신 percentile로 '한 레이 튐'에 덜 민감하게.
        q=10~25 정도 추천.
        """
        seg = self._sector_values(ranges, deg_from, deg_to)
        if seg.size == 0:
            return 9.9
        return float(np.percentile(seg, q))

    def _get_lidar_features(self, ranges):
        # 전방(충돌 방지): min 유지
        F = min(self._sector_min(ranges, 0, 8), self._sector_min(ranges, 352, 360))
        Fw = min(self._sector_min(ranges, 0, 30), self._sector_min(ranges, 330, 360))

        # 옆면(벽 따라가기): percentile + 옆에 가깝게 좁힘
        Ls = self._sector_percentile(ranges, 75, 105, q=15.0)
        Rs = self._sector_percentile(ranges, 255, 285, q=15.0)

        return F, Fw, Ls, Rs

    def _ema_update(self, key, x, alpha=0.75):
        self._ema[key] = alpha * self._ema[key] + (1 - alpha) * x
        return self._ema[key]

    # -----------------------------
    # 핵심: 유리벽 회피 + 타겟 추적
    # -----------------------------
    def _execute_autonomous_logic(self):
        if self.search_target_label is None:
            return

        # ===== 튜닝 파라미터 =====
        DETECT_FRONT = 0.22
        CLEAR_FRONT = 0.34

        # ALONG_WALL에서 비상 판단은 F(정면 아주 좁게)만 사용!
        EMERGENCY_F = 0.15

        SIDE_PRESENT = 0.40
        SIDE_CLEAR = 0.55

        BLOCK_N = 6
        CLEAR_N = 8
        SIDE_CLEAR_N = 12

        TURN_MIN = 0.55
        TURN_MAX = 1.15
        ALONG_MIN = 1.10
        CLEAR_OUT_TIME = 0.85

        SPEED_TRACK = 8.0
        SPEED_ALONG = 7.0
        SPEED_CLEAR = 7.5

        TURN_SPEED = 3.6
        BACKUP_TIME = 0.55
        BACKUP_SPEED = -6.0

        DESIRED_SIDE = 0.35
        BIAS_GAIN = 2.5
        BIAS_CLAMP = 0.9
        # =========================

        ranges = Lidar.get_lidar_ranges(self.model, self.data, "laser")
        t = self.data.time

        F_raw, Fw_raw, Ls_raw, Rs_raw = self._get_lidar_features(ranges)
        Fw = self._ema_update("Fw", Fw_raw)
        F = self._ema_update("F", F_raw)
        Ls = self._ema_update("Ls", Ls_raw)
        Rs = self._ema_update("Rs", Rs_raw)

        # 연속 프레임 기반 감지/해제
        if Fw < DETECT_FRONT:
            self.front_block_count += 1
        else:
            self.front_block_count = 0

        if Fw > CLEAR_FRONT:
            self.front_clear_count += 1
        else:
            self.front_clear_count = 0

        side_present = (Ls < SIDE_PRESENT) or (Rs < SIDE_PRESENT)
        side_clear = (Ls > SIDE_CLEAR) and (Rs > SIDE_CLEAR)

        if side_clear:
            self.side_clear_count += 1
        else:
            self.side_clear_count = 0

        state_names = ["TRACK", "TURN_LEFT", "ALONG_WALL", "CLEAR_OUT", "BACKUP"]
        fs = self.follow_side if self.follow_side is not None else "-"
        print(f"[{state_names[self.avoid_state]}|follow:{fs}] "
              f"Fw:{Fw:.2f} F:{F:.2f} Ls:{Ls:.2f} Rs:{Rs:.2f} "
              f"blk:{self.front_block_count} clr:{self.front_clear_count} "
              f"scl:{self.side_clear_count} loops:{self.turn_loops}")

        # -----------------------------
        # TRACK
        # -----------------------------
        if self.avoid_state == self.S_TRACK:
            if self.front_block_count >= BLOCK_N:
                self.avoid_state = self.S_TURN_LEFT
                self.avoid_timer_end = t + TURN_MAX
                self.turn_start_time = t
                self.turn_loops += 1
                self.follow_side = None

                if self.turn_loops >= 4:
                    self.avoid_state = self.S_BACKUP
                    self.avoid_timer_end = t + BACKUP_TIME
                return

            self._track_target(SPEED_TRACK)
            return

        # -----------------------------
        # BACKUP
        # -----------------------------
        if self.avoid_state == self.S_BACKUP:
            if t >= self.avoid_timer_end:
                self.avoid_state = self.S_TURN_LEFT
                self.avoid_timer_end = t + TURN_MAX
                self.turn_start_time = t
                self.follow_side = None
                return
            self.data.ctrl[0] = BACKUP_SPEED
            self.data.ctrl[1] = BACKUP_SPEED
            return

        # -----------------------------
        # TURN_LEFT
        # -----------------------------
        if self.avoid_state == self.S_TURN_LEFT:
            elapsed = t - self.turn_start_time

            can_finish = (elapsed >= TURN_MIN) and (self.front_clear_count >= CLEAR_N)
            timeout = (t >= self.avoid_timer_end)

            if can_finish or timeout:
                self.avoid_state = self.S_ALONG_WALL
                self.along_start_time = t
                self.avoid_timer_end = t + ALONG_MIN
                self.follow_side = None
                return

            self.data.ctrl[0] = -TURN_SPEED
            self.data.ctrl[1] = TURN_SPEED
            return

        # -----------------------------
        # ALONG_WALL
        # -----------------------------
        if self.avoid_state == self.S_ALONG_WALL:
            elapsed = t - self.along_start_time

            # (1) 비상 가드: ALONG에서는 F만 봄 (Fw는 옆벽 오염 가능)
            if F < EMERGENCY_F:
                self.avoid_state = self.S_TURN_LEFT
                self.avoid_timer_end = t + TURN_MAX
                self.turn_start_time = t
                self.turn_loops += 1
                self.follow_side = None
                return

            # (2) 벽이 끝났다면 즉시 CLEAR_OUT (ALONG_MIN 기다리지 않음)
            if (self.side_clear_count >= SIDE_CLEAR_N) and (self.front_clear_count >= CLEAR_N):
                self.avoid_state = self.S_CLEAR_OUT
                self.avoid_timer_end = t + CLEAR_OUT_TIME
                return

            # (3) follow_side는 ALONG 진입 후 1번만 결정
            if self.follow_side is None:
                self.follow_side = "L" if (Ls < Rs) else "R"

            # (4) 벽이 남아있거나 전방이 아직 덜 열렸으면 계속 벽따라가기
            if side_present or (Fw < CLEAR_FRONT) or ((elapsed < ALONG_MIN) and side_present):
                if self.follow_side == "R":
                    dist = Rs
                    err = DESIRED_SIDE - dist
                    bias = float(np.clip(err * BIAS_GAIN, -BIAS_CLAMP, BIAS_CLAMP))
                else:
                    dist = Ls
                    err = DESIRED_SIDE - dist
                    bias = float(np.clip(-err * BIAS_GAIN, -BIAS_CLAMP, BIAS_CLAMP))

                left = float(np.clip(SPEED_ALONG - bias, -10, 10))
                right = float(np.clip(SPEED_ALONG + bias, -10, 10))
                self.data.ctrl[0], self.data.ctrl[1] = left, right
                return

            self.data.ctrl[0] = SPEED_ALONG
            self.data.ctrl[1] = SPEED_ALONG
            return

        # -----------------------------
        # CLEAR_OUT
        # -----------------------------
        if self.avoid_state == self.S_CLEAR_OUT:
            if t >= self.avoid_timer_end:
                self.avoid_state = self.S_TRACK
                self.front_block_count = 0
                self.front_clear_count = 0
                self.side_clear_count = 0
                self.turn_loops = 0
                self.follow_side = None
                return

            if self.front_block_count >= BLOCK_N:
                self.avoid_state = self.S_TURN_LEFT
                self.avoid_timer_end = t + TURN_MAX
                self.turn_start_time = t
                self.turn_loops += 1
                self.follow_side = None
                return

            self.data.ctrl[0] = SPEED_CLEAR
            self.data.ctrl[1] = SPEED_CLEAR
            return

    # -----------------------------
    # YOLO 타겟 추적
    # -----------------------------
    def _track_target(self, base_speed: float):
        det = self.yolo_detect_dict()
        if self.search_target_label in det:
            info = det[self.search_target_label][0]
            bbox = info["bbox"]
            cx = (bbox[0] + bbox[2]) / 2.0
            h = bbox[3] - bbox[1]

            # 도착
            if h > 220:
                self.data.ctrl[0] = self.data.ctrl[1] = 0.0
                print(f"[도착] {self.search_target_label}")
                self.search_target_label = None
                self._reset_avoid()
                return

            # P-제어
            err = (cx / 640.0) - 0.5
            if abs(err) < 0.10:
                self.data.ctrl[0] = base_speed
                self.data.ctrl[1] = base_speed
            else:
                turn = float(err * 4.0)
                self.data.ctrl[0] = float(np.clip(base_speed + turn, -10, 10))
                self.data.ctrl[1] = float(np.clip(base_speed - turn, -10, 10))
        else:
            self.data.ctrl[0], self.data.ctrl[1] = 3.0, -3.0

    # -----------------------------
    # 실행
    # -----------------------------
    def start(self):
        self._running = True
        try:
            while self._running and not self.viewer.should_close():
                self._process_commands()

                if self.search_target_label is not None:
                    self._execute_autonomous_logic()
                elif self.current_action and self.action_end_sim_time != float("inf"):
                    if self.data.time > self.action_end_sim_time:
                        self.data.ctrl[0] = self.data.ctrl[1] = 0.0
                        self.current_action = None

                self.step_simulation()
                self.render()

                if self.use_yolo and self.detector and self.latest_frame is not None:
                    img = self.detector.detect_image(self.latest_frame)
                    if img is not None:
                        cv2.imshow(self.yolo_window_name, img)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        except Exception:
            traceback.print_exc()
        finally:
            self.close()

    def close(self):
        self._running = False
        if self.use_yolo:
            cv2.destroyWindow(self.yolo_window_name)
        self.viewer.terminate()


if __name__ == "__main__":
    pass
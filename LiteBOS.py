# Author: Jinbo Luo
# 本程序用于简易背景纹影（BOS）成像，欢迎交流与改进。
# 运行依赖：Python、OpenCV（cv2）和 NumPy。


import cv2
import os
import numpy as np
import time

# ============================================================
# LiteBOS V20.1
# 主窗口：只负责 BOS 实时显示
#
# 快捷键：
#   H        打开 / 关闭控制窗口
#   Q / A    Gain 大步增加 / 减少
#   W / S    CLAHE 大步增加 / 减少
#   ↑ / ↓    选择参数
#   ← / →    小步调整参数
#   SPACE    采集背景
#   I        选择 ROI
#   R        重置试验状态
#   V        视频录制 开始 / 停止
#   O        原图 PIP 开关
#   1~4      灰度 / JET / TURBO / HOT
#   ESC      退出
# ============================================================

# ============================================================
# 摄像头初始化
# ============================================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# 自动对焦
try:
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
except Exception:
    pass

if not cap.isOpened():
    print("无法打开摄像头，请检查摄像头/采集卡。")
    raise SystemExit

background = None

# ============================================================
# 参数
# ============================================================

gain = 2.0
clip_limit = 2.0
blur_size = 1

roi = None
show_original = True

# 视频录制状态
recording = False
video_writer = None
record_start_time = None
record_path = None
RECORD_FPS = 20.0
start_record_pending = False

# 控制窗口状态
show_controls = False
control_window_exists = False

# 当前选中的控制参数
selected_param = 0

MAIN_WINDOW = "LiteBOS"
CONTROL_WINDOW = "LiteBOS Control"

# ============================================================
# 参数定义
# ============================================================

PARAM_NAMES = [
    "Gain",
    "CLAHE",
    "Blur",
]

PARAM_DESCRIPTIONS = [
    "BOS overall amplification",
    "Local contrast enhancement",
    "Gaussian smoothing",
]

# ============================================================
# 伪彩色
# ============================================================

colormaps = {
    1: ("GRAY", None),
    2: ("JET", cv2.COLORMAP_JET),
    3: ("TURBO", cv2.COLORMAP_TURBO),
    4: ("HOT", cv2.COLORMAP_HOT),
}

current_map = 1

# ============================================================
# FPS
# ============================================================

prev_time = time.time()
fps = 0.0

# ============================================================
# 控制窗口
# ============================================================

CONTROL_W = 560
CONTROL_H = 530  # 留出空间，避免底部快捷键文字被裁切


def get_param_value(index):
    if index == 0:
        return gain
    if index == 1:
        return clip_limit
    if index == 2:
        return blur_size
    return 0


def set_param_value(index, direction, large_step=False):
    """
    direction:
        +1 增大
        -1 减小
    """
    global gain, clip_limit, blur_size

    if index == 0:
        step = 0.5 if large_step else 0.1
        gain += direction * step
        gain = max(1.0, min(5.0, gain))
        gain = round(gain, 1)

    elif index == 1:
        step = 0.5 if large_step else 0.1
        clip_limit += direction * step
        clip_limit = max(1.0, min(5.0, clip_limit))
        clip_limit = round(clip_limit, 1)

    elif index == 2:
        step = 2 if large_step else 2
        blur_size += direction * step
        blur_size = max(1, min(15, blur_size))
        if blur_size % 2 == 0:
            blur_size += 1 if direction > 0 else -1
        blur_size = max(1, min(15, blur_size))


def parameter_text(index):
    value = get_param_value(index)

    if index == 0:
        return f"{value:.1f}"
    elif index == 1:
        return f"{value:.1f}"
    elif index == 2:
        return f"{int(value)}"

    return str(value)


def start_recording(frame):
    """
    开始录制当前 BOS 主窗口最终画面。
    视频保存到程序目录下的 recordings 文件夹。
    """
    global recording, video_writer, record_start_time, record_path

    record_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "recordings"
    )
    os.makedirs(record_dir, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    record_path = os.path.join(
        record_dir,
        f"LiteBOS_{timestamp}.mp4"
    )

    h, w = frame.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        record_path,
        fourcc,
        RECORD_FPS,
        (w, h)
    )

    if not writer.isOpened():
        print("Video recording failed to start.")
        video_writer = None
        record_path = None
        return False

    video_writer = writer
    recording = True
    record_start_time = time.time()

    print(f"Recording started: {record_path}")
    return True


def stop_recording():
    """
    停止视频录制并释放 VideoWriter。
    """
    global recording, video_writer, record_start_time

    if video_writer is not None:
        video_writer.release()

    video_writer = None
    recording = False
    record_start_time = None

    print("Recording stopped.")


def get_recording_duration():
    if not recording or record_start_time is None:
        return 0.0

    return time.time() - record_start_time


def draw_recording_status(img):
    """
    在主窗口左下角显示录制状态。
    """
    if not recording:
        return img

    duration = get_recording_duration()
    minutes = int(duration // 60)
    seconds = int(duration % 60)

    text = f"REC  {minutes:02d}:{seconds:02d}"

    h, w = img.shape[:2]

    # 左下角，避开左上角参数信息和右上角 ORIGINAL PIP
    dot_x = 25
    dot_y = h - 28
    text_x = 40
    text_y = h - 21

    cv2.circle(
        img,
        (dot_x, dot_y),
        7,
        (0, 0, 255),
        -1
    )

    cv2.putText(
        img,
        text,
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2,
        cv2.LINE_AA
    )

    return img


def create_control_window():
    global control_window_exists

    if not control_window_exists:
        cv2.namedWindow(CONTROL_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(CONTROL_WINDOW, CONTROL_W, CONTROL_H)
        control_window_exists = True

    draw_control_window()


def draw_control_window():
    """
    独立控制窗口。
    V20.1：重新整理为 参数 / 状态 / 快捷键 三个区域。
    不使用 trackbar，因此不存在滑块坐标与 ROI/窗口缩放之间的耦合。
    """
    global show_controls

    if not show_controls:
        return

    panel = np.full((CONTROL_H, CONTROL_W, 3), 30, dtype=np.uint8)

    # ========================================================
    # 标题
    # ========================================================
    cv2.putText(
        panel,
        "LITEBOS CONTROL PANEL",
        (25, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )

    cv2.line(
        panel,
        (20, 52),
        (CONTROL_W - 20, 52),
        (90, 90, 90),
        1,
    )

    # ========================================================
    # ① PARAMETERS
    # ========================================================
    cv2.putText(
        panel,
        "PARAMETERS",
        (25, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 205, 255),
        1,
        cv2.LINE_AA,
    )

    start_y = 108
    row_h = 34

    for i, name in enumerate(PARAM_NAMES):
        y = start_y + i * row_h
        selected = i == selected_param

        if selected:
            cv2.rectangle(
                panel,
                (20, y - 22),
                (CONTROL_W - 20, y + 9),
                (65, 65, 65),
                -1,
            )

        prefix = ">" if selected else " "

        text = f"{prefix} {name:<8} {parameter_text(i)}"

        cv2.putText(
            panel,
            text,
            (32, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.53,
            (250, 250, 250),
            1,
            cv2.LINE_AA,
        )

        # 每个参数对应的主要调节方式
        if i == 0:
            hint = "Q / A  large step"
        elif i == 1:
            hint = "W / S  large step"
        else:
            hint = "LEFT / RIGHT  adjust"

        cv2.putText(
            panel,
            hint,
            (235, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (165, 165, 165),
            1,
            cv2.LINE_AA,
        )

    # ========================================================
    # ② EXPERIMENT STATUS
    # ========================================================
    cv2.line(
        panel,
        (20, 220),
        (CONTROL_W - 20, 220),
        (90, 90, 90),
        1,
    )

    cv2.putText(
        panel,
        "EXPERIMENT STATUS",
        (25, 247),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 205, 255),
        1,
        cv2.LINE_AA,
    )

    roi_status = "ON" if roi is not None else "FULL FRAME"
    record_status = "ON" if recording else "OFF"
    original_status = "ON" if show_original else "OFF"
    background_status = "READY" if background is not None else "NOT CAPTURED"
    map_name = colormaps[current_map][0]

    status_lines = [
        f"Background : {background_status}",
        f"ROI        : {roi_status}",
        f"Original   : {original_status}",
        f"Recording  : {record_status}",
        f"Colormap   : {map_name}",
    ]

    y = 275
    for line in status_lines:
        cv2.putText(
            panel,
            line,
            (30, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        y += 24

    # ========================================================
    # ③ SHORTCUTS
    # ========================================================
    cv2.line(
        panel,
        (20, 410),
        (CONTROL_W - 20, 410),
        (90, 90, 90),
        1,
    )

    cv2.putText(
        panel,
        "SHORTCUTS",
        (25, 437),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 205, 255),
        1,
        cv2.LINE_AA,
    )

    shortcut_lines = [
        "H  Panel       I  ROI          C  Clear ROI",
        "R  Reset       SPACE  Background",
        "O  Original    V  Record       1-4  Colormap",
        "ESC  Exit",
    ]

    y = 463
    for line in shortcut_lines:
        cv2.putText(
            panel,
            line,
            (30, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (190, 190, 190),
            1,
            cv2.LINE_AA,
        )
        y += 17

    cv2.imshow(CONTROL_WINDOW, panel)


def close_control_window():
    global show_controls, control_window_exists

    show_controls = False

    if control_window_exists:
        try:
            cv2.destroyWindow(CONTROL_WINDOW)
        except Exception:
            pass

    control_window_exists = False


def toggle_control_window():
    global show_controls

    if show_controls:
        close_control_window()
        print("Controls = OFF")
    else:
        show_controls = True
        create_control_window()
        print("Controls = ON")


# ============================================================
# 键盘
# ============================================================

def is_up(key):
    return key in (2490368, 82)


def is_down(key):
    return key in (2621440, 84)


def is_left(key):
    return key in (2424832, 81)


def is_right(key):
    return key in (2555904, 83)


# ============================================================
# ROI安全裁剪
# ============================================================

def get_safe_roi(frame, selected_roi):
    if selected_roi is None:
        return None

    h, w = frame.shape[:2]

    x, y, rw, rh = [int(v) for v in selected_roi]

    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))

    rw = max(1, min(rw, w - x))
    rh = max(1, min(rh, h - y))

    if rw <= 1 or rh <= 1:
        return None

    return x, y, rw, rh


# ============================================================
# BOS处理
# ============================================================

def process_bos(frame, bg):
    """
    ROI只参与计算，不改变主窗口的显示坐标系统。

    ROI模式下：
        只计算ROI区域，然后放大到完整主窗口，
        这样既能突出ROI，又不会导致控制界面坐标变化。
    """
    global roi

    h, w = frame.shape[:2]

    safe_roi = get_safe_roi(frame, roi)

    if safe_roi is not None:
        x, y, rw, rh = safe_roi

        current = frame[y:y + rh, x:x + rw]
        base = bg[y:y + rh, x:x + rw]

        diff = cv2.absdiff(current, base)

        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

        gray = cv2.GaussianBlur(
            gray,
            (blur_size, blur_size),
            0
        )

        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(8, 8)
        )

        enhanced = clahe.apply(gray)

        enhanced = cv2.convertScaleAbs(
            enhanced,
            alpha=gain
        )

        cmap = colormaps[current_map][1]

        if cmap is None:
            roi_bos = cv2.cvtColor(
                enhanced,
                cv2.COLOR_GRAY2BGR
            )
        else:
            roi_bos = cv2.applyColorMap(
                enhanced,
                cmap
            )

        # ROI放大到完整主画布
        bos_img = cv2.resize(
            roi_bos,
            (w, h),
            interpolation=cv2.INTER_LINEAR
        )

        return bos_img

    # ========================================================
    # 全画面 BOS
    # ========================================================

    diff = cv2.absdiff(frame, bg)

    gray = cv2.cvtColor(
        diff,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.GaussianBlur(
        gray,
        (blur_size, blur_size),
        0
    )

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    enhanced = cv2.convertScaleAbs(
        enhanced,
        alpha=gain
    )

    cmap = colormaps[current_map][1]

    if cmap is None:
        bos_img = cv2.cvtColor(
            enhanced,
            cv2.COLOR_GRAY2BGR
        )
    else:
        bos_img = cv2.applyColorMap(
            enhanced,
            cmap
        )

    return bos_img


# ============================================================
# 主窗口信息
# ============================================================

def draw_main_information(img):
    """
    只有控制窗口打开时，主窗口才显示参数/状态信息。
    关闭控制窗口后，主窗口恢复干净显示。
    """

    if not show_controls:
        return img

    result = img.copy()

    h, w = result.shape[:2]

    # 半透明信息区
    overlay = result.copy()

    box_w = min(240, w - 20)
    box_h = 100

    cv2.rectangle(
        overlay,
        (10, 10),
        (10 + box_w, 10 + box_h),
        (20, 20, 20),
        -1
    )

    result = cv2.addWeighted(
        overlay,
        0.72,
        result,
        0.28,
        0
    )

    # 参数
    cv2.putText(
        result,
        f"Gain   {gain:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        result,
        f"CLAHE  {clip_limit:.1f}",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        result,
        f"Blur   {blur_size}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    roi_status = "ON" if roi is not None else "OFF"

    cv2.putText(
        result,
        f"ROI    {roi_status}",
        (130, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        result,
        f"FPS    {fps:.1f}",
        (130, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        result,
        f"Mode   {colormaps[current_map][0]}",
        (130, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return result


# ============================================================
# 原图 PIP
# ============================================================

def add_original_pip(bos_img, frame):
    if not show_original:
        return bos_img

    result = bos_img.copy()

    h, w = result.shape[:2]

    # ROI模式下，PIP显示当前ROI对应的原始区域
    safe_roi = get_safe_roi(frame, roi)

    if safe_roi is not None:
        x, y, rw, rh = safe_roi
        original_view = frame[y:y + rh, x:x + rw]
    else:
        original_view = frame

    if original_view.size == 0:
        return result

    pip_w = max(180, int(w * 0.20))
    pip_h = max(110, int(h * 0.20))

    oh, ow = original_view.shape[:2]

    scale = min(
        pip_w / max(1, ow),
        pip_h / max(1, oh)
    )

    new_w = max(1, int(ow * scale))
    new_h = max(1, int(oh * scale))

    small = cv2.resize(
        original_view,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    margin = 14

    x1 = w - new_w - margin
    y1 = margin

    # 控制信息开启时，避免与左上角信息区冲突
    if show_controls:
        x1 = w - new_w - margin
        y1 = margin

    x2 = min(w, x1 + new_w)
    y2 = min(h, y1 + new_h)

    if x2 <= x1 or y2 <= y1:
        return result

    result[y1:y2, x1:x2] = small[:y2 - y1, :x2 - x1]

    cv2.rectangle(
        result,
        (x1 - 1, y1 - 1),
        (x2 + 1, y2 + 1),
        (255, 255, 255),
        1
    )

    return result


# ============================================================
# 无背景画面
# ============================================================

def make_no_background_view(frame):
    result = frame.copy()

    cv2.rectangle(
        result,
        (10, 10),
        (450, 105),
        (20, 20, 20),
        -1
    )

    cv2.putText(
        result,
        "No Background Captured",
        (25, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (0, 0, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        result,
        "SPACE: Capture Background",
        (25, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return result


# ============================================================
# 启动
# ============================================================

print("=" * 65)
print("LiteBOS V20.1")
print("Runtime: Python 3.11+ (recommended), OpenCV 4.x, NumPy")
print("=" * 65)
print("H       : Open / Close Control Window")
print("Q / A   : Gain +/- (Large Step)")
print("W / S   : CLAHE +/- (Large Step)")
print("UP/DOWN : Select Parameter")
print("LEFT/RIGHT : Adjust Parameter")
print("SPACE   : Capture Background")
print("I       : Select ROI")
print("V       : Start/Stop Recording")
print("C       : Clear ROI")
print("R       : Reset Experiment State")
print("O       : Toggle Original PIP")
print("1       : Gray")
print("2       : JET")
print("3       : TURBO")
print("4       : HOT")
print("ESC     : Exit")
print("=" * 65)

cv2.namedWindow(
    MAIN_WINDOW,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    MAIN_WINDOW,
    1280,
    720
)

# ============================================================
# 主循环
# ============================================================

while True:

    start_record_pending = False

    ret, frame = cap.read()

    if not ret:
        print("读取摄像头失败。")
        break

    # --------------------------------------------------------
    # FPS
    # --------------------------------------------------------

    current_time = time.time()
    dt = current_time - prev_time

    if dt > 0:
        fps = 1.0 / dt

    prev_time = current_time

    # --------------------------------------------------------
    # 键盘
    # --------------------------------------------------------

    key = cv2.waitKeyEx(1)

    # OpenCV waitKeyEx 可能返回 -1
    if key < 0:
        key = -1

    # --------------------------------------------------------
    # H：控制窗口
    # --------------------------------------------------------

    if key in (ord("h"), ord("H")):
        toggle_control_window()

    # --------------------------------------------------------
    # 控制窗口是否被用户点击 X 关闭
    # --------------------------------------------------------

    if show_controls and control_window_exists:
        try:
            visible = cv2.getWindowProperty(
                CONTROL_WINDOW,
                cv2.WND_PROP_VISIBLE
            )

            if visible < 1:
                close_control_window()

        except Exception:
            close_control_window()

    # --------------------------------------------------------
    # 控制参数
    # --------------------------------------------------------

    if show_controls:

        if is_up(key):
            selected_param -= 1
            if selected_param < 0:
                selected_param = len(PARAM_NAMES) - 1

        elif is_down(key):
            selected_param += 1
            if selected_param >= len(PARAM_NAMES):
                selected_param = 0

        elif is_left(key):
            # SHIFT无法稳定通过waitKeyEx判断，因此这里使用小步调整
            set_param_value(
                selected_param,
                -1,
                large_step=False
            )

        elif is_right(key):
            set_param_value(
                selected_param,
                +1,
                large_step=False
            )

        # Q/A：Gain 大步调整（不受当前 selected_param 影响）
        elif key in (ord("q"), ord("Q")):
            set_param_value(
                0,
                +1,
                large_step=True
            )

        elif key in (ord("a"), ord("A")):
            set_param_value(
                0,
                -1,
                large_step=True
            )

        # W/S：CLAHE 大步调整（不受当前 selected_param 影响）
        elif key in (ord("w"), ord("W")):
            set_param_value(
                1,
                +1,
                large_step=True
            )

        elif key in (ord("s"), ord("S")):
            set_param_value(
                1,
                -1,
                large_step=True
            )

        draw_control_window()

    # --------------------------------------------------------
    # SPACE：采集背景
    # --------------------------------------------------------

    if key == 32 :
        background = frame.copy()
        print("Background Captured")

    # --------------------------------------------------------
    # I：选择 ROI
    # --------------------------------------------------------

    if key in (ord("i"), ord("I")):

        # ROI选择期间暂时关闭控制窗口，避免窗口干扰
        was_control_on = show_controls

        if was_control_on:
            close_control_window()

        temp = frame.copy()

        selected = cv2.selectROI(
            "Select ROI",
            temp,
            False,
            False
        )

        cv2.destroyWindow("Select ROI")

        if selected[2] > 1 and selected[3] > 1:
            roi = tuple(int(v) for v in selected)
            print(f"ROI = {roi}")
        else:
            print("ROI selection cancelled.")

        # 恢复控制窗口
        if was_control_on:
            show_controls = True
            create_control_window()

    # --------------------------------------------------------
    # C：清除 ROI
    # --------------------------------------------------------
    # 只清除当前 ROI，不影响已经采集的背景。

    if key in (ord("c"), ord("C")):
        roi = None
        print("ROI Cleared")

    # --------------------------------------------------------
    # R：重置试验状态
    # --------------------------------------------------------
    # 只重置实验状态：
    #   1. 清除已采集背景
    #   2. 清除 ROI
    # 参数、伪彩色、PIP、控制窗口等软件状态保持不变。

    if key in (ord("r"), ord("R")):
        background = None
        roi = None
        print("Experiment State Reset")
    # --------------------------------------------------------
    # O：原图 PIP
    # --------------------------------------------------------

    if key in (ord("o"), ord("O")):
        show_original = not show_original
        print(
            f"Original Image = "
            f"{'ON' if show_original else 'OFF'}"
        )

    # --------------------------------------------------------
    # 伪彩色
    # --------------------------------------------------------

    if key in (
        ord("1"),
        ord("2"),
        ord("3"),
        ord("4")
    ):
        current_map = int(chr(key))
        print(
            f"Color Mode = "
            f"{colormaps[current_map][0]}"
        )

    # --------------------------------------------------------
    # V：视频录制 开始 / 停止
    # --------------------------------------------------------

    if key in (ord("v"), ord("V")):

        if not recording:
            # 使用当前最终显示画面作为第一帧
            # 此时 final_img 尚未生成，因此先在下面主显示阶段开始录制。
            start_record_pending = True
        else:
            stop_recording()

    # --------------------------------------------------------
    # ESC
    # --------------------------------------------------------

    if key == 27:
        break

    # ========================================================
    # BOS计算
    # ========================================================

    if background is not None:

        bos_img = process_bos(
            frame,
            background
        )

        # 原图 PIP
        final_img = add_original_pip(
            bos_img,
            frame
        )

        # 参数/状态信息
        final_img = draw_main_information(
            final_img
        )

    else:

        final_img = make_no_background_view(
            frame
        )

        # 控制窗口打开时才显示控制信息
        final_img = draw_main_information(
            final_img
        )

    # ========================================================
    # 主窗口
    # ========================================================

    # ========================================================
    # 视频录制
    # ========================================================

    if start_record_pending:
        if start_recording(final_img):
            # 开始录制时，把带有录制状态的当前画面作为首帧
            final_img = draw_recording_status(final_img)

    if recording and video_writer is not None:
        final_img = draw_recording_status(final_img)
        video_writer.write(final_img)

    cv2.imshow(
        MAIN_WINDOW,
        final_img
    )

    # ========================================================
    # 检测主窗口 X
    # ========================================================

    try:
        visible = cv2.getWindowProperty(
            MAIN_WINDOW,
            cv2.WND_PROP_VISIBLE
        )

        if visible < 1:
            break

    except Exception:
        pass

# ============================================================
# 退出
# ============================================================

if recording:
    stop_recording()

cap.release()

try:
    cv2.destroyAllWindows()
except Exception:
    pass

print("LiteBOS V20.1 exited.")

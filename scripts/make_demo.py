# scripts/make_demo.py
#
# [Final Project] 데모 영상 합성 (1~3분 MP4, E-class 제출용 / GitHub에는 올리지 않음)
#   입력
#     results/demo/<이름>_pred.csv          p4_predict.py: 프레임별 표시 종목(=배경), 확신도, 정답
#     results/demo/unity/<이름>_unity.mp4   Unity Tools > Winter Demo Capture: 초록 배경의 Mixamo 캐릭터
#     data/backgrounds/<클래스>.png          make_backgrounds.py: 게임풍 경기장 배경
#     data/test_videos/<클래스>/<이름>.*     직접 촬영한 테스트 영상 (작은 화면으로 넣고 얼굴은 흐리게)
#     data/test_keypoints/...npz            얼굴 위치(화면 좌표 0~10번 점)
#   출력: results/demo/demo.mp4
#
#   python scripts/make_demo.py

from pathlib import Path
import glob
import subprocess
import numpy as np
import pandas as pd
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "results" / "demo"
W, H, FPS = 1920, 1080, 30
CLIP_MAX = 150                            # 영상마다 최대 5초
# 영상마다 보여 줄 구간(초): data/test_segments.csv (휴대폰을 켜고 끄러 오가는 장면을 뺀 동작 구간)
# 첫 판정은 30프레임(1초) 뒤에 나오므로 1초 이전은 쓰지 않는다.
# 아래 영상은 몸을 앞으로 숙이며 머리와 다리 일부가 화면 밖으로 나가 MediaPipe 다리 좌표가 틀어진 구간(3.5초 이후)을 뺀다.
DEMO_OVERRIDE = {"Ski_Jumping_test_02": (2.0, 3.4)}
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
KO = {"Alpine_Skiing": "알파인스키", "Cross_Country_Skiing": "크로스컨트리", "Curling": "컬링",
      "Figure_Skating": "피겨스케이팅", "Ice_Hockey": "아이스하키", "Ski_Jumping": "스키점프",
      "Snowboarding": "스노보드", "Speed_Skating": "스피드스케이팅"}


def font(size):
    return ImageFont.truetype(FONT, size, index=1)   # index 1 = 한국어


BG = {k: cv2.resize(cv2.imread(str(ROOT / "data" / "backgrounds" / f"{k}.png")), (W, H)) for k in KO}


def key_character(frame):
    """초록 배경 제거 → (BGR, alpha 0~1)"""
    f = frame.astype(np.int16)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    diff = g - np.maximum(r, b)
    alpha = np.clip((80 - diff) / 60.0, 0, 1).astype(np.float32)
    f[..., 1] = np.minimum(g, np.maximum(r, b))       # 가장자리 초록 번짐 제거
    return f.astype(np.uint8), alpha


def paste(canvas, img, alpha, x, y):
    h, w = img.shape[:2]
    roi = canvas[y:y + h, x:x + w].astype(np.float32)
    a = alpha[..., None]
    canvas[y:y + h, x:x + w] = (img * a + roi * (1 - a)).astype(np.uint8)


def hud(pred, conf, true):
    """왼쪽 위 예측 표시판 (RGBA)"""
    panel = Image.new("RGBA", (620, 230), (0, 0, 0, 0))
    d = ImageDraw.Draw(panel)
    d.rounded_rectangle((0, 0, 619, 229), 28, fill=(15, 23, 42, 248))
    d.text((34, 22), "AI 판정", font=font(30), fill=(148, 163, 184))
    d.text((34, 58), KO[pred], font=font(64), fill=(255, 255, 255))
    d.rounded_rectangle((34, 160, 470, 184), 12, fill=(51, 65, 85))
    d.rounded_rectangle((34, 160, 34 + int(436 * conf), 184), 12, fill=(56, 189, 248))
    d.text((486, 152), f"{conf * 100:.0f}%", font=font(32), fill=(255, 255, 255))
    ok = pred == true
    tag = f"정답 {KO[true]}  " + ("O" if ok else "X")
    d.text((34, 192), tag, font=font(26), fill=(74, 222, 128) if ok else (248, 113, 113))
    return np.array(panel)


def blend_rgba(canvas, rgba, x, y):
    h, w = rgba.shape[:2]
    paste(canvas, cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2BGR), rgba[..., 3] / 255.0, x, y)


class Original:
    """테스트 영상을 30fps 시간축으로 읽어 작게 줄이고 얼굴을 흐리게"""

    def __init__(self, label, name, offset):
        path = [p for p in glob.glob(str(ROOT / "data" / "test_videos" / label / f"{name}.*"))][0]
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.idx, self.frame = -1, None
        z = np.load(ROOT / "data" / "test_keypoints" / label / f"{name}.npz")
        img = z["image_data"]
        self.face = {}
        for t in np.unique(img[:, 0]).astype(int):
            pts = img[(img[:, 0] == t) & (img[:, 1] <= 10)][:, 2:4]
            self.face[t] = pts
        self.offset = offset

    def get(self, f, size=(304, 540)):
        t = f + self.offset                                # npz(30fps) 프레임 번호
        want = int(round(t / 30.0 * self.fps))
        while self.idx < want:
            ok, fr = self.cap.read()
            if not ok:
                break
            self.idx += 1
            self.frame = fr
        fr = cv2.resize(self.frame, size, interpolation=cv2.INTER_AREA)
        pts = self.face.get(t)
        if pts is None and self.face:
            pts = self.face[min(self.face, key=lambda k: abs(k - t))]
        if pts is not None and len(pts):
            px = pts * [size[0], size[1]]
            cx, cy = px.mean(0)
            r = max(np.ptp(px[:, 0]), np.ptp(px[:, 1])) * 1.1 + 22
            x0, y0 = int(max(0, cx - r)), int(max(0, cy - r * 1.25))
            x1, y1 = int(min(size[0], cx + r)), int(min(size[1], cy + r))
            if x1 > x0 and y1 > y0:
                fr[y0:y1, x0:x1] = cv2.GaussianBlur(fr[y0:y1, x0:x1], (0, 0), 14)
        return fr


def intro(n=105):
    """처음 3.5초: 제목과 클래스 이름 (안내상 '처음에 클래스 이름 자막'만)"""
    base = cv2.GaussianBlur(BG["Ski_Jumping"], (0, 0), 6)
    img = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB)).convert("RGBA")
    over = Image.new("RGBA", (W, H), (10, 16, 40, 150))
    d = ImageDraw.Draw(over)
    d.text((W // 2, 300), "WINTER MOTION GAME", font=font(96), fill="white", anchor="mm")
    d.text((W // 2, 400), "동작을 따라 하면 경기장이 바뀝니다", font=font(44), fill=(186, 230, 253), anchor="mm")
    names = list(KO.values())
    for i, nm in enumerate(names):
        x = W // 2 + (i % 4 - 1.5) * 380
        y = 560 + (i // 4) * 110
        d.rounded_rectangle((x - 170, y - 40, x + 170, y + 40), 20, fill=(255, 255, 255, 230))
        d.text((x, y), nm, font=font(40), fill=(30, 41, 59), anchor="mm")
    frame = cv2.cvtColor(np.array(Image.alpha_composite(img, over).convert("RGB")), cv2.COLOR_RGB2BGR)
    return [frame] * n


def clip_frames(name, label, seg):
    pred = pd.read_csv(DEMO / f"{name}_pred.csv")
    cap = cv2.VideoCapture(str(DEMO / "unity" / f"{name}_unity.mp4"))
    z = np.load(ROOT / "data" / "test_keypoints" / label / f"{name}.npz")
    offset = int(z["data"][:, 0].min())
    orig = Original(label, name, offset)
    t0, t1 = DEMO_OVERRIDE.get(name, (max(1.0, seg.loc[name, "start"]), seg.loc[name, "end"]))
    CLIP_START = max(29, int(round(t0 * 30)) - offset)
    CLIP_LEN = min(CLIP_MAX, int(round(t1 * 30)) - offset - CLIP_START)
    f, cur, old, fade = 0, None, None, 1.0
    end = min(CLIP_START + CLIP_LEN, len(pred))
    while True:
        ok, uf = cap.read()
        if not ok or f >= end:
            break
        if f < CLIP_START:
            f += 1
            continue
        row = pred.iloc[f]
        shown = row["shown"]
        if cur is None:
            cur = shown
        elif shown != cur:                             # 배경 바뀔 때 약 0.27초 전환
            old, cur, fade = BG[cur], shown, 0.0
        canvas = BG[cur].copy() if fade >= 1 else cv2.addWeighted(old, 1 - fade, BG[cur], fade, 0)
        fade = min(1.0, fade + 1 / 8)

        char, alpha = key_character(uf)
        s = 1000 / char.shape[0]
        char = cv2.resize(char, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(alpha, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ys, xs = np.where(alpha > 0.5)
        cx = (W - char.shape[1]) // 2
        if len(ys):                                    # 발밑 그림자
            foot_y = ys.max() + 60
            fx = xs[ys > ys.max() - 40]
            shadow = canvas.copy()
            cv2.ellipse(shadow, (cx + int(fx.mean()), foot_y), (int(max(60, np.ptp(fx) * 0.7)), 18),
                        0, 0, 360, (40, 40, 60), -1, cv2.LINE_AA)
            canvas = cv2.addWeighted(shadow, 0.35, canvas, 0.65, 0)
        paste(canvas, char, alpha, cx, 60)

        blend_rgba(canvas, hud(shown, float(row["shown_conf"]), row["true"]), 50, 50)
        o = orig.get(f)
        cv2.rectangle(canvas, (W - 360, H - 600), (W - 44, H - 48), (255, 255, 255), -1, cv2.LINE_AA)
        canvas[H - 594:H - 54, W - 354:W - 50] = o
        cv2.putText(canvas, "INPUT", (W - 340, H - 610), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        yield canvas
        f += 1


def main():
    names = sorted(Path(p).name.replace("_pred.csv", "") for p in glob.glob(str(DEMO / "*_pred.csv")))
    seg = pd.read_csv(ROOT / "data" / "test_segments.csv").set_index("name")
    out = DEMO / "demo.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                           "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                          stdin=subprocess.PIPE)
    n = 0
    for fr in intro():
        ff.stdin.write(fr.tobytes()); n += 1
    for name in names:
        label = name.rsplit("_test_", 1)[0]
        for fr in clip_frames(name, label, seg):
            ff.stdin.write(fr.tobytes()); n += 1
        print(name, n)
    ff.stdin.close()
    ff.wait()
    print(f"✅ {out}  ({n / FPS:.1f}초)")


if __name__ == "__main__":
    main()

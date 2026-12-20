# scripts/make_backgrounds.py
# 데모용 게임풍 경기장 배경 8장 (1920x1080) 생성 → data/backgrounds/<클래스>.png
# 캐릭터는 화면 가운데 아래에 서므로 가운데 아래쪽은 단순하게 둔다.
import math
import random
import os
import cairocffi as cairo

W, H = 1920, 1080
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "backgrounds")
os.makedirs(OUT, exist_ok=True)


def hexc(h, a=1.0):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (a,)


def vgrad(c, y0, y1, stops):
    g = cairo.LinearGradient(0, y0, 0, y1)
    for t, col in stops:
        g.add_color_stop_rgba(t, *hexc(col))
    c.set_source(g)


def rect(c, x, y, w, h, col):
    c.set_source_rgba(*hexc(col) if isinstance(col, str) else col)
    c.rectangle(x, y, w, h)
    c.fill()


def poly(c, pts, col):
    c.set_source_rgba(*hexc(col) if isinstance(col, str) else col)
    c.move_to(*pts[0])
    for p in pts[1:]:
        c.line_to(*p)
    c.close_path()
    c.fill()


def rrect(c, x, y, w, h, r, col):
    c.set_source_rgba(*hexc(col) if isinstance(col, str) else col)
    c.new_sub_path()
    c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    c.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    c.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    c.close_path()
    c.fill()


def sky(c, top, bottom, horizon):
    vgrad(c, 0, horizon, [(0, top), (1, bottom)])
    c.rectangle(0, 0, W, horizon + 2)
    c.fill()


def mountains(c, base, peaks, col, snow="#ffffff"):
    pts = [(0, base)]
    for x, y in peaks:
        pts.append((x, y))
    pts.append((W, base))
    poly(c, pts, col)
    for (x, y), (x2, y2) in zip(peaks, peaks[1:] + [(W, base)]):
        pass
    for i, (x, y) in enumerate(peaks):
        if y < base - 120:
            poly(c, [(x, y), (x - 55, y + 70), (x - 20, y + 58), (x + 5, y + 78), (x + 30, y + 60), (x + 58, y + 72)], snow)


def tree(c, x, y, s, col="#2f6b4f", snow=True):
    for k in range(3):
        w = s * (1.0 - 0.25 * k)
        top = y - s * (0.9 + 0.55 * k)
        poly(c, [(x, top), (x - w / 2, top + s * 0.8), (x + w / 2, top + s * 0.8)], col)
        if snow:
            poly(c, [(x, top), (x - w / 5, top + s * 0.28), (x + w / 5, top + s * 0.28)], "#ffffff")
    rect(c, x - s * 0.06, y - s * 0.1, s * 0.12, s * 0.2, "#6b4a2b")


def snowflakes(c, n, seed, alpha=0.7):
    rnd = random.Random(seed)
    for _ in range(n):
        c.set_source_rgba(1, 1, 1, alpha * rnd.uniform(0.4, 1))
        c.arc(rnd.uniform(0, W), rnd.uniform(0, H * 0.75), rnd.uniform(2, 5), 0, 2 * math.pi)
        c.fill()


def crowd(c, y0, y1, seed, cols=("#ff6b6b", "#ffd93d", "#6bcBff", "#b388ff", "#ffffff", "#ff9f43")):
    rect(c, 0, y0, W, y1 - y0, "#2c3e66")
    rnd = random.Random(seed)
    for row in range(int((y1 - y0) / 22)):
        for i in range(0, W, 24):
            c.set_source_rgba(*hexc(rnd.choice(cols), 0.9))
            c.arc(i + rnd.uniform(-4, 4) + (row % 2) * 12, y0 + 14 + row * 22, 7, 0, 2 * math.pi)
            c.fill()


def banner(c, x, y, text, bg="#e63946", fg="#ffffff", size=46):
    c.select_font_face("Noto Sans CJK JP", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    c.set_font_size(size)
    ext = c.text_extents(text)
    w, h = ext[4] + 60, size * 1.6
    rrect(c, x + 6, y + 8, w, h, 16, (0, 0, 0, 0.25))
    rrect(c, x, y, w, h, 16, bg)
    c.set_source_rgba(*hexc(fg))
    c.move_to(x + 30, y + h * 0.72)
    c.show_text(text)


def flags(c, y, seed, n=18):
    rnd = random.Random(seed)
    cols = ["#e63946", "#ffd93d", "#2a9d8f", "#457b9d", "#f4a261"]
    for i in range(n):
        x = 40 + i * (W - 80) / (n - 1)
        poly(c, [(x, y), (x + 50, y), (x + 25, y + 40)], cols[i % len(cols)])
    c.set_source_rgba(1, 1, 1, 0.8)
    c.set_line_width(3)
    c.move_to(0, y)
    c.line_to(W, y)
    c.stroke()


def save(surf, name):
    surf.write_to_png(os.path.join(OUT, f"{name}.png"))
    print("saved", name)


def new():
    s = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    return s, cairo.Context(s)


# ---------------------------------------------------------------- Ski_Jumping
s, c = new()
sky(c, "#1b2a6b", "#6a7fdb", 700)
snowflakes(c, 80, 1, 0.5)
mountains(c, 700, [(150, 430), (420, 300), (700, 460), (1000, 360), (1300, 470), (1650, 320), (1900, 450)], "#4a5aa8")
rect(c, 0, 700, W, 380, "#eef4ff")
# 점프대 (왼쪽 위에서 오른쪽 아래로)
poly(c, [(120, 120), (210, 120), (980, 690), (900, 700)], "#c9d6ff")
poly(c, [(100, 110), (230, 110), (230, 150), (100, 150)], "#e63946")
c.set_source_rgba(*hexc("#8fa3e6"))
c.set_line_width(8)
for k in range(8):
    x = 170 + k * 100
    yy = 120 + (x - 165) * 0.74
    c.move_to(x, yy)
    c.line_to(x, 700)
    c.stroke()
poly(c, [(900, 700), (990, 690), (1060, 700)], "#c9d6ff")
# 착지 언덕
vgrad(c, 690, 1080, [(0, "#ffffff"), (1, "#cfe0ff")])
c.move_to(0, 760)
c.curve_to(600, 700, 1300, 760, W, 900)
c.line_to(W, H)
c.line_to(0, H)
c.close_path()
c.fill()
for k, col in enumerate(["#e63946", "#2a9d8f", "#457b9d"]):
    c.set_source_rgba(*hexc(col, 0.8))
    c.set_line_width(6)
    c.move_to(1250 + k * 160, 790 + k * 25)
    c.line_to(1250 + k * 160, 1080)
    c.stroke()
flags(c, 680, 2)
banner(c, 1380, 70, "SKI JUMP", "#e63946")
save(s, "Ski_Jumping")

# ---------------------------------------------------------------- Alpine_Skiing
s, c = new()
sky(c, "#4fc3f7", "#e1f5fe", 560)
c.set_source_rgba(1, 0.95, 0.6, 1)
c.arc(1650, 150, 70, 0, 2 * math.pi)
c.fill()
mountains(c, 620, [(100, 300), (380, 180), (650, 330), (950, 140), (1250, 300), (1550, 200), (1850, 320)], "#5c7cfa")
mountains(c, 700, [(0, 520), (300, 430), (700, 520), (1100, 400), (1500, 500), (1920, 430)], "#748ffc")
vgrad(c, 560, 1080, [(0, "#ffffff"), (1, "#dbe7ff")])

vgrad(c, 560, 1080, [(0, "#ffffff"), (1, "#d0dcff")])
poly(c, [(0, 640), (W, 560), (W, H), (0, H)], (0.94, 0.96, 1, 1))
# 기문 (빨강·파랑)
for k, (x, y, col) in enumerate([(300, 720, "#e63946"), (620, 660, "#1d4ed8"), (1380, 650, "#e63946"),
                                  (1680, 700, "#1d4ed8"), (180, 900, "#1d4ed8"), (1760, 920, "#e63946")]):
    sc = 0.6 + (y - 600) / 500
    c.set_source_rgba(*hexc(col))
    c.set_line_width(6 * sc)
    c.move_to(x, y)
    c.line_to(x, y - 120 * sc)
    c.stroke()
    poly(c, [(x, y - 120 * sc), (x + 60 * sc, y - 100 * sc), (x, y - 70 * sc)], col)
for x in (120, 1550, 1800, 980):
    tree(c, x, 640 if x != 980 else 600, 70)
banner(c, 70, 60, "ALPINE", "#1d4ed8")
save(s, "Alpine_Skiing")

# ---------------------------------------------------------------- Snowboarding
s, c = new()
sky(c, "#ff7eb3", "#ffd6a5", 600)
snowflakes(c, 40, 3, 0.4)
mountains(c, 640, [(0, 380), (350, 250), (760, 380), (1150, 230), (1500, 360), (1920, 260)], "#9b5de5")
# 하프파이프 (뒤쪽 벽 → 바닥)
vgrad(c, 600, 1000, [(0, "#efe7ff"), (1, "#c9b8f5")])
c.rectangle(0, 600, W, 480)
c.fill()
vgrad(c, 600, 1080, [(0, "#ffffff"), (1, "#e3d7ff")])
c.move_to(0, 600)
c.curve_to(250, 600, 300, 900, 600, 920)
c.line_to(1320, 920)
c.curve_to(1620, 900, 1670, 600, W, 600)
c.line_to(W, H)
c.line_to(0, H)
c.close_path()
c.fill()
c.set_source_rgba(*hexc("#c8b6ff"))
c.set_line_width(5)
for k in range(5):
    c.move_to(80 + k * 30, 600 + k * 4)
    c.curve_to(300, 640 + k * 30, 350, 880, 600, 900 + k * 5)
    c.stroke()
for x in (60, 260, 1700, 1860):
    tree(c, x, 600, 80, "#3a5a40")
banner(c, 70, 60, "SNOWBOARD", "#9b5de5")
banner(c, 1460, 60, "HALFPIPE", "#ff7eb3", size=36)
save(s, "Snowboarding")

# ---------------------------------------------------------------- Speed_Skating
s, c = new()
rect(c, 0, 0, W, H, "#0b1d3a")
crowd(c, 120, 430, 4)
rect(c, 0, 80, W, 40, "#14284f")
for i in range(6):
    c.set_source_rgba(1, 1, 0.8, 0.9)
    c.arc(160 + i * 320, 60, 18, 0, 2 * math.pi)
    c.fill()
rect(c, 0, 430, W, 30, "#e63946")
vgrad(c, 460, 1080, [(0, "#dff6ff"), (1, "#b8e7ff")])
c.rectangle(0, 460, W, 620)
c.fill()
# 타원 트랙 레인
for k, col in enumerate(["#e63946", "#ffffff", "#1d4ed8", "#ffffff"]):
    c.set_source_rgba(*hexc(col, 0.85))
    c.set_line_width(6)
    c.save()
    c.translate(W / 2, 1000)
    c.scale(1.0, 0.33)
    c.arc(0, 0, 1050 - k * 90, math.pi, 2 * math.pi)
    c.restore()
    c.stroke()
banner(c, 70, 470, "SPEED SKATING", "#1d4ed8")
banner(c, 1500, 470, "500 M", "#e63946", size=40)
save(s, "Speed_Skating")

# ---------------------------------------------------------------- Figure_Skating
s, c = new()
rect(c, 0, 0, W, H, "#1a0b3a")
crowd(c, 160, 450, 5, ("#ff8fab", "#ffc8dd", "#cdb4db", "#bde0fe", "#ffffff"))
for x, col in [(300, (1, 0.8, 0.95, 0.18)), (960, (0.8, 0.9, 1, 0.22)), (1620, (1, 0.8, 0.95, 0.18))]:
    c.set_source_rgba(*col)
    poly(c, [(x - 30, 0), (x + 30, 0), (x + 320, 1080), (x - 320, 1080)], col)
rect(c, 0, 450, W, 40, "#ff8fab")
vgrad(c, 490, 1080, [(0, "#f1f7ff"), (1, "#d6e6ff")])
c.rectangle(0, 490, W, 590)
c.fill()
c.set_source_rgba(1, 1, 1, 0.6)
for k in range(30):
    rnd = random.Random(k)
    c.arc(rnd.uniform(0, W), rnd.uniform(520, 1060), rnd.uniform(2, 4), 0, 2 * math.pi)
    c.fill()
c.set_source_rgba(*hexc("#ffd6e8", 0.9))
c.set_line_width(5)
c.save()
c.translate(W / 2, 900)
c.scale(1, 0.3)
c.arc(0, 0, 500, 0, 2 * math.pi)
c.restore()
c.stroke()
banner(c, 70, 60, "FIGURE SKATING", "#ff4d8d")
save(s, "Figure_Skating")

# ---------------------------------------------------------------- Curling
s, c = new()
rect(c, 0, 0, W, H, "#102a43")
crowd(c, 100, 380, 6)
rect(c, 0, 380, W, 40, "#2a9d8f")
vgrad(c, 420, 1080, [(0, "#f4fbff"), (1, "#dcecf7")])
c.rectangle(0, 420, W, 660)
c.fill()
# 하우스 (원형 표적) - 원근감 있게 타원
for r, col in [(330, "#1d4ed8"), (250, "#ffffff"), (165, "#e63946"), (70, "#ffffff")]:
    c.set_source_rgba(*hexc(col))
    c.save()
    c.translate(W / 2, 560)
    c.scale(1, 0.32)
    c.arc(0, 0, r, 0, 2 * math.pi)
    c.restore()
    c.fill()
c.set_source_rgba(0.3, 0.3, 0.4, 0.5)
c.set_line_width(3)
c.move_to(W / 2, 430)
c.line_to(W / 2, 1080)
c.stroke()
c.move_to(0, 560)
c.line_to(W, 560)
c.stroke()
# 스톤
for x, y, col in [(800, 600, "#ffd93d"), (1120, 540, "#e63946"), (1300, 640, "#ffd93d")]:
    c.set_source_rgba(0.35, 0.35, 0.4, 1)
    c.save(); c.translate(x, y); c.scale(1, 0.45); c.arc(0, 0, 38, 0, 2 * math.pi); c.restore(); c.fill()
    c.set_source_rgba(*hexc(col))
    c.save(); c.translate(x, y - 10); c.scale(1, 0.45); c.arc(0, 0, 22, 0, 2 * math.pi); c.restore(); c.fill()
banner(c, 70, 440, "CURLING", "#2a9d8f")
save(s, "Curling")

# ---------------------------------------------------------------- Ice_Hockey
s, c = new()
rect(c, 0, 0, W, H, "#111827")
crowd(c, 90, 400, 7, ("#e63946", "#ffffff", "#1d4ed8", "#ffd93d"))
rect(c, 0, 400, W, 60, "#f8fafc")
for i, txt in enumerate(["GOAL!", "ICE", "HOCKEY", "GOAL!"]):
    pass
rect(c, 0, 400, W, 8, "#1d4ed8")
rect(c, 0, 452, W, 8, "#e63946")
vgrad(c, 460, 1080, [(0, "#eef6ff"), (1, "#d3e6fb")])
c.rectangle(0, 460, W, 620)
c.fill()
rect(c, 560, 460, 18, 620, "#1d4ed8")
rect(c, 1342, 460, 18, 620, "#1d4ed8")
rect(c, 951, 460, 18, 620, "#e63946")
c.set_source_rgba(*hexc("#1d4ed8"))
c.set_line_width(6)
c.save(); c.translate(W / 2, 720); c.scale(1, 0.4); c.arc(0, 0, 170, 0, 2 * math.pi); c.restore(); c.stroke()
# 골대
c.set_source_rgba(*hexc("#e63946"))
c.set_line_width(10)
c.move_to(1600, 640); c.line_to(1600, 540); c.line_to(1800, 540); c.line_to(1800, 640); c.stroke()
c.set_source_rgba(1, 1, 1, 0.6)
c.set_line_width(2)
for k in range(1, 10):
    c.move_to(1600 + k * 20, 540); c.line_to(1610 + k * 18, 640); c.stroke()
banner(c, 70, 470, "ICE HOCKEY", "#e63946")
save(s, "Ice_Hockey")

# ---------------------------------------------------------------- Cross_Country_Skiing
s, c = new()
sky(c, "#ffb36b", "#ffe8c7", 600)
c.set_source_rgba(1, 0.85, 0.5, 1)
c.arc(1500, 380, 90, 0, 2 * math.pi)
c.fill()
mountains(c, 640, [(0, 420), (400, 300), (800, 420), (1250, 320), (1650, 430), (1920, 360)], "#a26769")
vgrad(c, 600, 1080, [(0, "#ffffff"), (1, "#ffeedd")])
c.rectangle(0, 600, W, 480)
c.fill()
for x in range(-40, W + 80, 95):
    tree(c, x, 640, 120, "#2d6a4f")
# 스키 트랙 (두 줄 홈)
for off in (-70, 70):
    c.set_source_rgba(0.75, 0.8, 0.9, 1)
    c.set_line_width(7)
    c.move_to(W / 2 + off * 0.3, 650)
    c.curve_to(W / 2 + off * 0.8, 800, W / 2 + off * 2.5, 950, W / 2 + off * 4.5, 1080)
    c.stroke()
    c.move_to(W / 2 + off * 0.3 + 20, 650)
    c.curve_to(W / 2 + off * 0.8 + 30, 800, W / 2 + off * 2.5 + 45, 950, W / 2 + off * 4.5 + 60, 1080)
    c.stroke()
banner(c, 70, 60, "CROSS-COUNTRY", "#e76f51")
save(s, "Cross_Country_Skiing")

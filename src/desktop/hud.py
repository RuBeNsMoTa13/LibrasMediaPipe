"""HUD do app desktop: a webcam ocupa a tela toda e os controles ficam pequenos por cima.

É o mesmo desenho da versão web (web/index.html), feito com OpenCV (formas) e Pillow (textos).
As posições são pensadas num quadro de 1280x720, mas o desenho é feito na resolução real
do quadro (por exemplo 1920x1080 em tela cheia): tudo é multiplicado pela escala, então
textos e ícones saem nítidos em vez de esticados. draw_hud devolve as áreas clicáveis já
em pixels do quadro, para o detectar_libras.py saber qual botão o mouse apertou.
"""
from dataclasses import dataclass, field
from pathlib import Path
import re

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # sem Pillow, os textos saem com a fonte do OpenCV
    Image = ImageDraw = ImageFont = None

W, H = 1280, 720
MARGIN = 14
PANEL_ALPHA = 0.65      # transparência dos cartões, para a mão aparecer por trás
MAX_HIST_ROWS = 5       # o histórico para de crescer aqui e passa a rolar

# Cores em BGR (o OpenCV usa BGR; o Pillow recebe as mesmas tuplas porque o quadro é BGR)
ACCENT = (248, 189, 56)   # azul claro #38bdf8
GREEN = (153, 211, 52)    # #34d399, letra acima do limiar
AMBER = (36, 191, 251)    # #fbbf24, letra abaixo do limiar
TEXT = (247, 244, 242)    # #f2f4f7
SOFT = (211, 202, 195)    # #c3cad3
MUTED = (174, 163, 154)   # #9aa3ae
PANEL = (18, 14, 12)      # #0c0e12, fundo dos cartões
BUTTON = (50, 45, 41)     # botões dentro dos cartões
TRACK = (70, 64, 60)      # trilho das barras de progresso
LINE = (62, 57, 53)       # divisórias
DARK = (16, 13, 11)       # texto em cima do azul
MODAL = (28, 23, 20)      # #14171c, fundo do manual de atalhos

FONT_FILES = {
    False: ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    True: ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
           "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
           "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
}
_fonts = {}
_S = 1.0  # escala do quadro em relação a 1280x720 (definida a cada draw_hud)


def _p(v):
    """Coordenada do layout (1280x720) em pixels do quadro."""
    return int(round(v * _S))


def _font(size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = None
        if ImageFont is not None:
            for path in FONT_FILES[bold]:
                if Path(path).exists():
                    _fonts[key] = ImageFont.truetype(path, size)
                    break
    return _fonts[key]


SHORTCUTS_DESKTOP = [
    ("Enter", "Falar a frase e guardar no histórico"),
    ("V", "Voz manual ou automática (fala após 5 s)"),
    ("M", "Trocar o modelo (.task, SNN, RF, SVM)"),
    ("+ / −", "Aumentar ou diminuir o limiar (5%)"),
    ("Espaço", "Inserir espaço entre palavras"),
    ("D / Backspace", "Apagar a última letra"),
    ("C", "Limpar a frase"),
    ("Tab ou 1 / 2 / 3", "Aceitar a correção sugerida"),
    ("A", "Ligar ou desligar o corretor automático"),
    ("T", "Mostrar ou esconder o histórico"),
    ("F", "Tela cheia"),
    ("H / Esc", "Abrir ou fechar este manual"),
    ("Q", "Sair"),
]


@dataclass
class HudState:
    letter: str = None          # letra que o modelo está vendo agora (None = sem gesto)
    score: float = 0.0
    threshold: float = 0.5
    holding: bool = False       # a letra está sendo confirmada (barra enchendo)
    hold_progress: float = 0.0
    done: bool = False          # a letra acabou de entrar (barra verde por um instante)
    text: str = ""              # frase sendo escrita
    history: list = field(default_factory=list)  # [(frase, "HH:MM")], a mais nova primeiro
    show_history: bool = True
    hist_scroll: int = 0
    model_name: str = ".task"
    auto_speak: bool = False
    auto_seconds: int = 5
    stats: str = ""             # "30 FPS · 12 ms"
    autocorrect: bool = True    # corretor automático ligado (tecla A)
    suggestion: tuple = None    # (palavra escrita, [até 3 correções]) esperando Tab, 1, 2, 3 ou clique
    show_help: bool = False
    shortcuts: list = field(default_factory=lambda: list(SHORTCUTS_DESKTOP))


class _Texts:
    """Junta os textos do quadro e desenha todos numa passada só do Pillow (mais rápido)."""

    def __init__(self):
        self.items = []

    @staticmethod
    def width(s, size, bold=False):
        """Largura do texto em unidades do layout (1280x720), medida na fonte do tamanho real."""
        f = _font(max(6, round(size * _S)), bold)
        if f is not None:
            return f.getlength(s) / _S
        scale = size / 30
        return cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, scale, 1)[0][0]

    def add(self, x, y, s, size, color, bold=False, anchor="lm"):
        self.items.append((x, y, s, size, color, bold, anchor))

    def flush(self, frame):
        if not self.items:
            return
        if _font(14) is not None:
            pil = Image.fromarray(frame)
            draw = ImageDraw.Draw(pil)
            for x, y, s, size, color, bold, anchor in self.items:
                draw.text((x * _S, y * _S), s, font=_font(max(6, round(size * _S)), bold), fill=color, anchor=anchor)
            frame[:] = np.asarray(pil)
        else:
            for x, y, s, size, color, bold, anchor in self.items:
                x, y, scale = x * _S, y * _S, size * _S / 30
                (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, scale, 1)
                if anchor[0] == "r":
                    x -= tw
                elif anchor[0] == "m":
                    x -= tw / 2
                cv2.putText(frame, s, (int(x), int(y + th / 2)), cv2.FONT_HERSHEY_DUPLEX, scale,
                            color, 2 if bold else 1, cv2.LINE_AA)
        self.items = []


def rrect(img, x1, y1, x2, y2, r, color):
    """Retângulo de cantos arredondados, preenchido (coordenadas do layout 1280x720)."""
    x1, y1, x2, y2, r = _p(x1), _p(y1), _p(x2), _p(y2), _p(r)
    r = int(min(r, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


# Ícones numa grade 24x24, no mesmo formato de caminho SVG da versão web (web/index.html),
# para os dois desenharem exatamente o mesmo traço. Desenho no estilo dos ícones Lucide (licença ISC).
ICONS = {
    "speaker": "M11 5 6 9H2.5v6H6l5 4z M15.5 8.5a5 5 0 0 1 0 7 M19 5a10 10 0 0 1 0 14",
    "space": "M3 13v3a1 1 0 0 0 1 1h16a1 1 0 0 0 1-1v-3",
    "back": "M20 5H9l-7 7 7 7h11a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2z M18 9l-6 6 M12 9l6 6",
    "trash": "M3 6h18 M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6 M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2 "
             "M10 11v6 M14 11v6",
    "chat": "M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z",
    "full": "M8 3H5a2 2 0 0 0-2 2v3 M21 8V5a2 2 0 0 0-2-2h-3 M3 16v3a2 2 0 0 0 2 2h3 "
            "M16 21h3a2 2 0 0 0 2-2v-3",
    "close": "M18 6 6 18 M6 6l12 12",
}


def _svg_polylines(d):
    """Converte um caminho SVG simples (M L H V A Z, maiúsculas e minúsculas) em listas de pontos."""
    toks = re.findall(r"[MLHVAZmlhvaz]|-?(?:\d+\.?\d*|\.\d+)", d)
    out, pts, i, cmd = [], [], 0, None
    x = y = sx = sy = 0.0

    def num():
        nonlocal i
        i += 1
        return float(toks[i - 1])

    while i < len(toks):
        if toks[i].isalpha():
            cmd = toks[i]
            i += 1
            if cmd in "Zz":
                if pts:
                    out.append((pts, True))
                pts, x, y = [], sx, sy
                continue
        rel = cmd.islower()
        c = cmd.upper()
        if c == "M":
            if len(pts) > 1:
                out.append((pts, False))
            nx, ny = num(), num()
            x, y = (x + nx, y + ny) if rel else (nx, ny)
            sx, sy, pts = x, y, [(x, y)]
            cmd = "l" if rel else "L"   # pares seguidos depois do M são linhas
        elif c == "L":
            nx, ny = num(), num()
            x, y = (x + nx, y + ny) if rel else (nx, ny)
            pts.append((x, y))
        elif c == "H":
            v = num()
            x = x + v if rel else v
            pts.append((x, y))
        elif c == "V":
            v = num()
            y = y + v if rel else v
            pts.append((x, y))
        elif c == "A":
            rx, ry, _rot, large, sweep, nx, ny = (num() for _ in range(7))
            if rel:
                nx, ny = x + nx, y + ny
            pts.extend(_arc_points(x, y, rx, large, sweep, nx, ny))
            x, y = nx, ny
    if len(pts) > 1:
        out.append((pts, False))
    return out


def _arc_points(x1, y1, r, large, sweep, x2, y2, steps=16):
    """Pontos de um arco circular SVG (sem rotação, que os ícones não usam)."""
    dx, dy = (x2 - x1) / 2, (y2 - y1) / 2
    d2 = dx * dx + dy * dy
    r = max(r, d2 ** 0.5)
    k = ((r * r - d2) / d2) ** 0.5 if d2 else 0.0
    if large == sweep:
        k = -k
    cx, cy = (x1 + x2) / 2 - k * dy, (y1 + y2) / 2 + k * dx
    a1 = np.arctan2(y1 - cy, x1 - cx)
    a2 = np.arctan2(y2 - cy, x2 - cx)
    da = a2 - a1
    if sweep and da < 0:
        da += 2 * np.pi
    elif not sweep and da > 0:
        da -= 2 * np.pi
    return [(cx + r * np.cos(a1 + da * t / steps), cy + r * np.sin(a1 + da * t / steps))
            for t in range(1, steps + 1)]


_ICON_LINES = {name: _svg_polylines(d) for name, d in ICONS.items()}
_SS = 4   # supersampling: o ícone é desenhado 4x maior e reduzido, para o traço sair liso


def line(img, p1, p2, color, thickness=1, arrow=False):
    """Linha (ou seta) com coordenadas do layout 1280x720."""
    a, b, t = (_p(p1[0]), _p(p1[1])), (_p(p2[0]), _p(p2[1])), max(1, _p(thickness))
    if arrow:
        cv2.arrowedLine(img, a, b, color, t, cv2.LINE_AA, tipLength=0.4)
    else:
        cv2.line(img, a, b, color, t, cv2.LINE_AA)


def draw_icon(img, name, x, y, size, color, thickness=1.6):
    """Ícone com traço arredondado e liso: desenha numa máscara 4x maior, reduz e mistura a cor."""
    x, y, size = x * _S, y * _S, size * _S
    pad = thickness * _S + 2
    x0, y0 = int(np.floor(x - pad)), int(np.floor(y - pad))
    n = int(np.ceil(size + 2 * pad)) + 1
    ih, iw = img.shape[:2]
    if x0 < 0 or y0 < 0 or x0 + n > iw or y0 + n > ih:
        return
    s = size / 24 * _SS
    ox, oy = (x - x0) * _SS, (y - y0) * _SS
    mask = np.zeros((n * _SS, n * _SS), np.uint8)
    t = max(1, round(thickness * _S * _SS))
    for pts, closed in _ICON_LINES[name]:
        arr = np.int32([[(ox + px * s) * 16, (oy + py * s) * 16] for px, py in pts])
        cv2.polylines(mask, [arr], closed, 255, t, cv2.LINE_AA, shift=4)
    alpha = cv2.resize(mask, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    roi = img[y0:y0 + n, x0:x0 + n]
    roi[:] = (roi * (1 - alpha) + np.array(color, np.float32) * alpha).astype(np.uint8)


def draw_hand(frame, landmarks, connections, accent=ACCENT):
    """Esqueleto da mão: linhas claras e pontos na cor de destaque."""
    h, w = frame.shape[:2]
    k = h / H
    pts = [(int(p.x * w), int(p.y * h)) for p in landmarks]
    for a, b in connections:
        cv2.line(frame, pts[a], pts[b], (225, 225, 225), max(2, round(2 * k)), cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, max(4, round(5 * k)), accent, -1, cv2.LINE_AA)


def _fit_tail(s, size, max_w):
    """Corta o começo da frase quando ela não cabe (mostra sempre o fim, onde se está escrevendo)."""
    if _Texts.width(s, size) <= max_w:
        return s
    while s and _Texts.width("…" + s, size) > max_w:
        s = s[1:]
    return "…" + s


def _fit_head(s, size, max_w):
    if _Texts.width(s, size) <= max_w:
        return s
    while s and _Texts.width(s + "…", size) > max_w:
        s = s[:-1]
    return s + "…"


def draw_hud(frame, st: HudState, accent=ACCENT):
    """Desenha o HUD sobre o quadro (BGR, 16:9, de qualquer tamanho: 1280x720, 1920x1080...)
    e devolve [(nome, (x1, y1, x2, y2))] clicáveis, em pixels do quadro."""
    global _S
    _S = frame.shape[0] / H
    regions = []
    texts = _Texts()
    overlay = frame.copy()      # cartões semitransparentes: desenhados aqui e misturados de uma vez
    solids = []                 # formas opacas desenhadas depois da mistura

    # --- Cartão do sinal (canto superior esquerdo) ---
    thr = round(st.threshold * 100)
    if st.letter is None:
        letter, status, status_color = "–", "sem gesto", MUTED
    elif st.score >= st.threshold:
        letter, status, status_color = st.letter, f"{st.score * 100:.0f}% · OK", GREEN
    else:
        letter, status, status_color = st.letter, f"{st.score * 100:.0f}% · abaixo de {thr}%", AMBER
    lw = texts.width(letter, 28, True)
    sw = texts.width(status, 15, True)
    cw = max(180, 12 + lw + 10 + sw + 14)
    cx1, cy1, cx2, cy2 = MARGIN, MARGIN, MARGIN + cw, MARGIN + 62
    rrect(overlay, cx1, cy1, cx2, cy2, 10, PANEL)
    texts.add(cx1 + 12, cy1 + 25, letter, 28, TEXT, True)
    texts.add(cx1 + 12 + lw + 10, cy1 + 26, status, 15, status_color, True)
    bx1, bx2, by = cx1 + 12, cx2 - 12, cy1 + 48
    p = 1.0 if st.done else (st.hold_progress if st.holding else 0.0)
    solids.append(lambda f: rrect(f, bx1, by, bx2, by + 5, 2, TRACK))
    if p > 0:
        fill_color = GREEN if st.done else accent
        solids.append(lambda f: rrect(f, bx1, by, bx1 + max(5, (bx2 - bx1) * p), by + 5, 2, fill_color))

    # --- Botões do canto superior direito: histórico, atalhos, tela cheia ---
    size = 38
    for i, name in enumerate(("full", "help", "hist")):
        x2 = W - MARGIN - i * (size + 6)
        x1 = x2 - size
        rrect(overlay, x1, MARGIN, x2, MARGIN + size, 10, PANEL)
        regions.append((name, (x1, MARGIN, x2, MARGIN + size)))
        if name == "full":
            solids.append(lambda f, x1=x1: draw_icon(f, "full", x1 + 10, MARGIN + 10, 18, TEXT))
        elif name == "help":
            texts.add(x1 + size / 2, MARGIN + size / 2, "?", 18, TEXT, True, "mm")
        else:
            color = accent if st.show_history else TEXT
            solids.append(lambda f, x1=x1, color=color: draw_icon(f, "chat", x1 + 9, MARGIN + 9, 20, color))

    # --- Histórico (logo abaixo do botão que mostra e esconde) ---
    if st.show_history:
        hw = 280
        hx2 = W - MARGIN
        hx1 = hx2 - hw
        hy1 = MARGIN + size + 8
        n = len(st.history)
        scroll = max(0, min(st.hist_scroll, n - MAX_HIST_ROWS)) if n > MAX_HIST_ROWS else 0
        st.hist_scroll = scroll
        visible = st.history[scroll:scroll + MAX_HIST_ROWS]
        row_h = 44
        rows_h = row_h * len(visible) if visible else 40
        footer_h = 26 if n > MAX_HIST_ROWS else 0
        hy2 = hy1 + 32 + rows_h + footer_h + 6
        rrect(overlay, hx1, hy1, hx2, hy2, 14, PANEL)
        regions.append(("histcard", (hx1, hy1, hx2, hy2)))
        texts.add(hx1 + 14, hy1 + 18, "HISTÓRICO", 12, MUTED, True)
        texts.add(hx2 - 14, hy1 + 18, f"{n} frase" + ("" if n == 1 else "s"), 12, MUTED, False, "rm")
        if not visible:
            texts.add(hx1 + 14, hy1 + 32 + 20, "As frases faladas aparecem aqui", 13, MUTED)
        for i, (phrase, hour) in enumerate(visible):
            ry = hy1 + 32 + i * row_h
            solids.append(lambda f, ry=ry: line(f, (hx1 + 10, ry), (hx2 - 10, ry), LINE))
            texts.add(hx1 + 14, ry + 16, _fit_head(phrase, 15, hw - 14 - 50), 15, TEXT)
            texts.add(hx1 + 14, ry + 33, hour, 11, MUTED)
            rx1, ry1 = hx2 - 10 - 32, ry + 6
            solids.append(lambda f, rx1=rx1, ry1=ry1: rrect(f, rx1, ry1, rx1 + 32, ry1 + 32, 8, BUTTON))
            solids.append(lambda f, rx1=rx1, ry1=ry1: draw_icon(f, "speaker", rx1 + 7, ry1 + 7, 18, SOFT))
            regions.append((("repeat", scroll + i), (rx1, ry1, rx1 + 32, ry1 + 32)))
        if footer_h:
            fy = hy1 + 32 + rows_h
            solids.append(lambda f, fy=fy: line(f, (hx1 + 10, fy), (hx2 - 10, fy), LINE))
            shown_to = scroll + len(visible)
            texts.add(hx1 + 14, fy + 14, f"{scroll + 1}–{shown_to} de {n} · role com o mouse", 11, MUTED)

    # --- Frase sendo escrita (barra fina embaixo) ---
    shown = st.text
    cand = st.letter.lower() if (st.holding and st.letter and len(st.letter) == 1) else ""
    if not shown and not cand:
        area_w = 250
    else:
        shown = _fit_tail(shown, 22, 520)
        area_w = max(250, texts.width(shown, 22) + texts.width(cand, 22) + 4)
    speak_label_w = texts.width("Falar", 15, True)
    falar_w = 14 + 18 + 7 + speak_label_w + 14
    total = 18 + area_w + 10 + 3 * 34 + 2 * 6 + 8 + falar_w + 7
    x1 = int((W - total) / 2)
    y1, y2 = H - 40 - 50, H - 40
    ymid = (y1 + y2) / 2
    rrect(overlay, x1, y1, x1 + total, y2, 14, PANEL)
    tx = x1 + 18
    if not shown and not cand:
        texts.add(tx, ymid, "faça um sinal para escrever", 17, MUTED)
    else:
        texts.add(tx, ymid, shown, 22, TEXT)
        if cand:
            ccx = tx + texts.width(shown, 22)
            cwid = max(10, texts.width(cand, 22))
            texts.add(ccx, ymid, cand, 22, accent)
            solids.append(lambda f, ccx=ccx, cwid=cwid: rrect(f, ccx, ymid + 13, ccx + cwid, ymid + 16, 1, TRACK))
            solids.append(lambda f, ccx=ccx, cwid=cwid: rrect(
                f, ccx, ymid + 13, ccx + max(2, cwid * st.hold_progress), ymid + 16, 1, accent))
    bx = x1 + 18 + area_w + 10
    for name, icon in (("space", "space"), ("del", "back"), ("clear", "trash")):
        solids.append(lambda f, bx=bx: rrect(f, bx, y1 + 8, bx + 34, y1 + 42, 8, BUTTON))
        solids.append(lambda f, bx=bx, icon=icon: draw_icon(f, icon, bx + 8, y1 + 16, 18, TEXT))
        regions.append((name, (bx, y1 + 8, bx + 34, y1 + 42)))
        bx += 34 + 6
    fx = bx - 6 + 8
    solids.append(lambda f: rrect(f, fx, y1 + 6, fx + falar_w, y1 + 44, 10, accent))
    solids.append(lambda f: draw_icon(f, "speaker", fx + 14, y1 + 16, 18, DARK))
    texts.add(fx + 14 + 18 + 7, ymid, "Falar", 15, DARK, True)
    regions.append(("speak", (fx, y1 + 6, fx + falar_w, y1 + 44)))

    # --- Sugestões do corretor, logo acima da frase: a primeira entra com Tab ---
    if st.suggestion:
        typed, fixes = st.suggestion
        lab_w = texts.width("corretor", 12, True)
        typed_w = texts.width(typed, 16)
        options = []
        for i, fix in enumerate(fixes[:3]):
            key = "Tab" if i == 0 else str(i + 1)
            options.append((fix, key, texts.width(fix, 15, True) + 8 + texts.width(key, 11, True) + 22))
        sw_total = 14 + lab_w + 12 + typed_w + 10 + 16 + 12 + sum(o[2] + 6 for o in options) + 28 + 6
        sx1 = int((W - sw_total) / 2)
        sy1, sy2 = y1 - 8 - 40, y1 - 8
        smid = (sy1 + sy2) / 2
        rrect(overlay, sx1, sy1, sx1 + sw_total, sy2, 12, PANEL)
        x = sx1 + 14
        texts.add(x, smid, "corretor", 12, MUTED, True)
        x += lab_w + 12
        texts.add(x, smid, typed, 16, SOFT)
        solids.append(lambda f, x=x: line(f, (x, smid), (x + typed_w, smid), SOFT))
        x += typed_w + 10
        solids.append(lambda f, x=x: line(f, (x, smid), (x + 16, smid), MUTED, 2, arrow=True))
        x += 16 + 12
        for i, (fix, key, ow) in enumerate(options):
            bg, fg, kc = (accent, DARK, DARK) if i == 0 else (BUTTON, TEXT, MUTED)
            solids.append(lambda f, x=x, ow=ow, bg=bg: rrect(f, x, sy1 + 6, x + ow, sy2 - 6, 8, bg))
            texts.add(x + 11, smid, fix, 15, fg, True)
            texts.add(x + 11 + texts.width(fix, 15, True) + 8, smid + 1, key, 11, kc, True)
            regions.append((f"accept{i}", (x, sy1 + 6, x + ow, sy2 - 6)))
            x += ow + 6
        dx = x
        solids.append(lambda f: rrect(f, dx, sy1 + 6, dx + 28, sy2 - 6, 8, BUTTON))
        solids.append(lambda f: draw_icon(f, "close", dx + 6, sy1 + 12, 16, TEXT))
        regions.append(("dismiss", (dx, sy1 + 6, dx + 28, sy2 - 6)))

    # --- Rodapé: modelo, limiar, voz e desempenho ---
    fy1, fy2 = H - 10 - 24, H - 10
    fmid = (fy1 + fy2) / 2
    x = MARGIN

    def chip(label, color=SOFT, region=None, bold=False):
        nonlocal x
        cw = texts.width(label, 13, bold) + 20
        rrect(overlay, x, fy1, x + cw, fy2, 7, PANEL)
        texts.add(x + 10, fmid, label, 13, color, bold)
        if region:
            regions.append((region, (x, fy1, x + cw, fy2)))
        x += cw + 5

    chip(f"modelo {st.model_name} (M)", region="model")
    chip("−", TEXT, "thr-", True)
    chip(f"limiar {thr}%")
    chip("+", TEXT, "thr+", True)
    if st.auto_speak:
        chip(f"voz auto {st.auto_seconds} s (V)", accent, "voice")
    else:
        chip("voz manual (V)", SOFT, "voice")
    if st.autocorrect:
        chip("corretor ligado (A)", accent, "autocorrect")
    else:
        chip("corretor desligado (A)", SOFT, "autocorrect")
    if st.stats:
        sw = texts.width(st.stats, 13) + 20
        rrect(overlay, W - MARGIN - sw, fy1, W - MARGIN, fy2, 7, PANEL)
        texts.add(W - MARGIN - 10, fmid, st.stats, 13, SOFT, False, "rm")

    cv2.addWeighted(overlay, PANEL_ALPHA, frame, 1 - PANEL_ALPHA, 0, dst=frame)
    for draw in solids:
        draw(frame)
    texts.flush(frame)

    if st.show_help:
        return draw_help(frame, st.shortcuts, accent)
    return _to_pixels(regions)


def _to_pixels(regions):
    return [(name, tuple(_p(v) for v in box)) for name, box in regions]


def draw_help(frame, shortcuts, accent=ACCENT):
    """Manual de atalhos no meio da tela (o reconhecimento fica pausado enquanto está aberto)."""
    texts = _Texts()
    dim = frame.copy()
    cv2.rectangle(dim, (0, 0), (frame.shape[1], frame.shape[0]), (13, 10, 8), -1)
    cv2.addWeighted(dim, 0.78, frame, 0.22, 0, dst=frame)
    mw = 600
    mh = 84 + len(shortcuts) * 32 + 44
    x1, y1 = (W - mw) // 2, (H - mh) // 2
    x2, y2 = x1 + mw, y1 + mh
    rrect(frame, x1 - 1, y1 - 1, x2 + 1, y2 + 1, 20, LINE)
    rrect(frame, x1, y1, x2, y2, 20, MODAL)
    texts.add(x1 + 28, y1 + 38, "Atalhos de teclado", 24, TEXT, True)
    close = (x2 - 24 - 38, y1 + 19, x2 - 24, y1 + 57)
    rrect(frame, *close, 10, BUTTON)
    draw_icon(frame, "close", close[0] + 10, close[1] + 10, 18, TEXT)
    for i, (key, desc) in enumerate(shortcuts):
        ry = y1 + 84 + i * 32 + 12
        texts.add(x1 + 28, ry, key, 16, accent, True)
        texts.add(x1 + 28 + 160, ry, desc, 16, TEXT)
    texts.add(x1 + 28, y2 - 26, "O reconhecimento fica pausado enquanto o manual está aberto.", 13, MUTED)
    texts.flush(frame)
    return _to_pixels([("modal", (x1, y1, x2, y2)), ("close_help", close)])


def hit(regions, x, y):
    """Nome da área clicada em (x, y), ou None (as últimas da lista ficam por cima)."""
    for name, (x1, y1, x2, y2) in reversed(regions):
        if x1 <= x <= x2 and y1 <= y <= y2:
            return name
    return None

"""Lettura geometrica di linee di basso manoscritte in chiave di Fa.

Le coordinate locali sono espresse in sedicesimi di interlinea, y=0 sulla
riga superiore. Le durate sono ipotesi da confermare nell'editor.
"""

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as nd
from scipy.signal import find_peaks

from .sheet import Event, Part

TOP = 56
STEP = 16


def staves(gray):
    """Stima il passo delle cinque righe e ne segue la curvatura per blocchi."""
    h, w = gray.shape
    ink = np.clip((235.0 - gray) / 160, 0, 1)
    profile = nd.gaussian_filter1d(ink.mean(axis=1), 1.4)
    best = np.zeros(h)
    spacing = np.zeros(h)
    for step in np.arange(9, min(w // 28, 48), 0.5):
        lines = np.array([np.roll(profile, round(i * step)) for i in range(-2, 3)])
        score = lines.mean(axis=0) + lines.min(axis=0)
        score[: int(2 * step)] = score[-int(2 * step) :] = 0
        spacing[score > best] = step
        best = np.maximum(best, score)
    centers = []
    peaks = find_peaks(best, height=0.19, distance=18)[0]
    for y in sorted(peaks, key=best.__getitem__, reverse=True):
        if all(abs(y - z) > 5 * max(spacing[y], spacing[z]) for z in centers):
            centers.append(y)
    for y in sorted(centers):
        step = spacing[y]
        block = round(6 * step)
        anchors = []
        for x in range(block // 2, w - block // 2, block):
            local = ink[:, x - block // 2 : x + block // 2].mean(axis=1)
            offsets = np.arange(-round(0.48 * step), round(0.48 * step) + 1)
            indices = np.rint(y + np.arange(-2, 3)[:, None] * step + offsets).astype(int)
            if indices.min() < 0 or indices.max() >= h:
                continue
            votes = nd.gaussian_filter1d(local[indices], 1, axis=1).mean(axis=0)
            if votes.max() > 0.29:
                anchors.append((x, y + offsets[votes.argmax()]))
        if len(anchors) < 4:
            continue
        xs = np.arange(0, w, step / STEP)
        ys = np.interp(xs, *zip(*anchors))
        grid = ys + np.arange(-88, 89)[:, None] * step / STEP
        yield (
            y,
            nd.map_coordinates(gray, [grid, np.broadcast_to(xs, grid.shape)], order=1, cval=255),
        )


def strokes(gray):
    # Una piccola dilatazione orizzontale tollera i gambi inclinati.
    mask = nd.maximum_filter1d(gray < 165, 5, axis=1)
    mask = nd.binary_opening(nd.binary_closing(mask, np.ones((5, 1))), np.ones((31, 1)))
    labels, _ = nd.label(mask)
    for i, (rows, cols) in enumerate(nd.find_objects(labels), 1):
        if cols.stop - cols.start > 22:
            continue
        column = (labels[rows, cols] == i).sum(axis=0)
        x = cols.start + round(np.mean(np.where(column >= column.max() - 3)[0]))
        yield int(x), rows.start - TOP, rows.stop - TOP - 1


@dataclass
class Mark:
    x: int
    y: int
    ticks: int
    sharp: bool = False
    rest: bool = False

    @property
    def pitch(self):
        if self.rest:
            return None
        octave, degree = divmod(5 - self.y // 8, 7)
        return 48 + octave * 12 + (0, 2, 4, 5, 7, 9, 11)[degree] + self.sharp


def head(g, x, t, b):
    # La testa è a destra in cima a un gambo discendente o a sinistra in fondo.
    candidates = []
    for end, direction in [(t, 1), (b, -1)]:
        c = x + direction * 5
        for y in range(-48, 81, 8):
            if abs(y - end) >= 13:
                continue
            rows = np.arange(y - 7, y + 8)
            rows = rows[(rows < -2) | (rows > 66) | ((rows + 2) % STEP > 4)]
            density = (g[TOP + rows, c - 6 : c + 7] < 152).mean()
            candidates.append((density, y, direction))
    return max(candidates, default=(0, 0, 0))


def holes(gray, lines):
    # Occhielli delle note vuote, escludendo rettangoli fra due stanghette.
    closed = nd.binary_closing(gray < 185, np.ones((4, 4)))
    labels, _ = nd.label(~closed)
    for r, c in nd.find_objects(labels):
        if not (9 <= c.stop - c.start <= 19 and 9 <= r.stop - r.start <= 20):
            continue
        x = (c.start + c.stop) // 2
        y = round(((r.start + r.stop) / 2 - TOP) / 8) * 8
        if not 0 <= y <= 64:
            continue
        near = [(u, t, b) for u, t, b in lines if abs(u - x) < 23]
        if not near:
            yield Mark(x, y, 48)
        elif len(near) == 1 and 5 <= near[0][0] - x <= 13 and abs(near[0][2] - y) <= 14:
            yield Mark(x, y, 24)


def symbols(gray):
    lines = sorted(
        (x, t, b) for x, t, b in strokes(gray) if 20 < x < gray.shape[1] - 22 and t < 38 and b > 20
    )
    ink = gray < 158
    ink[54:123] &= ~nd.binary_opening(ink[54:123], np.ones((1, 61)))
    marks = list(holes(gray, lines))
    bars = []
    sharp = None
    for i, (x, t, b) in enumerate(lines):
        gap = lines[i + 1][0] - x if i + 1 < len(lines) else 1000
        if any(m.ticks == 24 and 5 <= x - m.x <= 13 for m in marks):
            continue
        if (gap <= 19 or (i and x - lines[i - 1][0] <= 19)) and t <= 6 and b >= 59:
            if not bars or x - bars[-1] > 20:
                bars.append(x)
            continue
        density, y, side = head(gray, x, t, b)
        if t >= 7 and b - t < 56 and density < 0.48:
            if b >= 60:
                sharp = x
            elif 34 <= b - t <= 49 and ink[TOP + t - 3 : TOP + t + 10, x - 19 : x - 4].sum() > 20:
                marks.append(Mark(x, 0, 6, rest=True))
            continue
        if density < 0.33 or b - t < 45:
            if t <= 6 and b >= 59:
                bars.append(x)
            continue
        tip = TOP + (t if side < 0 else b)
        flag = ink[max(0, tip - 11) : tip + 12, x + 6 : x + 21].any(0).sum() >= 11
        beam = ink[max(0, tip - 11) : tip + 12, x - 20 : x - 6].any(0).sum() >= 13
        dots = ink[
            TOP + y - 6 : TOP + y + 7, x + (13 if side == 1 else 9) : x + (34 if side == 1 else 28)
        ]
        dot = gap > 36 and (dots.sum(0) >= 4).sum() >= 3 and dots.sum(0).max() <= 11
        # Teste staccate dai gambi oltre il pentagramma: cerca il tratto
        # sopra il taglio addizionale, ignorando il taglio stesso.
        if y < -16 and side == 1:
            section = ink[TOP + y - 12 : TOP - 3, x - 4 : x + 20]
            ledgers = section.sum(axis=1) >= 16
            # Una testa separata dal taglio superiore cade nello spazio sopra di esso.
            if ledgers.any():
                first = int(ledgers.argmax())
                if first >= 12 and not section[first - 4 : first].any(1).all():
                    y = -STEP * nd.label(ledgers)[1] - STEP // 2
        if dot and y >= 0:
            ticks = 18
        elif flag or beam:
            ticks = 6
        else:
            ticks = 12
        if y < 0 and dot and flag:
            ticks = 9
        marks.append(Mark(x, y, ticks, sharp is not None and x - sharp < 50))
        sharp = None
    return bars, sorted(marks, key=lambda m: m.x), ink


def tied(ink, left, right):
    if left is None or left.pitch is None or left.pitch != right.pitch:
        return False
    if right.x - left.x < 25:
        return False
    y = TOP + left.y
    start, end = left.x + 8, right.x - 7
    if left.y >= 48:
        depth = min(47, 11 + (right.x - left.x) // 5)
        region = ink[TOP + 70 : TOP + 70 + depth, start:end]
    elif left.y < 0:
        region = ink[max(0, y - 24) : max(0, y - 9), start:end]
    else:
        return False
    return bool(region.size and region.any(0).mean() > 0.73)


def duration_guess(group, width):
    """Privilegia i valori osservati e risolvi solo ambiguità ritmiche comuni."""
    ticks = [m.ticks for m in group]
    if sum(ticks) == width:
        return ticks
    for i, m in enumerate(group[:-1]):
        if m.ticks == 9 and ticks[i + 1] == 6:
            ticks[i + 1] = 3
    if width - sum(ticks) == 6 and ticks[-1] == 6:
        ticks[-1] = 12
    if width - sum(ticks) == 12 and ticks[-1] == 12:
        ticks[-1] = 24
    return ticks


def read_staff(gray, meter):
    bars, marks, ink = symbols(gray)
    if not any(not m.rest for m in marks) or sum(m.rest for m in marks) > len(marks) / 2:
        return []
    width = 12 * meter
    result = []
    prev = None
    for left, right in zip([0, *bars], [*bars, gray.shape[1]]):
        if right - left < 60:
            continue
        group = [m for m in marks if left < m.x < right]
        if not group:
            # Una diagonale fra due punti indica la ripetizione della battuta.
            area = ink[TOP + 7 : TOP + 58, left + 29 : right - 29]
            if not area.size or left == 0 or right == gray.shape[1]:
                continue
            # Verifica la diagonale ascendente, non basta la presenza di inchiostro.
            rows, cols = np.nonzero(area)
            diagonal = np.bincount(rows + cols)
            if area.any(1).sum() >= 34 and result and diagonal.max(initial=0) >= 24:
                copy = [e.model_copy() for e in result[-1][0]]
                copy[0].tied = False
                result.append((copy, "simbolo di ripetizione"))
            elif area.sum() > 65 and area.any(1).sum() < 21:
                result.append(([Event(pitch=None, ticks=width)], "pausa intera"))
            prev = None
            continue
        ticks = duration_guess(group, width)
        review = []
        if any(m.ticks != v for m, v in zip(group, ticks)):
            review.append("durate stimate")
        if any(m.y < 0 for m in group):
            review.append("note sopra il rigo")
        events = []
        for m, v in zip(group, ticks):
            events.append(Event(pitch=m.pitch, ticks=v, tied=tied(ink, prev, m)))
            prev = m
        if sum(ticks) < width:
            events.append(Event(pitch=None, ticks=width - sum(ticks)))
            review.append("pausa aggiunta")
            prev = None
        elif sum(ticks) > width:
            review.append("durata eccessiva")
        result.append((events, ", ".join(review)))
    return result


def read_handwritten(images, meter, stop, *, automatic=False):
    """Restituisce una bozza in altezza scritta. L'editor applica l'ottava del basso."""
    bars = []
    warnings = [
        "Manoscritto · Chiave di Fa, senza armatura. Controlla alterazioni, legature e BPM (100 indicativo).",
        "Ordine dei righi, senza espandere ritornelli, conteggi o sigle di sezione.",
    ]
    for page, data in enumerate(images, 1):
        if stop.is_set():
            raise ValueError("Importazione annullata.")
        with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as source:
            if source.width * source.height > 40_000_000:
                raise ValueError("Foto troppo grande. Ritaglia il pentagramma.")
            source.thumbnail((2000, 2000))
            image = ImageOps.exif_transpose(source).convert("RGBA")
            white = Image.new("L", image.size, 255)
            white.paste(image.convert("L"), mask=image.getchannel("A"))
            gray = np.asarray(white)
        before = len(bars)
        if min(gray.shape) >= 120:
            for _, staff in staves(gray):
                if stop.is_set():
                    raise ValueError("Importazione annullata.")
                for events, reason in read_staff(staff, meter):
                    bars.append(events)
                    if reason:
                        warnings.append(f"Battuta {len(bars)} · {reason}.")
                    if len(bars) > 1500:
                        raise ValueError("Troppo lungo. Dividi lo spartito in più file.")
        if before == len(bars):
            warnings.append(f"Pagina {page} · Nessun rigo di basso riconosciuto.")
    attacks = sum(e.pitch is not None for bar in bars for e in bar)
    complete = sum(sum(e.ticks for e in bar) == 12 * meter for bar in bars)
    if not attacks or (automatic and (attacks < 4 or complete * 2 < len(bars))):
        return None
    part = Part(name="Basso manoscritto", meter=meter, bpm=100, bars=bars)
    return dict(parts=[part], warnings=warnings, handwritten=True)

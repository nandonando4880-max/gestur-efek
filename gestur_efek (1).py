"""
Gestur Efek - gerakan tangan memunculkan efek di webcam.

  JEMPOL KE BAWAH                -> badai petir (hujan + kilat)
  LOVE JARI / LOVE 2 TANGAN      -> hujan cinta
  METAL (telunjuk + kelingking)  -> disko laser
  TELUNJUK KE ATAS               -> petir dari ujung jari
  DUA TELAPAK TERBUKA            -> aura api
Pakai dua tangan dengan gestur yang sama = versi MAX.

Tombol: Q keluar | T rangka tangan on/off | M suara on/off
"""
import math
import os
import random
import time
import urllib.request

import cv2
import numpy as np

# ---------------- pengaturan ----------------
KAMERA = 0              # ganti 1 / 2 kalau kamera salah
LEBAR, TINGGI = 1280, 720
TAHAN = 0.25            # detik gestur harus stabil sebelum efek aktif
SISA = 0.6              # detik efek bertahan setelah gestur dilepas

BASE = "https://storage.googleapis.com/mediapipe-models/"
MODEL_TANGAN = ("hand_landmarker.task",
                BASE + "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
MODEL_ORANG = ("selfie_segmenter.tflite",
               BASE + "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite")

JUDUL = {"badai": "BADAI PETIR", "cinta": "HUJAN CINTA", "disko": "DISKO LASER",
         "petir": "PETIR JARI", "api": "AURA API"}
SAMBUNGAN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),
             (9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]


# ---------------- pengenal gestur ----------------
def jarak(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def jari_terbuka(p):
    """p = 21 titik (x, y). Hasil: [jempol, telunjuk, tengah, manis, kelingking]."""
    jempol = jarak(p[4], p[17]) > jarak(p[3], p[17]) * 1.1
    lain = [jarak(p[t], p[0]) > jarak(p[t - 2], p[0]) * 1.1 for t in (8, 12, 16, 20)]
    return [jempol] + lain


def gestur_tangan(p):
    telapak = jarak(p[0], p[9]) + 1e-6
    jempol, telunjuk, tengah, manis, kelingking = jari_terbuka(p)

    if jempol and not (telunjuk or tengah or manis or kelingking) \
            and p[4][1] - p[2][1] > telapak * 0.5:
        return "badai"
    if not (tengah or manis or kelingking) and jarak(p[4], p[8]) < telapak * 0.35 \
            and jarak(p[8], p[0]) > telapak * 1.2:
        return "cinta"
    if telunjuk and kelingking and not tengah and not manis:
        return "disko"
    if telunjuk and not (tengah or manis or kelingking) and p[5][1] - p[8][1] > telapak * 0.6:
        return "petir"
    if all((jempol, telunjuk, tengah, manis, kelingking)):
        return "terbuka"
    return None


def gestur_gabungan(tangan):
    """Hasil: (nama efek atau None, apakah MAX)."""
    if len(tangan) == 2:
        a, b = tangan
        s = (jarak(a[0], a[9]) + jarak(b[0], b[9])) / 2 + 1e-6
        if jarak(a[8], b[8]) < s * 0.5 and jarak(a[4], b[4]) < s * 0.5 \
                and jarak(a[0], b[0]) > s * 0.8:
            return "cinta", True
    g = [gestur_tangan(p) for p in tangan]
    if g.count("terbuka") == 2:
        return "api", True
    for nama in ("badai", "cinta", "disko", "petir"):
        if nama in g:
            return nama, g.count(nama) == 2
    return None, False


# ---------------- efek ----------------
def kilat(img, a, b, tebal, warna, acak):
    titik = [a]
    for i in range(1, 10):
        t = i / 10
        titik.append((a[0] + (b[0] - a[0]) * t + random.uniform(-acak, acak),
                      a[1] + (b[1] - a[1]) * t + random.uniform(-acak, acak)))
    titik.append(b)
    pts = np.array(titik, np.int32)
    cv2.polylines(img, [pts], False, warna, tebal * 3, cv2.LINE_AA)
    cv2.polylines(img, [pts], False, (255, 255, 255), tebal, cv2.LINE_AA)


def hati(img, x, y, r, warna):
    t = np.linspace(0, 2 * math.pi, 30)
    hx = 16 * np.sin(t) ** 3
    hy = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    pts = np.stack([x + hx * r / 16, y + hy * r / 16], 1).astype(np.int32)
    cv2.fillPoly(img, [pts], warna, cv2.LINE_AA)


def pelangi(h):
    bgr = cv2.cvtColor(np.uint8([[[int(h) % 180, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(v) for v in bgr)


def cahaya(frame, lapis, kuat=1.0):
    """Tambahkan lapisan cahaya + pendarannya ke frame."""
    h, w = lapis.shape[:2]
    pendar = cv2.GaussianBlur(cv2.resize(lapis, (w // 4, h // 4)), (0, 0), 5)
    pendar = cv2.resize(pendar, (w, h))
    return cv2.addWeighted(cv2.add(frame, lapis), 1.0, pendar, kuat, 0)


def di_belakang(asli, latar, mask):
    """Tempel orang (dari frame asli) di depan latar yang sudah diberi efek."""
    if mask is None:
        return latar
    m = mask[..., None]
    return (asli * m + latar * (1 - m)).astype(np.uint8)


class Efek:
    def __init__(self):
        self.hujan = []
        self.partikel = []   # [x, y, vx, vy, ukuran, umur, warna]

    def gambar(self, nama, frame, mask, tangan, maks, t):
        h, w = frame.shape[:2]
        lapis = np.zeros_like(frame)
        kali = 2 if maks else 1

        if nama == "badai":
            abu = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            gelap = cv2.convertScaleAbs(abu, alpha=0.5)
            while len(self.hujan) < 350 * kali:
                self.hujan.append([random.uniform(0, w * 1.2), random.uniform(-h, h),
                                   random.uniform(35, 60)])
            for d in self.hujan:
                cv2.line(lapis, (int(d[0]), int(d[1])), (int(d[0] - d[2] * .15), int(d[1] + d[2])),
                         (190, 170, 150), 1, cv2.LINE_AA)
                d[0] -= d[2] * .15
                d[1] += d[2]
                if d[1] > h:
                    d[0], d[1] = random.uniform(0, w * 1.2), random.uniform(-200, 0)
            if random.random() < 0.12 * kali:
                x = random.uniform(0, w)
                kilat(lapis, (x, 0), (x + random.uniform(-200, 200), h * .9), 3, (255, 180, 120), 45)
                gelap = cv2.convertScaleAbs(gelap, alpha=1.3, beta=60)
            return cahaya(di_belakang(frame, cv2.add(gelap, lapis), mask),
                          np.zeros_like(frame))

        if nama == "cinta":
            pink = np.full_like(frame, (180, 130, 255))
            latar = cv2.addWeighted(frame, 0.55, pink, 0.45, 0)
            pusat = (w // 2, h // 2)
            for i in range(0, 360, 30):
                a = math.radians(i + t * 20)
                b = a + math.radians(12)
                pts = np.array([pusat,
                                (pusat[0] + math.cos(a) * w, pusat[1] + math.sin(a) * w),
                                (pusat[0] + math.cos(b) * w, pusat[1] + math.sin(b) * w)], np.int32)
                cv2.fillPoly(lapis, [pts], (60, 40, 80))
            out = di_belakang(frame, cv2.add(latar, lapis), mask)
            for p in tangan:
                x, y = (p[4][0] + p[8][0]) / 2, (p[4][1] + p[8][1]) / 2
                for _ in range(3 * kali):
                    self.partikel.append([x, y, random.uniform(-7, 7), random.uniform(-14, -2),
                                          random.uniform(8, 26), 1.0,
                                          random.choice([(80, 40, 240), (160, 90, 255),
                                                         (200, 150, 255), (210, 60, 220)])])
            self._gerak(out, gravitasi=0.25)
            return out

        if nama == "disko":
            latar = cv2.convertScaleAbs(frame, alpha=0.4)
            sumber = [(0, 0), (w, 0), (w // 2, 0), (0, h), (w, h)][:5 if maks else 3]
            for i, s in enumerate(sumber):
                warna = pelangi(t * 90 + i * 36)
                for k in range(6):
                    a = math.atan2(h / 2 - s[1], w / 2 - s[0] + 1) \
                        + math.sin(t * 1.7 + i * 2 + k) * 0.9
                    ujung = (int(s[0] + math.cos(a) * w * 1.5), int(s[1] + math.sin(a) * w * 1.5))
                    cv2.line(lapis, s, ujung, warna, 4, cv2.LINE_AA)
            out = di_belakang(frame, cahaya(latar, lapis, 1.2), mask)
            bola = np.zeros_like(frame)
            bx, by = w // 2, 75
            cv2.circle(bola, (bx, by), 55, (90, 90, 90), -1, cv2.LINE_AA)
            for _ in range(60):
                a, r = random.uniform(0, 6.28), 52 * math.sqrt(random.random())
                cv2.circle(bola, (int(bx + math.cos(a) * r), int(by + math.sin(a) * r)),
                           4, pelangi(random.randint(0, 179)), -1)
            return cahaya(out, bola, 0.9)

        if nama == "petir":
            for p in tangan:
                ujung = tuple(p[8])
                for _ in range(3 * kali):
                    tuju = (ujung[0] + random.uniform(-300, 300), random.uniform(-50, ujung[1]))
                    kilat(lapis, ujung, tuju, 2, (255, 140, 60), 25)
                cv2.circle(lapis, (int(ujung[0]), int(ujung[1])), 16, (255, 220, 180), -1)
            if len(tangan) == 2 and maks:
                kilat(lapis, tuple(tangan[0][8]), tuple(tangan[1][8]), 3, (255, 120, 120), 30)
            return cahaya(cv2.convertScaleAbs(frame, alpha=0.65), lapis, 1.4)

        if nama == "api":
            if mask is not None:
                tepi = (mask > 0.5).astype(np.uint8)
                tepi = cv2.morphologyEx(tepi, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
                ys, xs = np.nonzero(tepi)
            else:
                xs = np.array([p[9][0] for p in tangan])
                ys = np.array([p[9][1] for p in tangan])
            if len(xs):
                for i in np.random.randint(0, len(xs), 90):
                    self.partikel.append([float(xs[i]), float(ys[i]), random.uniform(-2, 2),
                                          random.uniform(-12, -4), random.uniform(6, 18), 0.7,
                                          random.choice([(0, 60, 255), (0, 140, 255),
                                                         (30, 200, 255)])])
            self._gerak(lapis, gravitasi=-0.2)
            lapis = cv2.GaussianBlur(lapis, (0, 0), 4)
            return di_belakang(frame, cahaya(cv2.convertScaleAbs(frame, alpha=0.5),
                                              cv2.convertScaleAbs(lapis, alpha=0.75), 0.5), mask)

        return frame

    def _gerak(self, img, gravitasi):
        hidup = []
        for q in self.partikel[-900:]:
            x, y, vx, vy, r, umur, warna = q
            if gravitasi > 0:
                hati(img, x, y, r * (0.4 + 0.6 * umur), warna)
            else:
                cv2.circle(img, (int(x), int(y)), max(1, int(r * umur)), warna, -1)
            q[0], q[1], q[3], q[5] = x + vx, y + vy, vy + gravitasi, umur - 0.03
            if q[5] > 0:
                hidup.append(q)
        self.partikel = hidup

    def reset(self):
        self.hujan.clear()
        self.partikel.clear()


# ---------------- suara (opsional) ----------------
class Suara:
    def __init__(self):
        self.nyala = True
        self.kini = None
        try:
            import sounddevice
            self.sd = sounddevice
        except Exception:
            self.sd = None
            print("sounddevice tidak ada, jalan tanpa suara.")

    def putar(self, nama):
        if self.sd is None or nama == self.kini:
            return
        self.kini = nama
        self.sd.stop()
        if nama and self.nyala:
            self.sd.play(buat_suara(nama), 22050, loop=True)


def buat_suara(nama, sr=22050):
    """Loop 2 detik yang disintesis langsung, tanpa file audio."""
    t = np.arange(sr * 2) / sr
    derau = np.random.uniform(-1, 1, len(t))
    ketuk = (t * 2) % 1
    if nama == "badai":
        gemuruh = np.convolve(derau, np.ones(200) / 200, "same") * 5
        s = derau * 0.15 + gemuruh * np.exp(-((t - 0.6) ** 2) * 6)
    elif nama == "disko":
        kick = np.sin(2 * np.pi * 55 * ketuk / 2) * np.exp(-ketuk * 8)
        nada = np.array([220, 277, 330, 440])[(t * 8).astype(int) % 4]
        s = kick + 0.2 * np.sign(np.sin(2 * np.pi * nada * t))
    elif nama == "cinta":
        nada = np.array([523, 659, 784, 1047])[(t * 4).astype(int) % 4]
        s = np.sin(2 * np.pi * nada * t) * np.exp(-((t * 4) % 1) * 3)
    elif nama == "petir":
        s = derau * (np.sin(2 * np.pi * 27 * t) > 0.6) * 0.6 + 0.2 * np.sin(2 * np.pi * 110 * t)
    else:  # api
        s = np.convolve(derau, np.ones(40) / 40, "same") * 3
    return (np.clip(s, -1, 1) * 0.3).astype(np.float32)


# ---------------- tampilan ----------------
def teks(img, isi, xy, skala, warna, tebal=2):
    cv2.putText(img, isi, xy, cv2.FONT_HERSHEY_DUPLEX, skala, (0, 0, 0), tebal + 4, cv2.LINE_AA)
    cv2.putText(img, isi, xy, cv2.FONT_HERSHEY_DUPLEX, skala, warna, tebal, cv2.LINE_AA)


def rangka(img, p):
    pts = [(int(x), int(y)) for x, y in p]
    for a, b in SAMBUNGAN:
        cv2.line(img, pts[a], pts[b], (170, 190, 255), 2, cv2.LINE_AA)
    for q in pts:
        cv2.circle(img, q, 4, (60, 60, 200), -1, cv2.LINE_AA)
    teks(img, f"{sum(jari_terbuka(p))} jari", (pts[0][0] - 30, pts[0][1] + 30), 0.6, (80, 255, 80), 1)


def ambil_model(info):
    nama, url = info
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), nama)
    if not os.path.exists(path):
        print("Mengunduh model", nama, "...")
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def main():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    mode = vision.RunningMode.VIDEO
    pelacak = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=ambil_model(MODEL_TANGAN)),
        running_mode=mode, num_hands=2))
    pemisah = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=ambil_model(MODEL_ORANG)),
        running_mode=mode, output_confidence_masks=True))

    cam = cv2.VideoCapture(KAMERA)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, LEBAR)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, TINGGI)
    if not cam.isOpened():
        raise SystemExit("Kamera tidak bisa dibuka. Cek izin kamera atau ganti KAMERA = 1.")

    efek, suara = Efek(), Suara()
    tampil_rangka = True
    kandidat, sejak, aktif, maks, terakhir = None, 0.0, None, False, 0.0
    awal, ts_lalu = time.monotonic(), -1

    while True:
        ok, frame = cam.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        sekarang = time.monotonic()
        ts_lalu = max(ts_lalu + 1, int((sekarang - awal) * 1000))
        gambar = mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        hasil = pelacak.detect_for_video(gambar, ts_lalu)
        tangan = [[(q.x * w, q.y * h) for q in satu] for satu in hasil.hand_landmarks]

        nama, dobel = gestur_gabungan(tangan)
        if nama != kandidat:
            kandidat, sejak = nama, sekarang
        if nama and sekarang - sejak >= TAHAN:
            if nama != aktif:
                efek.reset()
            aktif, maks, terakhir = nama, dobel, sekarang
        elif aktif and sekarang - terakhir > SISA:
            aktif = None
            efek.reset()

        if aktif:
            seg = pemisah.segment_for_video(gambar, ts_lalu)
            mask = np.squeeze(seg.confidence_masks[0].numpy_view()).copy()
            mask = cv2.GaussianBlur(cv2.resize(mask, (w, h)), (0, 0), 3)
            frame = efek.gambar(aktif, frame, mask, tangan, maks, sekarang - awal)
            judul = JUDUL[aktif] + (" MAX!" if maks else "")
            lebar = cv2.getTextSize(judul, cv2.FONT_HERSHEY_DUPLEX, 1.6, 3)[0][0]
            teks(frame, judul, ((w - lebar) // 2, 165), 1.6, (255, 255, 255), 3)
        suara.putar(aktif)

        if tampil_rangka:
            for p in tangan:
                rangka(frame, p)

        cv2.imshow("Gestur Efek", frame)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("t"):
            tampil_rangka = not tampil_rangka
        if k == ord("m"):
            suara.nyala = not suara.nyala
            suara.kini = None
            if suara.sd and not suara.nyala:
                suara.sd.stop()

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

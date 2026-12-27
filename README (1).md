# Gestur Efek

Gerakan tangan di depan kamera memunculkan efek. Ada versi web (HP/laptop) dan versi Python (laptop).

| Gestur | Efek | Web | Python |
|---|---|:-:|:-:|
| ✌️ Peace | Layar blur | ✓ | - |
| 👎 Jempol ke bawah | Badai petir | ✓ | ✓ |
| 🫰 Love jari / 🫶 dua tangan | Hujan cinta | ✓ | ✓ |
| 🤘 Metal | Disko laser | ✓ | ✓ |
| ☝️ Telunjuk ke atas | Petir jari | ✓ | ✓ |
| 🖐️🖐️ Dua telapak | Aura api | ✓ | ✓ |

## Versi web
Buka lewat GitHub Pages (`https://USERNAME.github.io/gestur-efek/`), tekan **Nyalakan kamera**, lalu **Izinkan**.
Perlu internet untuk memuat model. Video diproses di perangkatmu sendiri.

## Versi Python
Disarankan Python 3.11 atau 3.12.

```
pip install -r requirements.txt
python gestur_efek.py
```

Tombol: **Q** keluar, **T** rangka tangan, **M** suara.

## Teknologi
[MediaPipe](https://ai.google.dev/edge/mediapipe) (pelacak tangan dan pemisah orang), Canvas, OpenCV.

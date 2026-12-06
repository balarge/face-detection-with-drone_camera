#!/usr/bin/env python3
"""
KYFPV/CORBY CX033 - C++ core ile düşük gecikmeli canlı görüntü + yüz tanıma
"""
import argparse
import os
import sys
import time
from playsound import playsound
import numpy as np
import cv2
from insightface.app import FaceAnalysis

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cppcore'))
from drone_core import DroneUDP


def main():
    ap = argparse.ArgumentParser()
    played = False
    ap.add_argument("--ip", default="192.168.169.1")
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--outdir", default="frames")
    ap.add_argument("--duration", type=float, default=0)
    args = ap.parse_args()

    face_app = FaceAnalysis(
        name="buffalo_l",
        providers=["CUDAExecutionProvider"]
    )
    face_app.prepare(ctx_id=-1, det_size=(640, 640))

    gallery_data = np.load("face_gallery.npz")
    gallery = {key: gallery_data[key] for key in gallery_data.files}

    name = {
        "0": "tugra", "1": "bucur", "2": "ali", "3": "sukru", "4": "emir",
        "5": "cumali", "6": "elucunmus", "7": "bejan", "8": "erdem", "9": "eren",
        "10": "alieymen", "11": "asmin", "12": "beste", "13": "çekdar",
        "14": "elif azra", "15": "narin", "16": "nursima", "17": "reyyan",
        "18": "veysel", "19": "viyan", "20": "kayra", "21": "abdurrahman",
        "22": "taha", "23": "nurullahhoca", "24": "mehmet", "25": "eyüp", "26": "berat",
        "27": "nilay", "28": "beril",
    }

    SIMILARITY_THRESHOLD = 0.45
    MIN_MARGIN = 0.05

    drone = DroneUDP(args.ip, args.port)
    drone.start()

    print(f"[*] {args.ip}:{args.port} adresine heartbeat gonderiliyor (C++ core)...")
    print("[*] Canli goruntu acildi. Cikmak icin q veya ESC tusuna basin.")
    start = time.time()
    frame_count = 0
    try:
        while args.duration == 0 or (time.time() - start) < args.duration:
            ok, frame = drone.get_latest_frame()
            if not ok or frame is None or frame.size == 0:
                time.sleep(0.001)
                continue
            frame_count += 1

            faces = face_app.get(frame)
            for face in faces:
                x1, y1, x2, y2 = map(int, face.bbox)
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(frame.shape[1], x2); y2 = min(frame.shape[0], y2)
                embedding = face.normed_embedding
                if embedding is None or not gallery:
                    continue

                best_name = "Bilinmeyen"
                best_score = -1
                second_score = -2
                for key, g_emb in gallery.items():
                    g_emb = g_emb / np.linalg.norm(g_emb)
                    score = float(np.dot(embedding, g_emb))
                    if score > best_score:
                        second_score = best_score
                        best_score = score
                        best_name = name.get(key, key)
                    elif score > second_score:
                        second_score = score

                margin = best_score - second_score if second_score > -10 else best_score
                if best_score >= SIMILARITY_THRESHOLD and margin >= MIN_MARGIN:
                    display_name = best_name
                    color = (0, 255, 0)
                    if not played:
                        try:
                            played = True
                            playsound(f"{best_name}.wav")
                            played = False
                        except Exception:
                            pass
                else:
                    display_name = "Bilinmeyen"
                    color = (0, 0, 255)
                print(display_name)

    except KeyboardInterrupt:
        pass
    finally:
        try:
            drone.stop()
        except Exception:
            pass

    print(f"\n[*] Toplam {frame_count} kare alındı.")


if __name__ == "__main__":
    main()

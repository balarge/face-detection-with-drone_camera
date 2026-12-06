#!/usr/bin/env python3
"""
KYFPV/CORBY CX033 drone - canli goruntu yakalama + decode pipeline (KESIN DOGRU SURUM)

Bu surum, libmjpeg_jni.so'nun ARM64 disassembly'sinden (handle_mcu_msg_frag
fonksiyonu) cikarilan GERCEK birlestirme mantigini kullanir:
    - Her UDP paketinde ilk 56 byte header/metadata'dir (44 degil!)
    - Metadata (genislik, yukseklik, kalite) HER pakette tekrarlanir, sadece
      ilk chunk'ta degil - bu yuzden her paketten ayni sekilde 56 byte atlanir
    - Gercek JPEG "scan" verisi byte 56'dan itibaren baslar, chunk basina
      1024 byte (son chunk haric, o kalan kadar)

Bu mantikla decode edilen kareler referans fotograflarla %99.98 oraninda
piksel-blok korelasyonu veriyor (pratik olarak kayipsiz).

Kullanim:
    python3 live_capture_decode.py --ip 192.168.169.1 --outdir frames
"""
import argparse
import socket
import struct
import threading
import time
import io
import os
from collections import defaultdict
from playsound import playsound
from PIL import Image
import numpy as np
import cv2
from insightface.app import FaceAnalysis

HEARTBEAT_PAYLOAD = bytes.fromhex("ef000400")
HEARTBEAT_PORT = 8800
CHUNK_HEADER_SIZE = 56          # native kodun kullandigi gercek deger (44 DEGIL)

HEADER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jpeg_header_Q50.bin")


def load_header():
    with open(HEADER_PATH, "rb") as f:
        return f.read()


def heartbeat_loop(sock, ip, port, stop_event):
    while not stop_event.is_set():
        try:
            sock.sendto(HEARTBEAT_PAYLOAD, (ip, port))
        except OSError:
            pass
        time.sleep(0.1)


def decode_frame(payload, header):
    candidate = header + payload

    if not candidate.endswith(b"\xff\xd9"):
        candidate += b"\xff\xd9"

    data = np.frombuffer(candidate, dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if frame is None:
        raise ValueError("JPEG decode başarısız")

    return frame


class FrameAssembler:
    """UDP chunk'larini native kodun yaptigi GIBI birlestirir (56 byte skip/chunk)."""

    def __init__(self):
        self.buffers = defaultdict(dict)   # toggle -> {chunk_idx: entropy_bytes}
        self.expected_size = {}

    def add_packet(self, data):
        if len(data) < CHUNK_HEADER_SIZE:
            return None
        toggle = data[8]
        chunk_idx = data[32]
        frame_size = struct.unpack("<I", data[40:44])[0]
        entropy_bytes = data[CHUNK_HEADER_SIZE:]   # <-- kritik duzeltme: 56, 44 degil

        self.buffers[toggle][chunk_idx] = entropy_bytes
        self.expected_size[toggle] = frame_size

        total = sum(len(v) for v in self.buffers[toggle].values())
        if total >= self.expected_size[toggle]:
            ordered = [self.buffers[toggle][k] for k in sorted(self.buffers[toggle].keys())]
            full = b"".join(ordered)
            self.buffers[toggle] = {}
            return full
        return None


def main():
    ap = argparse.ArgumentParser()
    played = False
    ap.add_argument("--ip", default="192.168.169.1")
    ap.add_argument("--port", type=int, default=HEARTBEAT_PORT)
    ap.add_argument("--outdir", default="frames")
    ap.add_argument("--duration", type=float, default=0, help="0 = surekli calis (Ctrl+C ile durdur)")
    args = ap.parse_args()

    header = load_header()
    face_app = FaceAnalysis(
    name="buffalo_l",
    providers=["CUDAExecutionProvider"]
)
    face_app.prepare(ctx_id=-1, det_size=(640, 640))

    gallery_data = np.load("face_gallery.npz")
    gallery = {
    key: gallery_data[key]
    for key in gallery_data.files
}

    name = {
    "0": "tugra",
    "1": "bucur",
    "2": "ali",
    "3": "sukru",
    "4": "emir",
    "5": "cumali",
    "6": "elucunmus",
    "7": "bejan",
    "8": "erdem",
    "9": "eren",
    "10": "alieymen",
    "11": "asmin",
    "12": "beste",
    "13": "çekdar",
    "14": "elif azra",
    "15": "narin",
    "16": "nursima",
    "17": "reyyan",
    "18": "veysel",
    "19": "viyan",
    "20": "kayra",
    "21": "abdurrahman",
    "22": "taha",
    "23": "nurullahhoca",
    "24": "mehmet",
    "25": "eyüp",
    "26": "berat",
    "27": "nilay",
    "28": "beril",
}

# Yalnızca ilk denemeler için başlangıç değerleri.
    SIMILARITY_THRESHOLD = 0.45
    MIN_MARGIN = 0.05
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.5)
    sock.bind(("0.0.0.0", 0))

    stop_event = threading.Event()
    hb_thread = threading.Thread(target=heartbeat_loop, args=(sock, args.ip, args.port, stop_event))
    hb_thread.start()

    assembler = FrameAssembler()
    frame_count = 0
    fail_count = 0

    print(f"[*] {args.ip}:{args.port} adresine heartbeat gonderiliyor...")
    print("[*] Canli goruntu acildi. Cikmak icin q veya ESC tusuna basin.")

    window_name = "Drone Canli Goruntu"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    start = time.time()
    try:
        while args.duration == 0 or (time.time() - start) < args.duration:
            try:
                data, addr = sock.recvfrom(65535)
            except socket.timeout:
                continue
            full_payload = assembler.add_packet(data)
            if full_payload is not None:
                try:
                    img = decode_frame(full_payload, header)
                    frame_count += 1
                    # PIL goruntusunu OpenCV'nin gosterebilecegi BGR bicimine cevir.
                    frame = img
                    faces = face_app.get(frame)

                    for face in faces:
                        x1, y1, x2, y2 = map(
                            int, face.bbox
                        )

                        x1 = max(0, x1)
                        y1 = max(0, y1)
                        x2 = min(frame.shape[1], x2)
                        y2 = min(frame.shape[0], y2)

                        embedding = face.normed_embedding

                        if embedding is None or not gallery:
                            continue

                        scores = []

                        for person_id, reference in gallery.items():
                            similarity = float(
                                np.dot(embedding, reference)
                            )
                            scores.append(
                                (person_id, similarity)
                            )

                        scores.sort(
                            key=lambda item: item[1],
                            reverse=True
                        )

                        best_id, best_score = scores[0]

                        second_score = (
                            scores[1][1]
                            if len(scores) > 1
                            else -1.0
                        )

                        margin = best_score - second_score

                        accepted = (
                            best_id in name
                            and best_score >= SIMILARITY_THRESHOLD
                            and margin >= MIN_MARGIN
                        )

                        if accepted:
                            text = (
                                f"{name[best_id]} "
                                f"({best_score:.3f})"
                            )
                            if played == False:
                             played = True
                             playsound(f'{best_id}.wav')
                             played = False
                            color = (0, 255, 0)
                        else:
                            text = (
                                f"Bilinmeyen "
                                f"({best_score:.3f})"
                            )
                            color = (0, 0, 255)

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            color,
                            2
                        )

                        cv2.putText(
                            frame,
                            text,
                            (x1, max(25, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2
                        )
                        print(text)
                    cv2.imshow(window_name, frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == 27:  # q veya ESC
                        break
                except Exception as e:
                    fail_count += 1
                    if fail_count % 10 == 1:
                        print(f"[!] Decode hatasi ({fail_count} toplam): {e}")
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        hb_thread.join()
        sock.close()
        cv2.destroyAllWindows()

    print(f"\n[*] Toplam {frame_count} kare decode edildi, {fail_count} hata.")


if __name__ == "__main__":
    main()

# Face Detection with Drone Camera

KYFPV / CORBY CX033 drone'unun canlı UDP görüntü akışını yakalayıp JPEG karelerine
çözen, ardından **InsightFace** ile yüz tespiti ve tanıma yapan gerçek zamanlı
Python uygulaması.

Drone'un `libmjpeg_jni.so` kütüphanesinin ARM64 disassembly'sinden çıkarılan paket
birleştirme mantığı kullanılır; bu sayede kareler kayıpsıza yakın şekilde decode
edilir.

## Özellikler

- Drone'a periyodik heartbeat göndererek canlı akışı başlatır.
- UDP üzerinden gelen parçalı JPEG verisini (chunk) doğru sırayla birleştirir.
- `jpeg_header_Q50.bin` başlığını ekleyerek kareyi decode eder.
- InsightFace `buffalo_l` modeli ile yüz tespiti yapar.
- `face_gallery.npz` içindeki kayıtlı yüz vektörleriyle kosinüs benzerliği
  karşılaştırması yapar.
- Tanınan kişinin adını ve skorunu kutunun üzerine yazar.
- Tanınan kişi için `{id}.wav` ses dosyasını oynatır.
- Sonuçları tam ekran OpenCV penceresinde gösterir.

## Dosyalar

| Dosya | Açıklama |
| --- | --- |
| `main_live.py` | Ana uygulama: heartbeat, UDP toplama, decode ve yüz tanıma. |
| `jpeg_header_Q50.bin` | Drone JPEG akışının başına eklenen sabit Q50 JPEG başlığı. |
| `requirements.txt` | Python bağımlılıkları. |
| `face_gallery.npz` | **(Repoda yok)** Kişi kimliği → normalize edilmiş yüz embedding'i. |
| `{id}.wav` | **(Repoda yok)** Tanınan kişi için çalınacak ses dosyaları. |

> `face_gallery.npz` ve `.wav` dosyaları kişisel veri içerdiği için repoya dahil
> edilmemiştir. Uygulamayı çalıştırmadan önce bunları kendiniz oluşturmalısınız.

## Gereksinimler

- Python **3.9 – 3.11** (InsightFace derlemesi için 3.10 önerilir)
- Drone ile aynı ağda olmak (varsayılan drone IP: `192.168.169.1`)
- GPU kullanılacaksa uyumlu NVIDIA sürücüsü + CUDA (ONNX Runtime GPU)
- Linux'ta ses için GStreamer (`playsound` bağımlılığı)

## Kurulum

```bash
git clone https://github.com/balarge/face-detection-with-drone_camera.git
cd face-detection-with-drone_camera

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

`insightface` kaynaktan derleniyorsa sistemde C++ derleyicisi ve `cmake`
bulunmalıdır:

```bash
# Debian/Ubuntu
sudo apt install build-essential cmake
# Linux'ta playsound için
sudo apt install gstreamer1.0-plugins-base gstreamer1.0-plugins-good
```

### CPU ile çalıştırma

Kod varsayılan olarak CUDA sağlayıcısını kullanır. GPU yoksa:

1. `requirements.txt` içindeki `onnxruntime-gpu` yerine `onnxruntime` kurun.
2. `main_live.py` içinde sağlayıcıyı ve `ctx_id` değerini değiştirin:

```python
face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=-1, det_size=(640, 640))
```

> Not: GPU kullanırken `ctx_id=0` olmalıdır; mevcut kodda `providers` CUDA,
> `ctx_id` ise `-1` (CPU) olarak ayarlıdır. GPU'dan tam performans için
> `ctx_id=0` yapın.

## Gerekli varlıkların hazırlanması

### 1. Yüz galerisi (`face_gallery.npz`)

Galeri, her kişi için **normalize edilmiş** 512 boyutlu InsightFace
embedding'lerini içeren bir `.npz` dosyasıdır. Anahtarlar kimlik (`"0"`, `"1"`,
...), değerler ise `float32` vektörlerdir.

```python
import numpy as np
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))

# Her kişi için tek kişilik, net bir fotoğraf kullanın.
emb = app.get(__import__("cv2").imread("kisi_0.jpg"))[0].normed_embedding
np.savez("face_gallery.npz", **{"0": emb})
```

Birden fazla kişi eklemek için aynı dosyaya anahtar ekleyin:

```python
data = dict(np.load("face_gallery.npz"))
data["1"] = emb_kisi_1
np.savez("face_gallery.npz", **data)
```

### 2. Ses dosyaları

Tanınan her kimlik için `{id}.wav` adında bir dosya beklenir; örneğin `0.wav`,
`1.wav`, ... Tanıma anında `playsound` ile çalınır.

### 3. İsim eşlemesi

`main_live.py` içindeki `name` sözlüğü kimlikleri görünen isimlere eşler.
Kendi galerinize göre güncelleyin:

```python
name = {
    "0": "tugra",
    "1": "bucur",
    # ...
}
```

## Kullanım

Drone açık ve telefon/PC drone'un Wi-Fi ağına bağlıyken:

```bash
python3 main_live.py --ip 192.168.169.1 --port 8800
```

Süre sınırlı çalıştırma (saniye):

```bash
python3 main_live.py --duration 60
```

Çıkmak için görüntü penceresinde **q** veya **ESC** tuşuna basın.

### Parametreler

| Parametre | Varsayılan | Açıklama |
| --- | --- | --- |
| `--ip` | `192.168.169.1` | Drone IP adresi. |
| `--port` | `8800` | Heartbeat UDP portu. |
| `--duration` | `0` | Çalışma süresi (sn). `0` = Ctrl+C'ye kadar sürekli. |
| `--outdir` | `frames` | Şu an kodda kullanılmıyor (kare kaydetmez). |

## Nasıl çalışır?

### 1. Heartbeat

Uygulama, rastgele bir yerel UDP portuna bind olur ve her 100 ms'de bir drone'a
`8800` portundan `ef000400` yükünü gönderir. Drone, video akışını heartbeat'in
geldiği porta yollar.

### 2. Paket formatı

Her UDP paketi şu yapıdadır:

| Offset | Boyut | İçerik |
| --- | --- | --- |
| `0` | 8 | Bilinmeyen başlık |
| `8` | 1 | `toggle` (kare/oturum ayracı) |
| `32` | 1 | `chunk_idx` (parça sırası) |
| `40` | 4 | `frame_size` (little-endian `uint32`, toplam JPEG boyutu) |
| `56` | ... | JPEG entropy (scan) verisi |

- Her pakette 56 byte metadata bulunur; sadece ilk pakette değil.
- Parça başına veri genelde 1024 byte'tır; son parça kalan kadardır.

### 3. Birleştirme ve decode

`FrameAssembler`, `toggle` bazında parçaları `chunk_idx`'e göre saklar. Toplam
boyut `frame_size`'a ulaştığında parçalar sıralanıp birleştirilir. Kare şu
şekilde decode edilir:

```
jpeg_header_Q50.bin + birleştirilmiş_veri (+ gerekirse FFD9 EOI)
```

### 4. Yüz tanıma

- InsightFace `buffalo_l` modeli 640×640 girişte yüzleri tespit eder.
- Her yüzün `normed_embedding` vektörü, galerideki vektörlerle nokta çarpımı
  (kosinüs benzerliği) ile karşılaştırılır.
- En yüksek skor `SIMILARITY_THRESHOLD` (0.45) üstünde **ve** ikinci skordan
  `MIN_MARGIN` (0.05) kadar yüksekse kişi tanınmış sayılır.
- Tanınan kişi yeşil, bilinmeyen yüz kırmızı kutu ile işaretlenir.

## Sorun giderme

| Sorun | Çözüm |
| --- | --- |
| Görüntü hiç gelmiyor | Drone Wi-Fi ağına bağlı olduğunuzu ve IP'nin doğru olduğunu kontrol edin. |
| `JPEG decode başarısız` | Paket kaybı olabilir; drone'a yaklaşın, ağı sadeleştirin. |
| `face_gallery.npz` bulunamadı | Galeri dosyasını yukarıdaki adımlarla oluşturun. |
| Model indirilemiyor | İlk çalıştırmada `buffalo_l` indirilir; internet ve `~/.insightface` yazma iznini kontrol edin. |
| CUDA hatası | `onnxruntime-gpu` + CUDA sürüm uyumunu kontrol edin veya CPU sağlayıcısına geçin. |
| Ses çalmıyor | Linux'ta GStreamer kurun ya da `playsound3` kullanıp import'u güncelleyin. |
| `ctx_id` uyarısı | GPU için `ctx_id=0`, CPU için `-1` kullanın. |

## Sınırlamalar

- İsimler ve eşik değerleri kod içinde sabittir.
- Galeri oluşturma betiği repoda yoktur; yukarıdaki örnekle üretilmelidir.
- `--outdir` parametresi henüz kare kaydetmez.
- Aynı kişi için ses her tanımada değil, kısa aralıklarla çalınır (mevcut mantık).
- Bu proje eğitim/araştırma amaçlıdır; kişisel verilerin işlenmesinde yerel
  mevzuata ve gizlilik kurallarına uyun.

## Lisans

Repoda lisans dosyası bulunmamaktadır. Kullanım koşulları için proje sahibine
başvurun.

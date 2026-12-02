import base64
from io import BytesIO
import json
import sys
import time
import urllib.request
from PIL import Image

if len(sys.argv) < 2:
    print(
        "Uso: python3 scripts/image_size_expansion.py <caminho-da-imagem>\n"
        "Ex.: python3 scripts/image_size_expansion.py "
        "benchmarks/datasets/vehicles/images/cars/real_bmw_1.jpg"
    )
    raise SystemExit(1)

image_path = sys.argv[1]
url = "http://127.0.0.1:8000/v1/systemone"
for i in range (10):
  print(f"\n Round {i} \n")

  for size in range(100, 1001, 10):
      # 1. Abre a imagem escolhida, converte para RGB e codifica (JPEG q50) no tamanho atual
      with Image.open(image_path) as src:
          img = src.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)

      buf = BytesIO()
      img.save(buf, format="JPEG", quality=50)
      b64 = base64.b64encode(buf.getvalue()).decode("ascii")

      # 2. Monta 1 request com apenas a pergunta "color" (critérios de description_ollama_v1.json)
      payload = {
          "model": "Cloudflare/clef-flash",
          "state": "Describe only the visible attributes of the target in this image.",
          "images": [f"data:image/jpeg;base64,{b64}"],
          "questions": {
              "color": {
                  "type": "choice",
                  "criteria": {
                      "black": "Black",
                      "white": "White",
                      "gray_silver": "Gray or silver",
                      "red": "Red",
                      "blue": "Blue",
                      "green": "Green",
                      "yellow": "Yellow",
                      "orange": "Orange",
                      "brown": "Brown",
                      "purple": "Purple",
                      "pink": "Pink",
                      "unknown": "No car or color not identifiable / not visible",
                  },
              }
          },
      }

      # 3. Envia 1 POST e mede o tempo
      req = urllib.request.Request(
          url,
          data=json.dumps(payload).encode("utf-8"),
          headers={"Content-Type": "application/json"},
          method="POST",
      )
      t0 = time.perf_counter()
      with urllib.request.urlopen(req, timeout=60) as resp:
          raw = json.load(resp)
      ms = (time.perf_counter() - t0) * 1000

      answer = raw.get("result", raw)["answers"]["color"]
      print(f"Tamanho: {size}x{size}")
      print(f"Imagem : {image_path}")
      print(f"Cor    : {answer.get('choice')} (logprob={answer.get('logprob')})")
      print(f"Tempo  : {ms:.1f} ms")
      print("---")

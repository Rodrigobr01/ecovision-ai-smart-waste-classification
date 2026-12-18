# EcoVision AI — Intelligent Waste Classification
**Rodrigo Brizola | v1.0.0 | Demonstration prototype / Protótipo demonstrativo**

## PT-BR
Classificação de seis grupos de resíduos em imagens, interface local com webcam/upload, API FastAPI, histórico SQLite, e eventos de indicação de compartimento simulados. O modelo inicial é Random Forest com descritores de cor, intensidade e orientação de gradiente, escolhido para execução em CPU sem GPU. **Não é um sistema validado para descarte real.** Nenhum sensor, GPIO, MQTT ou motor físico é acionado. As imagens de exemplo foram geradas proceduralmente e não são fotos.

### Executar (Python 3.12 recomendado)
```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python generate_data.py
python model.py
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Em Linux/macOS: substitua a ativação por `source .venv/bin/activate`.
Abra http://127.0.0.1:8000 ; documentação da API em http://127.0.0.1:8000/docs.
A API aceita JPG, PNG, WebP até 5 MB. A câmera solicita permissão no navegador. Use uma amostra primeiro. A aplicação grava categoria, score e data UTC em events.db, não as imagens. A aplicação é destinada exclusivamente ao localhost (não há autenticação).
Para regenerar e testar o modelo:
```bash
python generate_data.py
python model.py
python -m unittest discover -s tests -v
```
O modelo salvo via joblib é um artefato executável: use apenas o modelo gerado localmente ou recebido de fonte confiável. Não carregue modelos de terceiros não verificados.

## EN
A lightweight six-class image classification proof of concept. The included synthetic model demonstrates the end-to-end pipeline, not real-life accuracy. Local browser upload and camera capture, REST endpoints, SQLite history and simulated compartment instructions. Run the commands above. No physical device integration, deep-learning training, or deployment has been performed.

### Dataset and evaluation
600 seeded synthetic illustrations (100/class); stratified split: 450 train, 150 holdout. See artifacts/metrics.json. These are procedurally similar images and the measured accuracy must not be interpreted as field performance. The confidence score is an uncalibrated model score; distance screening and 0.65 threshold are heuristic, not guarantees.

### Real images — next stage
Recommended source: [UCI RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste), Single, Iranmanesh & Raad (2023), 4,752 images in nine categories. Follow the source's applicable license/attribution terms before downloading or redistributing. No third-party images are bundled.
Extract the dataset into a local folder, then run:
```bash
python model.py --data path/to/RealWaste
```
This trains the lightweight baseline on input photographs and replaces the demo model. Cardboard/paper are merged; food organics/vegetation merged; textile/miscellaneous trash merged as a *prototype mapping*, not final disposal guidance. Verify local sorting policy. For field acceptance, use separate sites, cameras and dates, deduplicate samples, capture a representative validation set, calibrate scores and report per-class recall/F1, abstention rate and confusion matrix. A future MobileNetV3 or detector model can be evaluated against the baseline; it is not implemented or trained in v1.0.0.

### Hardware architecture (proposed)
Camera → Raspberry Pi → local API → classification + manual review → adapter → ESP32/LED/actuator.
Start with LED-only bench demo. Before any moving mechanism, require hardware interlocks, guarded enclosure, emergency stop, timeouts, power design, manual override and qualified engineering review. Do not connect the demo directly to motor controls. MQTT events are a suggested future transport; current response is simulated JSON only.

### API
| Method | Route | Purpose |
|---|---|---|
| GET | /api/health | readiness |
| POST | /api/classify | multipart file |
| POST | /api/demo/{label} | generated example |
| GET | /api/history | latest 100 events and counts |
| GET | /api/metrics | evaluation metadata |

### Proposed client acceptance
First software prototype: six-class image inference, unknown review, visual response, event history, API docs and integration guidance. Real data model and device testing require the customer's representative data and hardware. No guarantee of site accuracy, throughput, or automated sorting until accepted in field tests.

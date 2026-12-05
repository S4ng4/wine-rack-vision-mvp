# Wine Rack Vision — MVP

Monitoraggio degli scaffali del vino con telefoni come camere: ogni cellulare punta a uno scaffale, rileva prelievi e rientri delle bottiglie per slot e registra gli eventi.

Due versioni dello stesso sistema, stessa mappa slot (6 slot, 2 ripiani × 3) e stessa logica: **gate interazione → debounce 2s → evento** (`BOTTLE_PICKUP` / `BOTTLE_RESTOCK_OR_RETURN`).

| | Mobile (questa pagina) | Server Python |
|---|---|---|
| File | `index.html` | `wine_rack_mvp.py` |
| Camera | Quella del telefono (browser) | Webcam, video, IP camera RTSP |
| Riconoscimento | Confronto per slot vs calibrazione | YOLOv8 (bottle / person) |
| Serve installare | Niente | Python + dipendenze |
| Ideale per | Test immediato con più telefoni | Postazione fissa / PoE |

## Test dal telefono — 30 secondi (consigliato per iniziare)

1. Apri dal telefono: **https://s4ng4.github.io/wine-rack-vision-mvp/**
2. Seleziona lo scaffale di quel telefono (`R1`, `R2`, `R3`…) — ogni telefono ne monitora uno diverso.
3. Tocca **Avvia camera**, inquadra lo scaffale e fissa il telefono.
4. Con tutti gli slot pieni tocca **Calibra: tutti pieni**.
5. Togli una bottiglia, aspetta che la mano esca dall'inquadratura: dopo ~2 secondi l'evento compare nel log. Rimettila: registra il rientro.
6. Nessuna camera libera? **Demo senza camera** simula prelievi e rientri. Gli slot si possono anche toccare per correggere a mano. Eventi esportabili in JSON.

> La camera nel browser richiede HTTPS: la pagina GitHub Pages lo è già. Su rete locale col server Python usa invece la modalità sotto.

## Server Python

```bash
pip install -r requirements.txt

# Simulazione sintetica, nessuna camera
python wine_rack_mvp.py --simulate

# Webcam del PC
python wine_rack_mvp.py --source 0

# Telefono come IP camera (app tipo "IP Webcam" / "DroidCam" sullo stesso Wi-Fi)
python wine_rack_mvp.py --source "rtsp://192.168.1.50:554/stream1"
```

Il server parte su `0.0.0.0:8000`: dalla stessa Wi-Fi, gli altri telefoni aprono `http://<IP-del-PC>:8000` e vedono dashboard live, stream e log eventi (SQLite + snapshot per evento).

## Struttura

- `index.html` — MVP mobile standalone (GitHub Pages, nessun backend)
- `wine_rack_mvp.py` — OpenCV + YOLOv8 + state machine ROI + FastAPI + WebSocket
- `rack_map.json` — mappa slot: poligoni normalizzati 0–1, SKU e nome vino per slot. Modificala per adattarla al tuo scaffale reale
- `requirements.txt`

## Limiti noti dell'MVP

- Mobile: il rilevamento è per differenza di luminosità media per slot rispetto alla calibrazione — luce stabile e telefono fisso sono obbligatori; ricalibra se cambia la luce.
- Server: YOLOv8 COCO riconosce "bottle" in modo generico, non l'etichetta — l'identità del vino viene dallo slot (`rack_map.json`), non dalla bottiglia.
- Nessuna sincronizzazione centrale tra telefoni nella versione mobile: ogni telefono tiene il suo log (export JSON). Il passo successivo naturale è un endpoint centrale che raccoglie gli eventi di tutti i rack.

## Roadmap breve

1. Endpoint centrale eventi (i telefoni POSTano a un unico server)
2. Editor visuale dei poligoni slot direttamente da telefono
3. Verifica foto a bassa confidenza (snapshot + vision model)

# LocateAnything camera test

Testovaci Docker Compose stack pro `nvidia/LocateAnything-3B` s jednoduchym webovym UI. Kamera bezi v prohlizeci pres `getUserMedia()`, aktualni snimek se zmensi v canvasu a posle do FastAPI backendu, kde se jednou lazy nacte model a provede inference.

## Co je uvnitr

- `docker-compose.yml` - spusteni GPU containeru s persistentni HF cache v `./hf_cache`.
- `Dockerfile` - CUDA 12.8 image + PyTorch `cu128`, vhodnejsi pro RTX 50xx / Blackwell.
- `app/main.py` - FastAPI endpointy `/`, `/health`, `/api/predict`.
- `app/locate_worker.py` - wrapper kolem Hugging Face Transformers remote-code modelu.
- `app/static/*` - kamera, prompt, volba ulohy, downscale obrazu a kresleni boxu/bodu.

## Prvni spusteni

1. Zkopiruj si env soubor:

   ```powershell
   Copy-Item .env.example .env
   ```

2. Pokud Hugging Face vyzaduje token nebo potvrzeni licence, nastav v `.env`:

   ```text
   HF_TOKEN=hf_...
   ```

3. Spust container:

   ```powershell
   docker compose up --build
   ```

4. Otevri:

   ```text
   http://localhost:8080
   ```

Prvni request bude pomaly, protoze se stahne a nacte model. Dalsi requesty uz pouzivaji stejneho workera v pameti.

Frontend jde otevrit i pres WebStorm static server z `app/static/index.html`. V takovem pripade JavaScript posila inference requesty na `http://localhost:8080/api/predict`, takze Docker/FastAPI backend musi porad bezet.

## Telefon jako kamera, PC jako monitor

Backend umi sdilenou `Session`. Zdrojove zarizeni po kazde inferenci ulozi posledni frame a vysledek pod zvolenym nazvem session. Druhy prohlizec muze stejnou session sledovat.

Priklad:

1. Na PC spust backend:

   ```powershell
   docker compose up --build
   ```

2. Na telefonu otevri adresu backendu v siti, napr.:

   ```text
   http://192.168.1.50:8080/static/index.html
   ```

3. Na telefonu nastav:

   - `Session`: napr. `test`
   - `Publikovat framy`: zapnuto
   - `Kamera`, `FPS kamery`, `Vstup modelu`, `Auto inference` podle zateze
   - spust kameru a auto inferenci

4. Na PC otevri stejnou appku a nastav stejnou `Session`, pak klikni `Sledovat session`.

Pozor: mobilni prohlizece casto povoli kameru jen na HTTPS nebo `localhost`. Pokud telefon odmita kameru na `http://IP-PC:8080`, bude potreba pustit backend pres HTTPS reverse proxy, tunel, nebo lokální certifikat.

Soucasna appka kresli boxy/body z LocateAnything. Pokud budes chtit skutecne pixelove masky, dobry dalsi krok je pridat segmentacni model typu SAM/SAM2 a pouzit LocateAnything box nebo point jako prompt pro masku.

## Nastaveni pro RTX 5070 Ti

Default je zamerne opatrny:

```text
MODEL_DTYPE=bfloat16
GENERATION_MODE=hybrid
MAX_NEW_TOKENS=1024
MAX_IMAGE_EDGE=960
TEMPERATURE=0.2
```

Pokud narazis na VRAM/OOM:

- v UI sniz `Vstup modelu` na `640 px`,
- sniz rozliseni kamery treba na `640 x 360`,
- nastav `Auto inference` na delsi interval nebo ji vypni,
- v `.env` sniz `MAX_NEW_TOKENS` treba na `512`,
- pouzij `GENERATION_MODE=fast`,
- zavri dalsi aplikace, ktere drzi VRAM.

Pokud je vysledek slabsi, ale VRAM staci:

- zkus `Vstup modelu` `1280 px`,
- zkus vyssi rozliseni kamery, pokud potrebujes ostrejsi zdrojovy frame,
- zkus `GENERATION_MODE=hybrid` nebo `slow`,
- zvys `MAX_NEW_TOKENS`.

## Prompt rezimy

UI umi pripravit prompt podle sablon z model card:

- `Najit vsechny instance popisu` -> `Locate all the instances that match...`
- `Detekce kategorii` -> kategorie oddel carkou, napr. `person, cup, keyboard`
- `Ukazat na popis` -> vraci body
- `Detekovat vsechen text` -> OCR/text boxes
- `Vlastni prompt` -> posle text bez uprav

Model casto vraci souradnice jako tokeny ve tvaru `<box><x1><y1><x2><y2></box>` normalizovane na rozsah `0..1000`; backend je prepocita na pixely zmenseneho snimku a frontend je prekresli do nahledu.

## Overeni

```powershell
docker compose ps
docker compose logs -f
curl http://localhost:8080/health
```

Health endpoint ukaze, jestli container vidi CUDA a jaka GPU je dostupna. Pokud `cuda_available` neni `true`, zkontroluj instalaci NVIDIA driveru a NVIDIA Container Toolkit.

## Poznamky

- Pro kameru staci `localhost`; prohlizece ho berou jako secure context.
- Container nepotrebuje pristup k fyzicke kamere.
- Model je podle NVIDIA urceny pro research/development a licence je nekomercni; pred produkcnim pouzitim si projdi podminky na Hugging Face.

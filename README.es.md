[English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | **Español**

# ReelForge

Motor de producción y edición automática de video multi-hardware: del guion técnico (`brief.json`) al paquete listo para publicar, verificado por compuertas estrictas de calidad. Estos tres demos se generaron 100% sin conexión en CPU y pasaron todas las compuertas:

| Datos | Tipografía cinética | Clip hablado |
|---|---|---|
| ![El número 144 sobre una red luminosa](docs/assets/hero_data_shock.gif) | ![Palabras con contorno y subtítulo bilingüe](docs/assets/hero_tech_kinetic.gif) | ![Clip hablado con subtítulos bilingües sincronizados](docs/assets/hero_podcast_clip.gif) |
| [informe](docs/assets/hero_data_shock.report.json) | [informe](docs/assets/hero_tech_kinetic.report.json) | [informe](docs/assets/hero_podcast_clip.report.json), voz sintetizada, [CC0](examples/templates/podcast_clip/README.md) |

```bash
reelforge autopilot examples/templates/data_shock/brief.json --out out/data_shock
reelforge autopilot examples/templates/tech_kinetic/brief.json --out out/tech_kinetic
reelforge autopilot examples/templates/podcast_clip/brief.json --out out/podcast_clip
```

![Comparación de los mismos clips con compuertas desactivadas frente a ReelForge](docs/assets/gates_off_vs_on.png)

## Instalación

Instala `reelforge` directamente desde su etiqueta oficial en GitHub (requiere Python 3.11+ y `git`):

```bash
pip install "reelforge @ git+https://github.com/always7895/reelforge.git@v6.0.0"
pip install "reelforge[ffmpeg] @ git+https://github.com/always7895/reelforge.git@v6.0.0"
reelforge doctor
reelforge autopilot --demo --out out/demo
```

ReelForge v3.2.0 (antes FrameCraft) utiliza un nombre limpio de paquete y CLI (`reelforge`), migra automáticamente los recibos y registros históricos de `~/.framecraft` y mantiene compatibilidad con las variables `FRAMECRAFT_*`. Toda salida permanece en estado `HOLD` hasta que apruebes explícitamente con `--approve-publish`. No garantiza visualizaciones (todos los pronósticos figuran como `UNVERIFIED`).

![Ocho etapas del pipeline desde el brief hasta el paquete de publicación](docs/demos/demo_pipeline_architecture.png)

## Novedades de v3.2.0: Estilos múltiples, `canvas2d` en CPU y QA consciente del estilo

![Muestra determinista en CPU de los 7 StylePacks principales con niveles honestos de render_fidelity](docs/assets/styles_showcase.png)

```bash
reelforge styles
reelforge autopilot --demo --style stick_whiteboard --out out/stick_demo
reelforge ideate "How batteries age" --style blockbuster --aspect 16:9 --out out/plan
```

- **7+ StylePacks honestos y motor `canvas2d` solo CPU**: Incluye `blockbuster`, `commercial_ad`, `motion_2d`, `cgi_3d`, `anime_cel`, `stick_whiteboard`, `fresh_pastel` y `storybook_25d` con niveles transparentes (`native_cpu`, `asset_driven_cpu`, `animatic_preview`), renderizando pizarra de figuras de palo (ebullición a 8 Hz), manga dinámico, Ken Burns 2.5D y animatics 2.39:1 sin GPU.
- **Flujo T2I->I2V en 2 etapas, imágenes de referencia y múltiples formatos**: Bloqueo SHA-256 de fotogramas clave con `keyframe_engine`, enlace `ref_image`/`style_image` en `comfy_custom` y zonas seguras para 9:16, 16:9 y 1:1.
- **Diálogo multilocutor, mezcla Foley/BGM y 5 mejoras de QA sin brechas**: Empaquetado exacto multilocutor en un mismo plano, 5 micro-SFX calibrados, 5 nuevas LUT integradas, letterbox determinista, validación de polaridad de tinta oscura y QA consciente de cadencia (en doses/treses), `camera="2d_plate"`, movimiento en lienzos dispersos (bloqueando videos congelados con subtítulos móviles), recorte de ventana activa en letterbox y agrupamiento espacial con bordes Sobel.

## Novedades de v3.0.0

### 1. Gestión dinámica de VRAM local (ComfyUI + LLM local + Blender)
- En estaciones de trabajo con una sola GPU, ReelForge descarga automáticamente modelos inactivos de ComfyUI mediante `POST /free` y confirma la liberación con `nvidia-smi` antes de ceder la GPU a un LLM local, Diffusers o Blender.
- Respeta estrictamente `--no-local-gpu`, `REELFORGE_DISABLE_LOCAL_GPU=1` y `CUDA_VISIBLE_DEVICES`, y nunca interrumpe colas activas.

### 2. Cinco mejoras de edición automática de código abierto (100% offline en CPU)
- **YuNet ONNX (MIT) integrado + reencuadre de hablante activo**: funciona en OpenCV 4 y 5 (carga desde memoria compatible con rutas Unicode); incorpora suavizado analítico de resorte críticamente amortiguado, seguimiento de ROI bucal y pantalla dividida automática para dos hablantes (`reelforge reframe --layout single|auto|split`).
- **Recorte adaptativo de silencios en banda vocal**: FFT por canal en 300–3400 Hz con suelo de ruido bimodal acotado a `[-50, -28] dBFS`, márgenes asimétricos de 80/120 ms y soporte opcional de Silero-VAD ONNX local (`--vad silero`).
- **Extractor de momentos destacados sin cortar palabras**: ajuste de límites en 3 niveles y puntuación semántica opcional de segunda etapa con LLM local (`clip --llm`).
- **Detección de escenas HSV+Luma en streaming y sincronización pico-a-ritmo**: consumo menor a 50 MB de RAM con rechazo de flashes de un fotograma, detección de downbeats/drops y ajuste interno de `trim` (`align_peaks_to_beats`) preservando handles de transición y evitando solapamientos.
- **Inserción de B-Roll en línea de tiempo con 0 cuadros de desfase labial**: `reelforge broll` cubre segmentos largos sin cortar `Timeline.audio` y desplaza `resumed_trim` con precisión exacta.

### 3. Inicialización multi-hardware, SDK Python de 3 líneas y configuración segura de Harness

```bash
reelforge init --out ~/.reelforge/profile.json
reelforge harness setup --root ./out --targets claude,codex,cursor,antigravity,pi
reelforge studio --root out
```

```python
from reelforge import Studio

studio = Studio.auto("out")
report = studio.autocut("talk.mp4", count=3, seconds=30, vertical=True, layout="auto")
```

- `reelforge init` detecta configuraciones solo CPU, Apple Silicon, GPU única/múltiple y carriles en la nube.
- `reelforge harness setup` opera en modo `dry-run` por defecto (`--apply` para escribir), exige un `--root` aislado con copias de seguridad `0o600` y soporta Claude Code, Codex, Cursor, Antigravity y Pi.
- La interfaz local `reelforge studio` (solo `127.0.0.1`) añade `/api/vram`, `/api/autocut` y `/api/workflows`.

## Motores compatibles y paquetes para 6 plataformas

| Categoría | Motores | Detalles |
|---|---|---|
| Nube | Flow, Colab, fal.ai, SwarmUI, HttpJob, ComfyUI Remote | Formato unificado `JobSpec`, bloqueo de presupuesto `--max-usd` y registro idempotente |
| GPU local | ComfyUI Local, Custom Workflow, Diffusers, Blender GPU, Local LLM | Liberación dinámica de VRAM y aislamiento estricto con `--no-local-gpu` |
| CPU local | Procedural, Three.js / GLSL, Manim, ScreenComposer | Render determinista fotograma a fotograma sin GPU |

![Matriz de verificación previa para seis plataformas](docs/demos/demo_publish_matrix.png)

Consulta la documentación completa y las pruebas verificadas en [README.md](README.md) y [docs/TESTED.md](docs/TESTED.md).

## Licencia

MIT. Términos de terceros en [NOTICE.md](NOTICE.md) y registro de cambios en [CHANGELOG.md](CHANGELOG.md).

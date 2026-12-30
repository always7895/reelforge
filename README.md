**English** | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Español](README.es.md)

# ReelForge

From a brief to a measured, upload-ready film. These three are made by code on a CPU, offline, and passed every gate:

| Data | Moving words | Spoken clip |
|---|---|---|
| ![The number 144 over a network of light, then what it counts](docs/assets/hero_data_shock.gif) | ![Outlined words pop up one by one, with a Chinese line below](docs/assets/hero_tech_kinetic.gif) | ![A spoken clip with captions in two languages that follow the voice](docs/assets/hero_podcast_clip.gif) |
| [report](docs/assets/hero_data_shock.report.json) | [report](docs/assets/hero_tech_kinetic.report.json) | [report](docs/assets/hero_podcast_clip.report.json), voice made by a program, [CC0](examples/templates/podcast_clip/README.md) |

```bash
reelforge autopilot examples/templates/data_shock/brief.json --out out/data_shock
reelforge autopilot examples/templates/tech_kinetic/brief.json --out out/tech_kinetic
reelforge autopilot examples/templates/podcast_clip/brief.json --out out/podcast_clip
```

![The same clips edited twice. With the gates off: black opening, unreadable text, a strobe. With ReelForge: all three pass](docs/assets/gates_off_vs_on.png)

The same clips and words, edited twice. On the left nobody checks, and three defects were planted; the gates stop that film. On the right is the film that ReelForge assembles. Remake all of this with `python tools/render_hero_showcase.py`.

Install `reelforge` directly from its tagged release on GitHub (requires `git`):

```bash
pip install "reelforge @ git+https://github.com/always7895/reelforge.git@v7.1.0"
```

### Smart Disk Hygiene & Auto-Clean (v7.1.0)
- `reelforge clean out --preset workspace` previews safe cleanup across `runs`, `cache`, `temp`, `backups` (keeps newest N copies, never deletes orphan backups without primary), `scratch` (respects nested active locks & grace period), and `redundant` (exact SHA256 duplicates & archived drafts strictly outside the Referenced-Asset Shield).
- Add `--quarantine --apply` to move candidates into `DIR/.reelforge_quarantine/<run_id>/` with SHA256-verified `--restore <run_id>` and `--purge-quarantine --older-than-days 14`.
- Post-pipeline auto-clean via `reelforge autopilot ... --auto-clean` or `REELFORGE_AUTO_CLEAN=1` (always skips cleanup on failed runs) and Studio `POST /api/clean`.

ReelForge v3.2.0 (formerly FrameCraft) uses the clean `reelforge` package and CLI name, automatically migrating historical `~/.framecraft` receipts/ledgers and honoring legacy `FRAMECRAFT_*` environment variables as fallback. `reelforge doctor` checks your environment, FFmpeg, face detector, and backends.

A video production engine for any genre, from a brief to an upload package. Cloud, local and programmatic backends share one job format. The result is scheduled, assembled frame by frame, measured by hard quality gates and packed for six platforms. No local GPU is required.

![Eight stages from brief to upload package, with the engines of stage 3](docs/demos/demo_pipeline_architecture.png)

ReelForge checks structure: a moving first 2 seconds, rhythm, readable text, sound level, no frozen pictures, and, if you want, two openings to test against each other. **It does not promise views.** Reach depends on your content, your account and your audience, so every forecast field says `UNVERIFIED`.

## See it run

Needs Python 3.11+. FFmpeg comes from your system or from the `ffmpeg` extra; `ffprobe` is used when present and not required.

```bash
pip install "reelforge[ffmpeg] @ git+https://github.com/always7895/reelforge.git@v7.0.0"
reelforge doctor
reelforge autopilot --demo --out out/demo
```

The `examples/` used further down are in this repository, not in the package. The demo works offline on the CPU: no key, no model, no browser. It takes seconds, not minutes, on a desktop. You get:

| File in `out/demo` | What it is |
|---|---|
| `film_A.mp4` | A playable 9:16 film. With `--ab` also `film_B.mp4`: same body, different hook |
| `report_A.png` | What the gates measured |
| `publish/` | Film, cover, texts and a check report per platform |
| `report.json`, `storyboard.json` | Every stage and every number, with stable status and error codes |
| `provenance.json` | Every file in the film, what it was made from and its declared rights |

The score of the demo is synthesized from its own cuts. Its sync result is therefore marked `sync_evidence: "by_construction"` and proves nothing about editing quality.

What was tested, and how: [docs/TESTED.md](docs/TESTED.md).

## Skills and what they look like

The other pictures are made by `python tools/make_demos.py` with the code in this repository. More detail: [docs/SKILLS_SHOWCASE.md](docs/SKILLS_SHOWCASE.md).

### The real pipeline at work

Every number is read from a gate in the same run: `python tools/render_showcase_gifs.py`.

![A 3D shape turns under a light shaft; the card on it has a measured contrast above 4.5](docs/assets/demo_3d_card.gif)

A real Three.js shot, assembled with an `edge_band` card. The contrast is the lowest of any frame of the encoded film.

![Caption words light up one after the other in English and Chinese, with the measured contrast of both colours](docs/assets/demo_karaoke_wcag.gif)

Karaoke captions drawn by `CardLayer`. The spoken word and the other words are measured separately; both have to reach WCAG 4.5.

![Two films side by side: a moving ball on a still picture fails, the same ball on a live background passes](docs/assets/demo_qa_gates.gif)

Same ball, same card. On the left the background is one still picture and the text has no backing: `detect_frozen_background()` and the contrast gate fail it, while a plain static check finds nothing.

### Shader and light effects

![Four animated effects: a lit torus knot in GLSL, a nebula, caustics and light ribbons](docs/demos/demo_skill_glsl_shader.gif)

```bash
reelforge fx examples/fx_scene.json --out fx.mp4
```

The first panel is GLSL in Three.js, rendered by headless Chromium on the CPU (`playwright install chromium`). The others come from the `procedural` engine in plain NumPy.

### Kinetic text on a clean film gradient

![Text rises over moving light; measured contrast of three layers is shown next to it](docs/demos/demo_skill_kinetic_typography.gif)

```bash
reelforge assemble timeline.json --out master.mp4
```

`edge_band` fades in from the frame edge, `clean_shadow` follows the letters, `box` is a soft plate. The engine picks the weakest backing that keeps WCAG 4.5 on the encoded film. In this sample the lowest value of each layer is above 5.0.

### Quality gate: frozen background, contrast, loudness

![A gate report that fails a film because the background of its second shot is a still picture](docs/demos/demo_skill_vqa_frozen_bg.png)

```bash
reelforge vqa master.mp4
reelforge structure master.mp4 --timeline timeline.json
```

A subject that moves in front of a still picture fools a normal static check. This gate looks at the border of the picture and tolerates encoder pulses of up to 4 frames. For a tripod or slide shot set `"camera": "locked"` on its cut: a still picture is then a warning instead of a failure.

### One film, six platforms

![Check results of one film for six platforms, and the files of the upload package](docs/demos/demo_publish_matrix.png)

```bash
reelforge publish --video film.mp4 --platforms all --meta examples/publish_meta.json
```

### Manuals for AI agents

| Skill | For |
|---|---|
| [cloud-video-production](reelforge/_skills/cloud-video-production/SKILL.md) | Brief to upload package, choosing a backend, audio realism, assembly |
| [hook-lab](reelforge/_skills/hook-lab/SKILL.md) | Designing hooks, one-change variants, anti-repetition rhythm checks |
| [creator-visual-grammar](reelforge/_skills/creator-visual-grammar/SKILL.md) | Caption styles, transitions, colour, split screen, deterministic FX |
| [universal-style-mastery](reelforge/_skills/universal-style-mastery/SKILL.md) | 22-StylePack routing (`route_style`), same-track viral benchmarking, Flow + Colab GPU recipes, pure-CPU `mini3d` / `puppet2d`, `editorial_clean` VF typography |
| [viral-style-benchmark](reelforge/_skills/viral-style-benchmark/SKILL.md) | 7-track 30-reference viral benchmark registry (`benchmark-style`), 6-axis `>= 85` anti-toy-quality gate, and Colab GPU / Flow recipe bridge (`cloud-recipe`) |

4 redundant manuals were pruned by pre-registered blinded 3x3 ablation ([docs/PROSE_AUDIT_AND_ABLATION.md](docs/PROSE_AUDIT_AND_ABLATION.md)); enforceable rules live in `reelforge schema`, `reelforge lint-rules`, `reelforge audio-realism` and `reelforge rhythm`.

They are part of the package. Copy them into a folder that your agent reads; you name the folder, and files that exist are never overwritten:

```bash
reelforge skills install --dest my-project/skills
```

## Zero to publish in 8 steps

One command runs all eight. Each step says what you do and what you can check.

```bash
reelforge autopilot examples/brief.json --out out/orbit
reelforge autopilot examples/brief.json --ab --out out/orbit
reelforge autopilot --template "How rivers bend" --out out/rivers
reelforge autopilot --topic "How rivers bend" --out out/rivers-plan
```

`--topic` asks a language model for a storyboard about your subject, see [From a subject to a film](#from-a-subject-to-a-film).

`--template` puts your title on the sample storyboard, so you have a `brief.json` to work on. **It does not make a film about your subject**, and its result cannot be sent.

1. **Storyboard and hooks.** Copy `examples/brief.json`. Write `picture` and `cause` for each shot. One film is made from the first hook; `--ab` makes both. Two hooks need the same length; change one thing between them. Shots without an `id` get one, and the complete brief is written to `brief.json` in the output folder: go on from that file, so that finished clips stay with their shot when you reorder. With `--template`, `--llm` lets a local model draft the texts. Result: `storyboard.json`.
2. **Schedule and budget.** The critical path, the lanes and the credits are planned. A plan above `budget_credits` stops here. Times are planning values.
3. **Engines and shots.** `kind` is `fx`, `scene3d` or `video`; `engine: "auto"` takes the first engine that accepts the job. CPU engines render at once. Others need `--submit`. If a clip is missing, the run ends with `WAITING` and names the file. Put it there and run the same command again. Clips from outside may have any size and frame rate; they are cut and converted to the film.
4. **Look.** Per shot: `card`, `card_position`, `card_style` (`edge_band`, `clean_shadow`, `box`, `outline`), `card_size`, `card_motion` (`rise`), `enter` (`cut`, `punch`, `dip`) or `transition`. For the film: `look`. See [Creator look](#creator-look).
5. **Sound.** Give your mix in `audio`, or a placeholder score with a hit on every cut is made. Your mix has to be as long as the film, within 0.1 s: narration is never cut off in silence. Set `audio_loop` only for background music. Each variant has its own `master_A.wav`, `master_B.wav`. The master is set to -14 LUFS and measured after AAC encoding.
6. **Quality gates.** Every film is measured: format, black, duplicate and static frames, frozen background, flashes, the opening, loudness, true peak, mono, hook motion, rhythm, sync, contrast of three layers. Look at `report_A.png`.
7. **Rules and red team.** Titles, cards and every platform text go through your YAML rules. The rule file is tested against its own evasion cases.
8. **Package or publish.** `provenance.json` is written first. In a commercial brief (`intended_use`, the default) any asset whose commercial use is `forbidden` or `unknown` stops here with `RIGHTS_BLOCKED`. The default ends with `HOLD`: package ready, nothing sent. Watch the film at full size, then repeat with `--approve-publish` if you want to send it.

**What you approve is what is sent.** `--approve-publish` makes nothing: it sends the `film_A.mp4` that is on HOLD (`--variant B` for the other one). Its SHA-256 has to be the one that the gates wrote into `report.json`, and `provenance.json`, the brief and the rules have to be the same as in that run. Otherwise nothing is sent and the run ends with `APPROVAL_STALE`: run again without the option, watch the film, approve it. The result is in `publish_report_A.json`; `report.json` stays on HOLD.

**Running again.** While nothing that goes into them has changed, the sound master and the film are kept (`reused` in the report). Changed files, texts, font, encoder option, FFmpeg or ReelForge version make them again. The gates always look again.

**One platform that refuses the film does not stop the others.** A film of 75 s is too long for YouTube Shorts: the run still ends with HOLD, names that platform and its reason, and `--approve-publish` sends to the others. Once the others are done, the approval ends with `PUBLISH_BLOCKED` and exit code 1, because one platform got nothing; take it out of `platforms` to avoid that. When every platform refuses, there is nothing to approve. Unclear rights always stop all of them.

Exit codes: 0 for HOLD or PASS, 2 for WAITING, 1 for FAIL. Any stage that does not pass stops the run. `report.json` names it in `status` (`PASS`, `HOLD`, `WAITING`, `FAIL`) and `error_code`. Timing and engine routing are settled before step 1 and are listed as stage 0.

Fields of a shot that are not in the example: `engine`, `start` and `end` (keyframes), `source` (a finished clip), `camera` (`moving` or `locked`), `job` (other job fields such as `width` or `num_frames`), `estimate_s`. Files are a path, or an object with `path`, `sha256`, `in_s` (start inside a clip) and `asset_id`.

What you know about the rights of your files goes into the brief. The ids are the `asset_id` you gave, or the shot id, `<shot id>-start`, `<shot id>-end`, `audio` and `voice-<segment id>`. ReelForge records what you declare; it does not check a licence.

```json
"assets": [{"asset_id": "shot-02", "license_id": "CC-BY-4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/", "creator": "...", "source_url": "...", "commercial_use": "allowed", "attribution": "..."}]
```

## From a subject to a film

New in v1.2.0. `--topic` needs an OpenAI-compatible server: OpenAI, OpenRouter, Ollama, LM Studio, llama.cpp or vLLM.

| Variable | Meaning |
|---|---|
| `REELFORGE_LLM_BASE_URL` | Address ending in `/v1`, for example `http://127.0.0.1:11434/v1` for Ollama. Another machine needs https |
| `REELFORGE_LLM_MODEL` | Model name on that server |
| `REELFORGE_LLM_API_KEY` | Not needed for a server on this machine |
| `PEXELS_API_KEY`, `PIXABAY_API_KEY` | Optional, for stock footage. One is enough; Pexels is asked first |

- **Plan.** The model writes title, hooks, shots, cards, narration and search words. ReelForge reads them into a fixed form, checks them and writes `brief.json`; files, rights, engines and publishing cannot come from the model. An answer that cannot be used is sent back once. After that the run stops with `LLM_BAD_JSON` or `LLM_BAD_PLAN`; other codes are `LLM_NOT_CONFIGURED` and `LLM_REQUEST_FAILED`. It never falls back to the sample storyboard.
- **What you see.** With a stock key the shots are searched footage. Without one they are drawn effects under the texts of the model, not pictures of your subject. Narration is used when a voice for the language is set up.
- **Check it.** A model gets facts wrong. Read `brief.json`, correct it, then run that file. `--topic` refuses `--approve-publish`, and refuses a folder that already holds a `brief.json`.

Stock footage also works in your own brief, instead of `source`:

```json
{"picture": "Waves break on rocks", "cause": "Wind drives the swell", "seconds": 3, "stock_query": "ocean waves rocks"}
```

The clip has the orientation of the film and is long enough for the shot; no clip is used twice in a film. It goes through the same conversion as your own clips. A key in the environment is enough: no `--submit` is needed. Search answers and clips stay in `stock` in the state folder, so a second run needs no network; delete the folder to search again. Limits (HTTP 429) are waited for and retried. If nothing fits, the run stops with `STOCK_UNAVAILABLE`.

Provider, page, creator, licence and a `caveat` go into `provenance.json`. Both licences allow commercial use, but recognizable people, brands and property are not cleared: look at every clip. To refuse one, declare `"commercial_use": "forbidden"` for the shot in `assets`. Footage from a tripod may need `"camera": "locked"`.

## Narration and karaoke captions

New in v1.2.0. Add `voiceover` to the brief; a brief without it gives the same film as before.

```json
"voiceover": {"segments": [
  {"id": "open", "shot_id": "hook-a", "text": "Light bends in water.", "audio_path": "open.wav"},
  {"id": "body", "start_s": 2, "end_s": 5.5, "text": "And it draws a net.", "provider": "kokoro", "voice": "af_heart"}]}
```

- **Time.** A segment speaks inside its shot, or between `start_s` and `end_s`. A segment on `hook-a` or `hook-b` belongs to that film only, so A and B have their own `voiceover_A.wav`, `words_A.json` and `master_A.wav`. Speech that does not fit stops the run before any shot is rendered; it is never cut.
- **Voice.** `provider`: `prerecorded` (your file in `audio_path`), `external` (your command), `kokoro`, `silent` (a placeholder), `breezyvoice`, or `auto`: the first of your file, your command, `kokoro` and `breezyvoice` that is set up. The package contains no speech model. `external` runs the JSON list in `REELFORGE_TTS_COMMAND`, for example `["my-tts", "--text={text}", "--voice={voice}", "--speed={speed}", "{out_wav}"]`, without a shell. `kokoro` runs in a Python environment of its own, named in `REELFORGE_KOKORO_PYTHON`. Both can stand in `voice.json` in the state folder instead, as `tts_command` and `kokoro_python`; never in a brief. A configured voice also runs without `--submit`.
- **A voice without settings.** New in v1.6.0. `reelforge voice install` lists sources, sizes and licences and downloads about 570 MB after you agree. BreezyVoice then speaks Mandarin and English on the processor. The default voice, `female_tw`, is synthetic; it was chosen by two measurements, wrong characters and an accent classifier. **Nobody has listened to it yet**, and the classifier and the tuning of the voice both used Common Voice, so they are not fully independent. Speaking took 6.2 to 7.8 times the length of the sound on a fully loaded computer; an idle one was not measured. Numbers and samples, in Chinese: [docs/VOICE.md](docs/VOICE.md).
- **No script?** New in v1.6.0. `reelforge transcribe talk.mp4 --out talk` writes `words.json` and `.srt` from a recording, with faster-whisper. It is what the machine heard, so correct it before you publish. It refuses a folder that already holds a `words.json` or `words.srt`. Measured on 100 clips of Taiwan Mandarin: 11.9% wrong characters with `small`, 6.6% with `breeze-asr-25`.
- **Captions.** Viewers always read your script. Speech recognition only supplies the times: `pip install faster-whisper` (optional, on the CPU, downloads a model on first use). Without it the times are estimated and `words.json` says `script_estimated`. To correct times by hand, edit `words_A.json`, set `timing_source` to `manual` and run again.
- **Look.** The spoken word gets `highlight_color`, the others `color`; both have to reach WCAG 4.5 on the encoded film. `"captions": {"position": "center"}` moves the captions, for example when shots have a `card` at the bottom. `"captions": null` leaves the picture clean. `.srt` and `.ass` files are written in any case.
- **Sound.** Your `audio`, or the placeholder score, becomes the music under the voice and steps back while somebody speaks (FFmpeg `sidechaincompress`; `ducking` has `bed_db`, `threshold_db`, `ratio`, `attack_ms`, `release_ms`). The master is set to -14 LUFS and at most -2 dBTP. The report gives the measured reduction as `ducked_db`.
- **Rights.** Every recording is an asset, `voice-<segment id>` or its `asset_id`. An undeclared recording or `external` voice stops a commercial film. The rules of step 7 also read the narration.

Without a brief:

```bash
reelforge assemble timeline.json --out film.mp4 --voice voice.wav --words words.json
reelforge subtitles words.json --out subtitles --size 1080x1920
```

## Creator look

New in v1.4.0. Every field is optional; a brief without them gives the same film and keeps its finished clips.

```bash
reelforge assemble timeline.json --out film.mp4 --voice voice.wav --words words.json --caption-style bold_pop
reelforge hooks examples/brief.json --axes axes.json --out variants
reelforge hook-gate film.mp4 --timeline film.timeline.json
reelforge compose split talk.mp4 chart.png --out half.mp4 --seconds 3
```

- **Captions.** `"captions": {"preset": "bold_pop"}`: a hard outline (`backing: "outline"`), and the spoken word grows for a moment (`word_motion: "pop"`). `second_line` of a voice segment adds a second language that stands still. Every frame of the encoded film has to reach WCAG 4.5, also while a word is large.
- **Transitions.** `"transition": {"kind": "flash", "frames": 6}` on the shot that begins: `flash`, `zoom`, `whip`, `dissolve`, `slide`, 2 to 12 frames. Length, cuts and sound stay where they are. `dissolve` and `slide` need more frames of the clip before; if there are none, the run stops and nothing is held.
- **Look.** `"look": {"lut": "warm_film", "grain": 1.0}`: `warm_film`, `cool_tech`, `mono` or your own `.cube`, and grain up to 3. A still picture under grain is still found by the gates.
- **Two pictures in one.** `compose pip` and `compose split` make an ordinary clip. A picture in it gets a slow push-in, recorded as `motion_evidence: "synthetic"` in `provenance.json`.
- **Hooks.** `hooks` writes one brief per variant: the control against one single change. `hook-gate` fails a black opening and warns about late or dense text, a late voice and a silent first second. The limits of the warnings are `UNVERIFIED`.
- **Flashes.** More than three in one second fail the film (`FLASH_LIMIT`, after WCAG 2.3.1).

## From one film to many posts

New in v1.3.0. Everything here runs offline on the CPU, except posting.

```bash
reelforge clip talk.mp4 --out clips --count 3 --seconds 30 --words words.json
reelforge reframe clips/clip_01.mp4 --out vertical.mp4
reelforge beatsync music.mp3 --out beats.json --brief brief.json --brief-out brief-synced.json
reelforge covers vertical.mp4 --out covers --title "How light bends"
reelforge analytics studio.csv --variant A=VIDEO_ID --variant B=VIDEO_ID --out numbers
```

- **`clip`** scores every half second by loudness, rate of speech, keywords and shot changes, and cuts out the best parts that do not overlap. `clips_report.json` has `start_s`, `end_s`, `score`, `reason` and `out_path`. Without `--words` only sound and picture count. `--keywords` replaces the built-in list. The score ranks parts of one film; it does not know what is said.
- **`reframe`** follows one face, or what moves when no face is found. Small movements stay inside a dead zone, larger ones are followed by a moving average, and a shot change is a jump. An AAC track is copied without a change. Films from phones with a changing frame rate or a rotation flag are straightened first.
- **`beatsync`** writes `bpm`, `confidence` and the beats. With `--brief` every cut moves to the nearest beat within `--max-shift` (0.25 s), and the film keeps its length. The music has to start with the film.
- **`covers`** writes five PNG files at the size of the film. Black, blank and blurred frames are left out, and no two look alike. `--faces` prefers faces. Put `at_s` of the one you like into `cover_s` of `meta.json`.
- **`analytics`** reads CSV exports and YouTube Analytics JSON. A versus B is tested only for shares of viewers. Below 1000 views per variant the verdict is `INSUFFICIENT_SAMPLE`. A number that is not in the export stays `null`.

None of these tools predicts views.

## Cutting pauses, and going on in an editor

New in v1.4.1. Offline, on the CPU, without another package.

```bash
reelforge trim-silence talk.mp4 --out talk --words words.json
reelforge export talk/timeline.json --out for-editor --voice talk/audio.wav --words talk/words.json
reelforge export out/film/film_A.timeline.json --out for-editor
```

- **`trim-silence`** finds pauses by loudness (`--threshold-db`, `--min-silence`, `--pad`). One list of kept frames cuts the picture, the sound and `words.json`, so captions stay on the word. A word is never cut, even where it is quieter than the threshold; it only moves. `timeline.json` makes the same cuts on the untouched film, for `assemble` and `export`. It hears loudness, not speech: loud noise counts as sound, a soft voice needs a lower threshold.
- **`export`** writes `.otio` (Premiere Pro, DaVinci Resolve) and `.fcpxml` 1.10 (Final Cut Pro, DaVinci Resolve): cuts, in points, and voice-over, music and effects as separate WAV tracks, next to an `.srt`. A finished mix is refused. The tracks and words of an autopilot film are found by themselves.
- **Paths** are relative: clips are copied into the folder, which can then move, and no path of your computer is in any file. `--absolute-paths` copies nothing and writes full paths.
- **Not a lossless copy.** Text cards, caption styles, transitions, colour table, grain and the sound mix do not come along. `export_report.json` lists each of them under `lost`. No import into any of the three programs is on record yet, see [docs/TESTED.md](docs/TESTED.md).

## Studio: look at films in the browser

New in v1.5.0. A page on this machine, from the standard library, with nothing to build.

```bash
reelforge studio --root out
```

Open the address that the terminal shows. A project is a folder with a `brief.json` inside `--root`, such as the `--out` folder of `autopilot`.

- **See.** Play the film, A next to B, drafts, the report of every stage, and five cover suggestions.
- **Change.** Edit `brief.json`; it is checked before it is saved. Run the film, a draft or the covers again. One run at a time, the others wait, and each can be cancelled. There is no timeline editor.
- **It cannot publish.** For a film on HOLD it shows the command, and you type it in a terminal. When `brief.json` has changed since that film was made, the command is gone until you run the film again.
- **It sends no cloud or GPU shots, but a run is not always free.** Runs leave out `--submit`, so shots of those engines wait. What works without `--submit` does run: your voice command in `REELFORGE_TTS_COMMAND` or a source plugin. If that is a paid service, running again can cost money.
- **Who can reach it.** Only `127.0.0.1` is served, and there is no option to change that. `Host`, `Origin` and a token are checked. The token is new with every start and is part of the address: do not pass it on. After a reload of the page, open the address again. From a container it cannot be reached.

## Clean up old files

New in v1.6.0.

```bash
reelforge clean out                                    # only lists: category, size, path
reelforge clean out --days 7 --category cache --apply  # deletes; there is no way back
```

`out` is an output folder of `autopilot`, or the folder that holds several. Without `--days` only files of 30 days and more are listed.

| Category | What |
|---|---|
| `runs` | Drafts with their report; `report.json` of a run that stopped before the last stage |
| `cache` | Shots drawn by a free CPU engine, converted clips, score, mix and master. The next run makes them again |
| `temp` | Unfinished files of runs that were ended by force, never younger than a day |
| `downloads` | Stock footage and clips of source plugins in the state folder, for all your films. Only when you name it: the next run needs the network and may get other clips |

Everything else stays: `film_A.mp4` and `film_B.mp4` always, also when a gate failed them; the report of a film on HOLD, `publish_report_*.json`, `provenance.json`, `publish/`, receipts, briefs, narration, clips that you put there or that a cloud or GPU engine rendered, and any file with the name of one in a brief in that folder. A brief somewhere else is not known. Exporting an old `film_A.timeline.json` needs its clips and sound, so run the brief again first. Working folders of Blender and leftovers in the temporary folder of the system are not cleaned.

## Drafts and hardware encoders

New in v1.5.0.

```bash
reelforge autopilot brief.json --draft --out out/film
reelforge autopilot brief.json --encoder auto --out out/film
```

- **`--draft`** makes `draft_A.mp4` with a short side of 540 from the finished shots at full size, so no shot is rendered or paid for twice. No gate looks at it. It has its own `draft_report.json`, is not in `provenance.json`, and `reelforge publish` refuses it under any name.
- **`--encoder auto`** uses a hardware encoder for the last step. A draft does so by itself; the film stays with `libx264` unless you ask. The encoder first has to bring back 12 frames of colour bars at the size of the film: right count, `yuv420p`, BT.709, right colours. A pass is kept for seven days. `h264_nvenc`, `h264_qsv`, `h264_amf`, `h264_videotoolbox` and `h264_vaapi` (`REELFORGE_VAAPI_DEVICE`) are tried.
- **When the test fails or takes longer than 20 s**, when the encoder ends with an error or leaves a file that cannot be read, or when a gate fails the film, `libx264` makes it. `encoder_used` and `fallback_reason` in the report say so. A source clip that cannot be decoded is an error with any encoder. Not covered: an encoder that passes the test and then hangs in the middle of a film; cancel that run and use `--encoder libx264`. Which hardware this ran on: [docs/TESTED.md](docs/TESTED.md#tested-hardware).

## Publishing

```bash
reelforge publish --video film.mp4 --platforms youtube_shorts,tiktok,instagram_reels --meta meta.json --dry-run
reelforge publish --video film.mp4 --platforms youtube_shorts,tiktok,instagram_reels --meta meta.json --approve-publish
```

| Platform | Profile | When approved | Environment variables |
|---|---|---|---|
| `youtube_shorts` | 60 s, 9:16 | YouTube Data API v3 | `REELFORGE_YOUTUBE_TOKEN`, or `YOUTUBE_REFRESH_TOKEN` with `YOUTUBE_CLIENT_ID` and `YOUTUBE_CLIENT_SECRET` |
| `tiktok` | 600 s, 9:16 | Content Posting API v2, inbox draft or direct post | `REELFORGE_TIKTOK_TOKEN` |
| `instagram_reels` | 3 to 90 s, 9:16 | Instagram Graph API, always public | `REELFORGE_INSTAGRAM_TOKEN`, `REELFORGE_INSTAGRAM_USER_ID` |
| `x_video` | 140 s, 9:16 | X API v2, always public | `REELFORGE_X_TOKEN` |
| `bilibili` | 600 s, 9:16 | Package for upload by hand | none |
| `xiaohongshu_douyin` | 300 s, 9:16 | Package for upload by hand | none |

Fields of `meta.json`:

| Field | Default | Meaning |
|---|---|---|
| `title`, `description`, `tags` | title is required | Text of the post; tags become hashtags |
| `language`, `localizations` | `en` | Other languages; YouTube receives them, every `post.md` lists them |
| `overrides` | none | Other text for one platform |
| `chapters` | none | Time stamps, `at_s` and `text` |
| `cover_s` | 0 | Cover frame in seconds |
| `privacy` | `private` | `private`, `unlisted` or `public`. Instagram and X need `public` |
| `mode` | `draft` | TikTok only: `draft` or `direct` |
| `made_with_ai`, `made_for_kids`, `paid_partnership`, `own_brand` | true, then false | Disclosures. Set them to what is true for your film |

- Nothing is sent without `--approve-publish`, a token, passed checks and cleared rights. Without a token you still get the package. A film that did not come from `autopilot` has no `provenance.json`; sending it needs `--confirm-rights`, your word that you may publish everything in it.
- You obtain the OAuth token yourself, from your own app on each platform. YouTube access tokens are renewed from a refresh token. The other platforms have no automatic renewal here; `reelforge doctor` says so. ReelForge does not log in, stores no token, and has no way around a login or CAPTCHA.
- `published` means that the platform confirmed it. TikTok processes a film after the upload: ReelForge asks for up to five minutes and then reports `processing` with exit code 2. Run the same command again to ask; the film is not sent twice.
- Platforms may limit new apps: TikTok allows only private posts before its audit, and Google may lock uploads of unverified projects to private.
- Receipts in `~/.reelforge/receipts.json` stop a second post from any folder, also of a new encode of the same brief and variant, and when two runs start at once. `--force-republish` goes past them. Name your accounts in `REELFORGE_YOUTUBE_ACCOUNT`, `REELFORGE_TIKTOK_ACCOUNT` or `REELFORGE_X_ACCOUNT` if you use more than one. Status `unknown` means the connection broke after the last request: check the account first.
- **The four API flows are tested against fake servers built from the official documents. They have not been used with a live account yet.** Start with a private or draft post.

### Postiz

`postiz` hands the film to a [Postiz](https://github.com/gitroomhq/postiz-app) server, your own or the cloud, which posts to more than 20 networks. Set `POSTIZ_API_URL` (`https://api.postiz.com/public/v1`, or `https://YOUR-HOST/api/public/v1`) and `POSTIZ_API_KEY`, and name the channels in `meta.json`:

```json
"mode": "direct", "privacy": "public",
"postiz": {"channels": [{"id": "CHANNEL_ID", "type": "youtube"}, {"id": "CHANNEL_ID", "type": "linkedin"}], "schedule_at": "2027-01-15T18:00:00+08:00"}
```

```bash
reelforge publish --video film.mp4 --platforms postiz --meta meta.json --approve-publish
```

`"mode": "draft"` leaves a draft in Postiz. `direct` schedules, or posts at once without `schedule_at`. The status is `processing` until Postiz reports the post; run the same command again to ask. It is not part of `--platforms all`, and a film sent directly to an account is not recognised when Postiz sends it to the same account. Tested with a fake server only.

## AI agents over MCP

`reelforge mcp` lets Claude Desktop, Cursor, T3 Code and other MCP clients prepare and check a film. **There is no tool that publishes.** An agent stops at the finished package; a person watches the film and sends it from a terminal.

```bash
reelforge mcp --root /path/to/your/films
```

| Tool | What it does |
|---|---|
| `reelforge_doctor` | Checks the installation, FFmpeg and plugins |
| `reelforge_plan_brief` | Checks a `brief.json`, or starts one with `template`. Renders nothing; the result is HOLD or FAIL |
| `reelforge_assemble` | Joins the clips of a timeline, or makes the offline demo |
| `reelforge_audit_qa` | Frozen background, contrast of three layers, length of sound and picture, structure |
| `reelforge_export_subtitles` | `.srt` and `.ass` from a `words.json` |
| `reelforge_prepare_publish_pack` | Upload package and rights audit, always a dry run |
| `reelforge_produce_bible` | Generate a 5-piece Production Bible + custom `--viral-corpus` audit + `brief.json` (always HOLD) |
| `reelforge_anti_slop` | Run the 5-dimension pure-CPU anti-AI-slop aesthetic hard gate |

The client starts the server itself. Claude Desktop reads this from `claude_desktop_config.json`, Cursor from `.cursor/mcp.json`:

```json
{"mcpServers": {"reelforge": {"command": "reelforge", "args": ["mcp", "--root", "/path/to/your/films"]}}}
```

In T3 Code add an MCP server named `reelforge` with the command `reelforge` and the arguments `mcp`, `--root` and your folder. If the client does not find `reelforge`, give the full path of the program; from the container use `docker` with the arguments of the last example below.

- **One folder.** Every path has to lie inside `--root`, also the paths inside a timeline or brief, after links are followed. Anything else gets error `-32010`, `PATH_OUTSIDE_ROOT`. Results go to a new or empty folder, so nothing is overwritten.
- **Errors.** `-32700`, `-32600`, `-32601` and `-32602` as in JSON-RPC. A tool that could not do its work answers with `isError` and `TOOL_FAILED`.
- **Limits.** Protocol revisions 2024-11-05 to 2025-11-25, which open with `initialize`, and since v1.6.0 also 2026-07-28, which has no handshake: each request names its version. Checked against the official schema, not yet with a client of that revision. Calls run one after the other, and a long film takes minutes. Rendering a brief stays in the terminal. The rule covers these tools only: an agent that may also run shell commands can reach the command line.

## Docker and Colab

[Open the notebook in Colab](https://colab.research.google.com/github/always7895/reelforge/blob/main/notebooks/reelforge_colab.ipynb): it installs ReelForge from GitHub, runs `doctor` and the demo, and shows the film. No GPU, key or Drive.

The image is CPU only and holds Python, FFmpeg and this package. No browser, so no `threejs`; no speech engine.

```bash
docker build -t reelforge .
docker run --rm reelforge doctor
docker run --rm -v "$PWD:/work" --user "$(id -u):$(id -g)" reelforge autopilot --demo --out out/demo
docker run --rm -i -v "$PWD:/work" --user "$(id -u):$(id -g)" reelforge mcp --root /work
```

For Chinese, Japanese or Korean text put a font into the mounted folder and add `-e REELFORGE_FONT=/work/your-font.ttc`.

**Little memory.** `autopilot`, `assemble` and `doctor` take `--memory-profile auto`, `standard` or `low`. `auto` looks at the physical memory and at the cgroup v2 limit of the container and takes `low` at 6 GiB or less. `low` makes films and gates one after the other, gives FFmpeg two threads and a short lookahead, and runs speech recognition in a process that ends. The film keeps its size, 1080x1920 by default; it only takes longer.

```bash
docker run --rm --memory=3g --memory-swap=3g -v "$PWD:/work" --user "$(id -u):$(id -g)" reelforge autopilot brief.json --ab --out out/film
```

## Backends

| Backend | Runs | Local GPU | `submit()` | You provide |
|---|---|---|---|---|
| `flow` | cloud | no | Checks spacing, mutex, frame hashes and credits, then sends once through your `FlowTransport` | A `FlowTransport`; Flow has no public API |
| `colab` | cloud | no | Writes a filled-in `.ipynb`; upload to Drive, Run all | A Google account |
| `fal_video` | cloud | no | Asks for the price, writes the request to a ledger, sends it once, fetches the clip | `FAL_KEY` and a budget, `--max-usd` |
| `swarmui` | cloud or local | depends | Opens a SwarmUI session and calls `/API/GenerateText2Image` or `/API/GenerateVideo` via `net_guard` | `REELFORGE_SWARMUI_URL` |
| `http_job` | cloud | no | Generic async Submit+Poll for Modal / Replicate / fal / RunPod with mandatory `--max-usd` lock (default `0.0`) | `REELFORGE_HTTP_JOB_SUBMIT_URL`, `--max-usd` |
| `comfy_remote` | cloud or own server | no | Uploads frames, runs the workflow, downloads PNG frames, encodes | An https endpoint |
| `comfy_local` | this machine | yes | Same, and refuses to queue behind other people's jobs | A running ComfyUI with models |
| `custom` | cloud or this machine | depends | Asks the server for missing nodes, then runs any workflow you exported from ComfyUI | A ComfyUI and an API export |
| `diffusers_local` | this machine | recommended; `offload: cpu` works without one but is very slow | Runs Wan 2.1, LTX-Video, HunyuanVideo or CogVideoX in its own process | torch, diffusers |
| `blender_local` | this machine | optional, CPU by default | Same scene script as the Colab notebook; resumes after an interruption | Blender |
| `threejs` | local CPU | no | Deterministic Three.js / GLSL, loads GLB | Chromium |
| `procedural` | local CPU | no | Nebula, caustics, ribbons and point networks in NumPy | nothing more |
| `manim` | local CPU | no | Bars, line, steps and formula animation with an exact frame count | manim; formulas also need LaTeX |
| Remotion template | local CPU | no | React project on the same shaders | Node.js; license in [NOTICE.md](NOTICE.md) |
| `local_llm_router` | this machine | optional | Script drafts and copy pre-checks on llama.cpp, Ollama or vLLM | A running server |

```bash
reelforge backends                            # what is ready here
reelforge plan blender_local examples/job_scene3d.json
reelforge copy commercial_brand --text "copy to check"
reelforge structure --matrix examples/hook_axes.json
```

- `plan` is offline and free, and reports every problem at once. Only `submit` renders or spends credits.
- 3D jobs move between `colab` and `blender_local`, and Wan or FLUX jobs between `colab`, `comfy_remote` and `comfy_local`, with the same job JSON.
- `params.engine` selects the ComfyUI video engine: `wan` (default), `ltx`, or `cogvideox` (needs `ComfyUI-CogVideoXWrapper`). `params.files` sets other model file names.
- `custom` runs any ComfyUI workflow. `params.workflow` names the file from "Export (API)", `params.bind` says which inputs receive `prompt`, `seed`, `width`, `height`, `frames`, `image` and so on, as `"<node id>.inputs.<field>"`. Wrong nodes, fields and types are found by `plan`; missing node types are found with `/object_info` before anything is sent. A changed workflow or binding renders again. `params.rights` with `"nc_restricted": true` blocks a commercial film. Fields and two sample workflows: [examples/comfy_workflows](examples/comfy_workflows/README.md).
- New in v1.6.0: `comfy_remote`, `comfy_local` and `custom` note each run in `clips/<shot>.comfy.json` before it is sent. After a timeout or a crash the next run fetches that result instead of sending the shot again. When nobody can tell whether it arrived, the run stops, and `--force-resend SHOT` sends it again. Tested with a fake server only.
- `fal_video` is described [below](#falai-text-to-video).
- Rule presets: `general_creative`, `commercial_brand`, `short_drama`, `documentary`, `tech_explainer`, in `reelforge/qa/rules/presets/`. Copy one to start your own.
- Flow defaults (`FlowPolicy`, adjustable) were observed on one account and are not a vendor promise.
- Autopilot asks each engine for a length and frame rate it can deliver, from `reelforge/backends/registry.py`, and converts the result.
- Extras: `ffmpeg`, `render`, `manim`, `diffusers`, for example `reelforge[render,manim]` in the command above. To work on ReelForge itself, clone it and run `pip install -e ".[dev,render,ffmpeg]"`.

### fal.ai, text to video

New in v1.5.0, text to video only. **It costs dollars, and it was never used with a real account yet**, see [docs/TESTED.md](docs/TESTED.md).

```json
{"picture": "Waves break on rocks", "cause": "Wind drives the swell", "seconds": 4, "kind": "video", "engine": "fal_video",
 "params": {"model": "fal-ai/wan-25-preview/text-to-video", "input": {"duration": "5", "aspect_ratio": "9:16", "resolution": "720p"}}}
```

```bash
reelforge autopilot brief.json --out out/film --submit --max-usd 3
```

`model` is a text-to-video endpoint of fal.ai, `input` what its page lists besides the prompt. A model without a `duration` needs `"seconds"`, the length of its clip. `engine: "auto"` never chooses it. The licence of the clip depends on the model: declare it in `assets`.

- **No second request for the same shot unless you ask for it.** Every request is written to `fal_ledger.json` in the state folder before it is sent. When a run breaks off, the next one fetches the clip of the request on record. When nobody can tell whether a request arrived, the run stops; look at your fal.ai dashboard, then use `--force-resend SHOT` to send, and maybe pay, again. This holds for one state folder: another machine, a deleted ledger, or a changed prompt, model or input is a new request.
- **A gate before sending, not a limit on your invoice.** `--max-usd` is for one brief `id` and adds up over all runs and folders, requests with an unknown end included. The price comes from the estimate of fal.ai at your account's prices. Only `complete` and `exact` passes by itself. For anything else you state what one clip may cost with `--accept-usd`, more than 0, and that amount is counted.
- **Where data goes.** The key goes to `queue.fal.run` and `api.fal.ai` only, the prompt with it. Clips come from `fal.media`, without the key and without redirects.

## Plugins

A package can add engines, voices, platforms, clip sources and export formats with entry points in its `pyproject.toml`. Nothing has to be registered by hand.

```toml
[project.entry-points."reelforge.backends"]
my-engine = "my_package:ENGINE"      # Backend("", MyBackend, "cloud", "MY_KEY") from reelforge.backends.registry
[project.entry-points."reelforge.tts"]
my-voice = "my_package:MyVoice"      # a TTSProvider class
[project.entry-points."reelforge.publishers"]
my-platform = "my_package:MyPlatform"  # a SocialPublisher class
[project.entry-points."reelforge.sources"]
my-clips = "my_package:MyClips"      # a MediaSource class, for shots with "fetch"
[project.entry-points."reelforge.exporters"]
my-format = "my_package:MyFormat"    # an Exporter class, for reelforge export --to my-format
```

The name has to equal the `name` of the class. A plugin never replaces something that exists: a name that is taken, or used by two packages, is left out. `reelforge doctor` lists every plugin with its package and the reason when it is not used. `--platforms all` includes platforms of plugins. Plugins run with your rights, so install only what you trust.

**A source plugin never clears a clip.** If it says that commercial use is allowed, ReelForge records `unknown`, and a commercial film stops with `RIGHTS_BLOCKED` until you declare the clip in `assets` yourself. `forbidden` is never lifted. Interfaces, and the rules for `yt-dlp` and CapCut plugins: [docs/PLUGINS.md](docs/PLUGINS.md).

## Compared with other projects

These projects are strong at what they were built for, and ReelForge runs several of them. Full table and sources: [docs/COMPARISON.md](docs/COMPARISON.md).

| Project | Best at | Pick ReelForge when you also need |
|---|---|---|
| ComfyUI | Widest choice of models, visual node graphs | One plan over cloud, local and code engines, and gates on the finished film |
| Remotion | Video as React components, precise layout | Generated footage in the same film, measured contrast and sound |
| MoneyPrinterTurbo | Topic to narrated stock-footage short, simple web UI, own posting option | Rights on record, your own shots and 3D, hard gates, an approval step |
| ShortGPT | Scripted shorts and dubbing with voices | The same, and frame-exact assembly |
| Manim | Mathematical animation | Manim scenes as shots of a larger film |
| Three.js | Real-time 3D in the browser | Deterministic frames, sound and packaging |

ReelForge has no graphical editor (`reelforge studio` is a viewer), no speech model in the package and a much smaller community.

## v3.2.0: Multi-Style Production, Pure-CPU `canvas2d`, 2-Stage T2I->I2V & Style-Aware QA

![Seven core ReelForge StylePacks rendered deterministically on CPU with honest render_fidelity tiers](docs/assets/styles_showcase.png)

```bash
reelforge styles
reelforge autopilot --demo --style stick_whiteboard --out out/stick_demo
reelforge ideate "How batteries age" --style blockbuster --aspect 16:9 --out out/plan
```

- **7+ Honest-Tier StylePacks (`reelforge/styles.py`)**: Built-in styles for `blockbuster` (2.39:1 `teal_orange`), `commercial_ad` (`commercial_clean`), `motion_2d`, `cgi_3d` (Three.js/Blender with `canvas2d` fallback), `anime_cel` (`cel_vivid`, on-twos), `stick_whiteboard`, `fresh_pastel` (`pastel_airy`), and `storybook_25d` plus 4 track aliases. Every style declares its honest `render_fidelity` (`native_cpu`, `asset_driven_cpu`, or `animatic_preview`); all view forecasts stay `UNVERIFIED`.
- **Pure-CPU Deterministic `canvas2d` Engine**: Zero-GPU, zero-browser rendering for `stick_figure` (6 poses, 8 Hz line boil, whiteboard/grid/chalkboard), `manga_motion` (panel wipe-in, flash-safe speedlines, speech bubbles, cadence 1/2/3), `ken_burns_25d` (push/pull/pan/parallax/specular sweep), and `flat_infographic` (incl. 2.39:1 storyboard animatics).
- **2-Stage T2I->I2V, Reference Images & Multi-Aspect**: `BriefShot.keyframe_engine` batches keyframe T2I jobs first via DAG, locks real PNG SHA-256 hashes before I2V, and coordinates VRAM; `comfy_custom` adds content-addressed `ref_image`/`style_image` binding; `Brief.products` & `Character.look` enforce visual consistency; `safe_area_for_aspect()` and publishers support 9:16, 16:9, and 1:1.
- **Multi-Speaker Same-Shot Dialogue & Foley/BGM Mixing**: `Segment.speaker` + `pack_shot_segments()` pack multiple speakers inside one shot without cutting words; 5 calibrated offline micro-SFX (`chalk_write`, `camera_shutter`, `anime_impact`, `cinematic_riser`, `ui_pop`), 5 `audio_master.score()` moods, `ShotFoley` ceiling-clamped mixing, and `prepare_bed()` 40 ms loop crossfade + fade-out.
- **5 Zero-Loophole Style-Aware QA Upgrades & Typography Polarity**: 5 new built-in LUTs, deterministic `2.39:1`/`1.85:1` letterbox + active-window QA cropping, bounded `+-12%` cross-cut matching, 6 typography presets with dark-ink karaoke polarity validation, safe-area `BrandOverlay`, cadence-aware `duplicate_frames`/`hook()`, `camera="2d_plate"` (downgrading `frozen_background` only), sparse-canvas active-stroke motion (still failing dead video + moving karaoke), and low-saturation 4x4 luma + Sobel edge rhythm clustering. Remake the showcase with `python tools/render_styles_demo.py`.

## v3.0.0: Dynamic VRAM, Open-Source Auto-Editor, Studio SDK & Harness Setup

```bash
reelforge init --out ~/.reelforge/profile.json
reelforge harness setup --root ./out --targets claude,codex,cursor,antigravity,pi
reelforge trim-silence talk.mp4 --out talk --threshold-db auto
reelforge reframe talk/film.mp4 --out vertical.mp4 --layout auto
reelforge broll talk/timeline.json --broll-dir broll/ --out talk/timeline_broll.json
```

```python
from reelforge import Studio

studio = Studio.auto("out")
report = studio.autocut("talk.mp4", count=3, seconds=30, vertical=True, layout="auto")
```

- **Dynamic Local VRAM Handoff (`reelforge/vram.py`)**: On single-GPU workstations, ReelForge automatically unloads idle ComfyUI models via `POST /free` and confirms VRAM release via `nvidia-smi` before switching to a local GPU LLM, Diffusers, or Blender, while strictly honoring `--no-local-gpu` / `REELFORGE_DISABLE_LOCAL_GPU=1` and `CUDA_VISIBLE_DEVICES`. Active ComfyUI queues are never interrupted.
- **Five Curated Open-Source Auto-Editing Upgrades (100% offline CPU)**:
  - **Bundled MIT YuNet ONNX + Active-Speaker Reframe**: Works on OpenCV 4 & 5 without external downloads; uses analytic critically-damped 2nd-order spring smoothing, mouth-ROI active-speaker tracking, and shot-level 2-speaker split (`--layout single|auto|split`).
  - **Speech-Band Adaptive Silence Trimmer**: Per-channel 300-3400 Hz FFT bimodal noise-floor estimation clamped to `[-50, -28] dBFS` with asymmetric 80/120 ms padding and optional local Silero-VAD ONNX (`--vad silero`).
  - **3-Tier Word-Safe Highlight Clipper**: Never splits a word; optionally invokes a local LLM (`clip --llm`) as an independent Stage-2 scorer.
  - **Streaming HSV+Luma Scene Cuts & Peak-to-Beat Alignment**: Rejects single-frame camera flashes under a <50 MB streaming footprint, detects bar downbeats and energy drops, and aligns in-cut motion peaks to beats (`align_peaks_to_beats`) without breaking transition handles or creating same-source overlap.
  - **0-Frame Lip-Sync Timeline B-Roll (`reelforge broll`)**: Covers long talking segments while keeping `Timeline.audio` untouched and offsetting `resumed_trim` by the exact inserted frame count.
- **Cross-Hardware `init`, Safe `harness setup`, 3-Line `Studio` SDK & Upgraded Studio Web UI**: Auto-detects CPU-only, Apple Silicon, single-GPU, or cloud-only setups; configures MCP + skills safely (dry-run default, mandatory sandbox `--root`, `0o600` backups, JSONC/TOML 1.0 safe); and adds `/api/vram`, `/api/autocut`, and `/api/workflows` to `reelforge studio`.

## v2.2.0: Ecosystem Backends, ScreenComposer, Studio Reroll & Localization

- **Ecosystem cloud & distributed backends**: `swarmui` (`SwarmUIBackend`, via `net_guard`, respecting `REELFORGE_DISABLE_LOCAL_GPU=1` on local URLs while keeping remote HTTPS available) and `http_job` (`HttpJobBackend`, generic async Submit+Poll for Modal/Replicate/fal/RunPod with mandatory `--max-usd` budget lock defaulting to `0.0`, `dry_run` estimate reports, and strict token masking).
- **Tella-style audio-preserving ScreenComposer**: `reelforge screen` streams local screen recordings on CPU into 16:9 or 9:16 studio canvases with soft gradient/blur backdrops, rounded windows + drop shadow, cubic ease-in-out boundary-clamped cursor zoom (`zoom_events`), safe-zone webcam PiP, and WCAG >= 4.5 `CardLayer` step cards, preserving original audio at `-14 LUFS` (with optional BGM sidechain ducking).
- **Safe community plugin bridge templates**: `examples/plugins/` provides zero-secret Flow, Colab, Blender CLI, and ComfyUI templates documented in [docs/PLUGINS.md](docs/PLUGINS.md).
- **Interactive Studio single-shot reroll & 12-gate benchmark**: Local-only `POST /api/reroll-shot` (updates/reruns one target shot with atomic backup while keeping sibling shots untouched and `HOLD` enforced) and `GET/POST /api/benchmark` (live 12-gate diagnostics with `forecast.status == "UNVERIFIED"`), in vanilla HTML/JS with zero CDN dependencies.
- **Isochronous localization & lip-activity sync gate**: `reelforge localize` plans multilingual dubbing & SRT/ASS subtitles with `atempo` clamped to `[0.85, 1.25]` and `DURATION_OVERFLOW_WARN` trim advice; `reelforge lip-sync` runs pure-CPU mouth-ROI vs speech-RMS cross-correlation (`LIP_SYNC_LAG` > 180 ms, `LIP_ACTIVITY_MISMATCH`) with graceful `SKIPPED_NO_FACE` / `SKIPPED_NO_DETECTOR` fallback.

## v2.1.0: Long-form 16:9, streaming QA, 4-role ideation & honest benchmarks

- **Long-form 16:9 & YouTube chapters**: `reelforge longform assemble` renders 16:9 (1080p/4K) timelines with `chapters.txt` and defaults to `youtube_longform` (`in_all = False`, up to 12 hours). `reelforge longform repurpose` strictly runs `clip` first and then `reframe` on each short clip to avoid multi-GB intermediate files.
- **3 GB low-memory streaming & speed**: `grade.grain()` uses a cached 512x512 zero-mean high-pass tile (< 4 ms at 4K), `CardLayer._band()` uses zero-copy `broadcast_to`, `assemble()` solves all cards in a single timeline streaming pass, and QA gates (`vqa_gate`, `flash_gate`, `structure_gate`, `visual_rhythm_gate`) stream in bounded 1024-frame sliding chunks (< 80 MB peak RAM) with chunked 30 s windowed audio comparison.
- **5 new frame-conserving transitions & honest edit helpers**: `dip_dark`, `slide_cover`, `luma_wipe`, `match_zoom`, and `glitch_cut` (single-peak smooth envelope, hard-locked delta-luma < 0.08), plus `smart_edit.snap_cuts_to_beats` and edge-only `trim_dead_edges` (never touches `camera="locked"` or mid-voiceover frames).
- **Security & hardware isolation**: unified `net_guard` blocks cloud metadata (`169.254.169.254`), non-global IPs, and DNS rebinding across HTTP clients; `REELFORGE_DISABLE_LOCAL_GPU=1` / `--no-local-gpu` skips all `local_gpu` backends (`reelforge route --no-local-gpu` and `reelforge doctor` report lock status).
- **4-role ideation & honest benchmarks**: `reelforge ideate` (Director, Hook Strategist, Screenwriter, Shot Producer) produces validated `brief.json` (2 A/B hooks), 3+ axis `hook_axes.json`, and multi-engine prompt packs across 6 tracks (`short` 9:16 and `long` 16:9). `reelforge analyze-ref` reads local media only (`-protocol_whitelist file,pipe`, zero crawling or copying) to emit numeric structure blueprints; `reelforge benchmark` runs 12 explainable gates including `FACE_CARD_OCCLUSION` (IoU > 0.05) and opening greeting checks (`forecast.status` is always `UNVERIFIED`); `reelforge calibrate` fits channel targets via pure NumPy only when `n >= 20` posts with `>= 1000` views each are provided.
- **MCP stays at 6 read/prepare tools**: `reelforge mcp` remains strictly 6 approval-safe tools that cannot publish.

## Environment variables

All optional: `REELFORGE_FFMPEG`, `REELFORGE_FFPROBE`, `REELFORGE_CHROMIUM`, `REELFORGE_FONT`, `REELFORGE_COMFY_URL`, `REELFORGE_COMFY_TOKEN`, `REELFORGE_COMFY_LOCAL_URL`, `REELFORGE_AUTO_FREE_COMFY`, `REELFORGE_FREE_VRAM_ON_EXIT`, `REELFORGE_SILERO_ONNX`, `REELFORGE_SWARMUI_URL`, `REELFORGE_SWARMUI_TOKEN`, `REELFORGE_HTTP_JOB_SUBMIT_URL`, `REELFORGE_HTTP_JOB_STATUS_URL`, `REELFORGE_HTTP_JOB_API_KEY`, `REELFORGE_HTTP_JOB_API_KEY_ENV`, `REELFORGE_DISABLE_LOCAL_GPU`, `REELFORGE_BLENDER`, `REELFORGE_DIFFUSERS_PYTHON`, `REELFORGE_MANIM_PYTHON`, `REELFORGE_LLM_ROUTES`, `REELFORGE_LLM_BASE_URL`, `REELFORGE_LLM_MODEL`, `REELFORGE_LLM_API_KEY`, `PEXELS_API_KEY`, `PIXABAY_API_KEY`, `REELFORGE_TTS_COMMAND`, `REELFORGE_KOKORO_PYTHON`, `POSTIZ_API_URL`, `POSTIZ_API_KEY`, `FAL_KEY`, `REELFORGE_VAAPI_DEVICE`, `REELFORGE_STATE_DIR` (receipts, the fal.ai ledger, encoder tests and stock footage), and the publishing variables above. Legacy `FRAMECRAFT_*` names remain accepted as fallback. `reelforge doctor` shows which are set, never their values.

FFmpeg that hangs is ended after `REELFORGE_STALL_S` seconds without a frame (120) or `REELFORGE_TIMEOUT_S` for one whole command (900). Raise them on a slow machine.

## Tests and safety

```bash
pytest
ruff check .
python tools/privacy_scan.py        # files, names, git history, archives in dist
python tools/wheel_smoke.py         # wheel in a clean environment: doctor and demo
```

- Tests check the interface to outside tools and platforms with fake servers and programs. They download no model, spend no credits and post nothing.
- Remote endpoints must use https, redirects are not followed, and tokens come from environment variables only.
- No rule match does not mean legal approval, and a passed gate does not mean the film is good. Review before publishing.
- Put your own client or project names in the git-ignored `.privacy_terms.local`.

## Limits

- The frozen background check cannot tell a still picture from a real locked-off camera; you say so with `"camera": "locked"`. It does not judge plain, untextured borders.
- Without a CJK font Latin text uses the small font built into Pillow, which has no accented letters. Chinese, Japanese and Korean text needs a font, for example Noto Sans CJK.
- Contrast is measured once a card has settled, not during its entry motion.
- Three.js loads self-contained GLB files only: no Draco, KTX2 or model animation.
- Cut detection misses dissolves; provide a timeline.
- The scheduler is a heuristic and may not find the shortest plan.
- Identical pixels for the same spec and frame hold on one machine. Another font or Chromium version can change them.

## License

MIT. Third-party terms are in [NOTICE.md](NOTICE.md). Changes: [CHANGELOG.md](CHANGELOG.md).

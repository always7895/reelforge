import base64
import gc
import json
import os
import re
import sys
import wave
import zlib
from pathlib import Path

import numpy as np

RATE, WIDTH, LAYERS, MEL, HOP = (22050, 1024, 14, 80, 256)
END = 4096
TOP_K, GUIDANCE, STEPS = (25, 0.7, 10)
LONGEST, GAP_S, TRIES, PIECES, DIGITS = (40, 0.12, 3, re.compile("'s|'t|'re|'ve|'m|'ll|'d| ?[^\\W\\d_]+| ?\\d+| ?(?:[^\\s\\w]|_)+|\\s+(?!\\S)|\\s+"), '零一二三四五六七八九')
def integer(n: int) -> str:
    if n == 0:
        return DIGITS[0]
    out = ''
    for unit, name in ((10 ** 12, '兆'), (10 ** 8, '億'), (10 ** 4, '萬')):
        if n >= unit:
            out += integer(n // unit) + name
            n %= unit
            if 0 < n < unit // 10:
                out += DIGITS[0]
    for unit, name in ((1000, '千'), (100, '百'), (10, '十'), (1, '')):
        if n >= unit:
            out += DIGITS[n // unit] + name
            n %= unit
            if 0 < n < unit // 10:
                out += DIGITS[0]
    return out[1:] if re.match('一十', out) else out
def readable(text: str) -> str:
    if not re.search('[一-鿿]', text):
        return text
    def one(s):
        return ''.join(DIGITS[int(c)] for c in s)
    def number(m: re.Match) -> str:
        whole, part, percent = (m[1].replace(',', ''), m[2], m[3])
        return ((digits := (len(whole) > 12 or (len(whole) > 1 and whole[0] == '0') or (not part and len(whole) == 4 and (text[m.end():m.end() + 1] == '年')))), (said := (one(
          whole) if digits else integer(int(whole)))), ('百分之' if percent else '') + said + ('點' + one(part) if part else ''))[-1]
    return re.sub('(?<![\\d.])(\\d{1,3}(?:,\\d{3})+|\\d+)(?:\\.(\\d+))?([%％])?', number, text)
def parts(text: str) -> list[str]:
    out = []
    for sentence in re.findall('[^。！？!?；;\\n]+[。！？!?；;\\n]*', re.sub('(?<=[A-Za-z])\\. ', '.\n', text)):
        piece = ''
        for clause in re.findall('[^，、,：:]+[，、,：:]*', sentence.strip()):
            if piece and size(piece + clause) > LONGEST:
                _ = (out.append(piece), (piece := ''))
            piece += clause
        out.append(piece)
    return [p.strip() for p in out if re.search('\\w', p)]
def size(text: str) -> float:
    return sum(1 if ord(c) > 11904 else 0.3 for c in text)
class Tokenizer:
    def __init__(self, folder: Path):
        self.ranks = {}
        for line in (folder / 'multilingual.tiktoken').read_text(encoding='ascii').splitlines():
            if line:
                raw, rank = line.split()
                self.ranks[base64.b64decode(raw.rstrip('=') + '=' * (-len(raw.rstrip('=')) % 4))] = int(rank)
    def encode(self, text: str) -> list[int]:
        out = []
        for piece in PIECES.findall(text):
            b = [bytes([c]) for c in piece.encode()]
            while len(b) > 1:
                rank, at = min((self.ranks.get(b[i] + b[i + 1], 1 << 30), i) for i in range(len(b) - 1))
                if rank == 1 << 30:
                    break
                b[at:at + 2] = [b[at] + b[at + 1]]
            out += [self.ranks[x] for x in b]
        return out
def _detect_low_memory() -> bool:
    prof = os.environ.get('REELFORGE_MEMORY_PROFILE', '').strip().lower()
    if prof == 'low':
        return True
    if prof == 'standard':
        return False
    limit = 1 << 60
    try:
        raw = Path('/sys/fs/cgroup/memory.max').read_text(encoding='ascii').strip()
        if raw.isdigit():
            limit = min(limit, int(raw))
    except OSError:
        pass
    try:
        if hasattr(os, 'sysconf'):
            _ = ((pages := os.sysconf('SC_PHYS_PAGES')), (page_sz := os.sysconf('SC_PAGE_SIZE')))
            if pages > 0 and page_sz > 0:
                limit = min(limit, int(pages) * int(page_sz))
    except (OSError, ValueError):
        pass
    if limit == 1 << 60 and sys.platform == 'win32':
        try:
            import ctypes
            class _Mem(ctypes.Structure):
                _fields_ = [('len', ctypes.c_ulong), ('load', ctypes.c_ulong), ('phys', ctypes.c_ulonglong), *[(f'u{i}', ctypes.c_ulonglong) for i in range(6)]]
            m = _Mem(len=ctypes.sizeof(_Mem))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) and m.phys > 0:
                limit = min(limit, int(m.phys))
        except Exception:
            pass
    return limit <= 6 * 1024 ** 3
class Breezy:
    def __init__(self, folder: Path, *, low_memory: bool | None=None):
        import onnxruntime as ort
        _ = (ort.set_default_logger_severity(3), (options := ort.SessionOptions()), setattr(options, 'log_severity_level', 3), setattr(options, 'intra_op_num_threads', min(4,
          os.cpu_count() or 1)), options.add_session_config_entry('session.intra_op.allow_spinning', '0'), setattr(self, '_ort', ort), setattr(self, '_options', options))
        if low_memory is None:
            low_memory = _detect_low_memory()
        _ = (setattr(self, 'low_memory', bool(low_memory)), setattr(self, 'value', ort.OrtValue.ortvalue_from_numpy))
        self.folder, self.tokenizer = (folder, Tokenizer(folder / 'tokenizer'))
        _ = (setattr(self, 'speech', np.memmap(folder / 'speech_embedding.f16', dtype='<f2', mode='r').reshape(-1, WIDTH)), setattr(self, 'marks', np.fromfile(
          folder / 'sos_task.f32', '<f4').reshape(2, WIDTH)), setattr(self, 'names', [f'{kind}_{i}' for i in range(LAYERS) for kind in ('past_key', 'past_value')]))
        self.voices: dict[str, dict] = {}
        self.text = self.lm = self.encoder = self.estimator = self.vocoder = None
        if not self.low_memory:
            self.text, self.lm, self.encoder, self.estimator, self.vocoder = map(self._session, ('text_encoder', 'llm_step', 'flow_encoder', 'flow_estimator', 'hift'))
    def _session(self, name: str):
        return self._ort.InferenceSession(str(self.folder / f'{name}.onnx'), self._options, providers=['CPUExecutionProvider'])
    def _release_sessions(self) -> None:
        self.text = self.lm = self.encoder = self.estimator = self.vocoder = None
        gc.collect()
    def voice(self, name: str) -> dict:
        if name not in self.voices:
            own = Path(__file__).with_name('voices') / f'{name}.npz'
            if own.is_file():
                with np.load(own, allow_pickle=False) as f:
                    v = {k: f[k].tolist() if f[k].dtype.kind == 'i' else f[k].astype(np.float32) for k in f.files}
            else:
                _ = ((v := json.loads((self.folder / 'voices' / f'{name}.json').read_text(encoding='utf-8'))), v.__setitem__('feat', np.fromfile(
                self.folder / 'voices' / f'{name}.feat.f16', '<f2').reshape(MEL, -1).astype(np.float32)))
            _ = (v.__setitem__('prompt_frames', v['feat'].shape[1]), self.voices.__setitem__(name, v))
        return self.voices[name]
    def tokens(self, text: str, v: dict, rng) -> list[int] | None:
        target = self.tokenizer.encode(text)
        ids = [*v['prompt_text'], *target]
        _ = ((emb := self.text.run(['text_emb'], {'text': np.array([ids], np.int64)})[0].reshape(-1, WIDTH)), (x := np.concatenate([self.marks[:1], np.array(v['llm_spk'],
          np.float32)[None], emb, self.marks[1:], self.speech[v['prompt_speech_token']]])))
        (x, past, out), wanted = ((x.astype(np.float16)[None], [self.value(np.zeros((1, 16, 0, 64), np.float16))] * len(self.names), []), ['logp', *(n.replace('past', 'present')
          for n in self.names)])
        for i in range(len(target) * 30):
            logp, *past = self.lm.run_with_ort_values(wanted, {'xs': self.value(x), **dict(zip(self.names, past))})
            logp = logp.numpy().reshape(-1).astype(np.float64)
            if i < len(target) * 3:
                logp[END] = -np.inf
            _ = ((best := np.argpartition(logp, -TOP_K)[-TOP_K:]), (p := np.exp(logp[best] - logp[best].max())), (token := int(rng.choice(best, p=p / p.sum()))))
            if token == END:
                return out
            _ = (out.append(token), (x := self.speech[token][None, None]))
        return None
    def mel(self, tokens: list[int], v: dict, rng) -> np.ndarray:
        _ = ((start := v['prompt_frames']), (total := (start + len(tokens) * RATE // (50 * HOP))), (given := {'token': np.array([[*v['prompt_speech_token'], *tokens]], np.int64),
          'embedding': np.array([v['embedding']], np.float32), 'frame_ref': np.zeros(total, np.float32)}))
        (mu, spks), none = (self.encoder.run(['mu', 'spks'], given), np.zeros((1, MEL, total), np.float32))
        cond = none.copy()
        cond[0, :, :start] = v['feat']
        _ = ((fixed := {'mask': np.ones((2, 1, total), np.float32), 'mu': np.concatenate([mu.reshape(1, MEL, total), none]), 'spks': np.concatenate([spks.reshape(1, MEL),
          np.zeros((1, MEL), np.float32)]), 'cond': np.concatenate([cond, none])}), (x := rng.standard_normal((1, MEL, total), np.float32)), (times := (1 - np.cos(np.linspace(0,
          1, STEPS + 1) * np.pi / 2))))
        for a, b in zip(times, times[1:]):
            d = self.estimator.run(['dphi'], {'x': np.concatenate([x, x]), 't': np.array([a, a], np.float32), **fixed})[0]
            x += np.float32(b - a) * ((1 + GUIDANCE) * d[:1] - GUIDANCE * d[1:])
        return x[0, :, start:]
    def part(self, text: str, v: dict, speed: float, seed: int) -> np.ndarray:
        for n in range(TRIES):
            rng = np.random.default_rng([seed, n])
            if (tokens := self.tokens(text, v, rng)):
                break
        else:
            raise ValueError(f'the model did not finish this text: {text[:40]}')
        mel = self.mel(tokens, v, rng)
        if speed != 1:
            _ = ((at := np.linspace(0, mel.shape[1] - 1, max(2, round(mel.shape[1] / speed)))), (mel := np.stack([np.interp(at, np.arange(mel.shape[1]), row) for row in mel])
              .astype(np.float32)))
        return ((given := {'mel': mel[None], 'phase': rng.uniform(-np.pi, np.pi, (1, 9, 1)).astype(np.float32), 'noise': rng.standard_normal((1, 1, HOP * mel.shape[1]),
          np.float32)}), self.vocoder.run(['wav'], given)[0].reshape(-1))[-1]
    def speak(self, text: str, voice: str, speed: float) -> np.ndarray:
        _ = ((v := self.voice(voice)), (clauses := parts(readable(text))))
        if not clauses:
            raise ValueError('the text has nothing to say')
        if self.low_memory:
            return self._speak_staged(clauses, v, voice, speed)
        out = []
        for p in clauses:
            out += [self.part(p, v, speed, zlib.crc32(f'{voice}\x00{p}'.encode())), np.zeros(round(GAP_S * RATE / speed), np.float32)]
        return np.concatenate(out[:-1])
    def _speak_staged(self, clauses: list[str], v: dict, voice: str, speed: float) -> np.ndarray:
        _ = ((seeds := [zlib.crc32(f'{voice}\x00{p}'.encode()) for p in clauses]), (targets := [self.tokenizer.encode(p) for p in clauses]), setattr(self, 'text', self._session(
          'text_encoder')))
        try:
            embs = [self.text.run(['text_emb'], {'text': np.array([[*v['prompt_text'], *tgt]], np.int64)})[0].reshape(-1, WIDTH) for tgt in targets]
        finally:
            self._release_sessions()
        self.lm = self._session('llm_step')
        try:
            _ = ((all_tokens := []), (rngs := []))
            wanted = ['logp', *(n.replace('past', 'present') for n in self.names)]
            for p, tgt, emb, seed in zip(clauses, targets, embs, seeds):
                _ = ((toks := None), (used_rng := None))
                for n in range(TRIES):
                    _ = (
                        (rng := np.random.default_rng([seed, n])),
                        (x := np.concatenate([self.marks[:1], np.array(v["llm_spk"], np.float32)[None], emb, self.marks[1:], self.speech[v["prompt_speech_token"]]])),
                    )
                    x, past, out_tok = (x.astype(np.float16)[None], [self.value(np.zeros((1, 16, 0, 64), np.float16))] * len(self.names), [])
                    for i in range(len(tgt) * 30):
                        logp, *past = self.lm.run_with_ort_values(wanted, {'xs': self.value(x), **dict(zip(self.names, past))})
                        logp = logp.numpy().reshape(-1).astype(np.float64)
                        if i < len(tgt) * 3:
                            logp[END] = -np.inf
                        _ = (
                            (best := np.argpartition(logp, -TOP_K)[-TOP_K:]),
                            (prob := np.exp(logp[best] - logp[best].max())),
                            (token := int(rng.choice(best, p=prob / prob.sum()))),
                        )
                        if token == END:
                            toks, used_rng = (out_tok, rng)
                            break
                        _ = (out_tok.append(token), (x := self.speech[token][None, None]))
                    if toks:
                        break
                if not toks or used_rng is None:
                    raise ValueError(f'the model did not finish this text: {p[:40]}')
                _ = (all_tokens.append(toks), rngs.append(used_rng))
        finally:
            self._release_sessions()
        self.encoder = self._session('flow_encoder')
        try:
            _ = ((start := v['prompt_frames']), (flow_inputs := []))
            for toks in all_tokens:
                _ = ((total := (start + len(toks) * RATE // (50 * HOP))), (given := {'token': np.array([[*v['prompt_speech_token'], *toks]], np.int64), 'embedding': np.array([v[
                'embedding']], np.float32), 'frame_ref': np.zeros(total, np.float32)}))
                mu, spks = self.encoder.run(['mu', 'spks'], given)
                flow_inputs.append((total, mu, spks))
        finally:
            self._release_sessions()
        self.estimator = self._session('flow_estimator')
        try:
            _ = ((mels := []), (times := (1 - np.cos(np.linspace(0, 1, STEPS + 1) * np.pi / 2))))
            for (total, mu, spks), rng in zip(flow_inputs, rngs):
                _ = ((none := np.zeros((1, MEL, total), np.float32)), (cond := none.copy()))
                cond[0, :, :start] = v['feat']
                _ = ((fixed := {'mask': np.ones((2, 1, total), np.float32), 'mu': np.concatenate([mu.reshape(1, MEL, total), none]), 'spks': np.concatenate([spks.reshape(1, MEL),
                np.zeros((1, MEL), np.float32)]), 'cond': np.concatenate([cond, none])}), (x := rng.standard_normal((1, MEL, total), np.float32)))
                for a, b in zip(times, times[1:]):
                    d = self.estimator.run(['dphi'], {'x': np.concatenate([x, x]), 't': np.array([a, a], np.float32), **fixed})[0]
                    x += np.float32(b - a) * ((1 + GUIDANCE) * d[:1] - GUIDANCE * d[1:])
                mel = x[0, :, start:]
                if speed != 1:
                    _ = (
                        (at := np.linspace(0, mel.shape[1] - 1, max(2, round(mel.shape[1] / speed)))),
                        (mel := np.stack([np.interp(at, np.arange(mel.shape[1]), row) for row in mel]).astype(np.float32)),
                    )
                mels.append(mel)
        finally:
            self._release_sessions()
        self.vocoder = self._session('hift')
        try:
            _ = ((gap := np.zeros(round(GAP_S * RATE / speed), np.float32)), (chunks := []))
            for idx, (mel, rng) in enumerate(zip(mels, rngs)):
                _ = ((given := {'mel': mel[None], 'phase': rng.uniform(-np.pi, np.pi, (1, 9, 1)).astype(np.float32), 'noise': rng.standard_normal((1, 1, HOP * mel.shape[1]),
                np.float32)}), chunks.append(self.vocoder.run(['wav'], given)[0].reshape(-1)), chunks.append(gap) if idx + 1 < len(mels) else None)
            return np.concatenate(chunks)
        finally:
            self._release_sessions()
def main() -> None:
    _ = ((model := Breezy(Path(sys.argv[1]))), print(json.dumps({'ready': True}), flush=True))
    for line in sys.stdin.buffer:
        try:
            _ = ((job := json.loads(line)), (x := model.speak(job['text'], job['voice'], job['speed'])))
            if not np.isfinite(x).all() or np.abs(x).max() < 0.01:
                raise ValueError('the model returned no sound')
            with wave.open(job['out'], 'wb') as f:
                _ = (f.setnchannels(1), f.setsampwidth(2), f.setframerate(RATE), f.writeframes((np.clip(x, -1, 1) * 32767).astype('<i2').tobytes()))
            answer = {'seconds': round(len(x) / RATE, 3)}
        except Exception as e:
            answer = {'error': f'{type(e).__name__}: {e}'[:400]}
        print(json.dumps(answer), flush=True)
if __name__ == '__main__':
    main()

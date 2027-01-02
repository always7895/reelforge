import json
import sys
import wave


def main() -> None:
    import numpy as np
    from kokoro import KPipeline
    _ = ((job := json.load(sys.stdin)), (pipeline := KPipeline(lang_code=job['voice'][0], repo_id='hexgrad/Kokoro-82M')), (parts := [np.asarray(audio, np.float32) for _, _,
      audio in pipeline(job['text'], voice=job['voice'], speed=job['speed']) if audio is not None]), sys.exit('kokoro returned no sound') if not parts else None)
    with wave.open(job['out'], 'wb') as f:
        _ = (f.setnchannels(1), f.setsampwidth(2), f.setframerate(24000), f.writeframes((np.clip(np.concatenate(parts), -1, 1) * 32767).astype('<i2').tobytes()))
if __name__ == '__main__':
    main()

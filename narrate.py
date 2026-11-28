#!/usr/bin/env python3
"""narrate.py - 화면 녹화 영상 + 자막(SRT) -> AI 내레이션 싱크 합성 도구

흐름
  1) transcribe : 영상 -> SRT (faster-whisper, 로컬/무료)
  2) check      : SRT 맞춤법 교정 -> *.checked.srt (Claude API 또는 hanspell)
  3) (사람이 SRT를 열어 최종 확인/수정)
  4) voices / sample : TTS 엔진·목소리 고르기
  5) build      : 문장별 TTS 생성 -> 문장 길이에 맞춰 영상 구간 속도 조절 -> 합성

필요: ffmpeg, ffprobe (PATH)
선택 설치:
  pip install faster-whisper      # transcribe
  pip install anthropic           # check --backend claude  (ANTHROPIC_API_KEY)
  pip install py-hanspell         # check --backend hanspell
  pip install edge-tts            # TTS engine: edge (무료)
  pip install google-cloud-texttospeech   # TTS engine: google (GOOGLE_APPLICATION_CREDENTIALS)
"""
import argparse
import asyncio
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path


def ensure(module, pkg):
    """모듈이 없으면 pip로 자동 설치한다(NARRATE_NO_AUTOINSTALL=1 이면 끔)."""
    import importlib
    import importlib.util as iu
    try:
        if iu.find_spec(module.split('.')[0]) is not None:
            return
    except (ImportError, ValueError):
        pass
    if os.environ.get('NARRATE_NO_AUTOINSTALL'):
        sys.exit('pip install %s' % pkg)
    print('모듈 %s 이(가) 없어 자동 설치합니다: pip install %s' % (module, pkg), flush=True)
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', pkg])
    if r.returncode != 0:
        r = subprocess.run([sys.executable, '-m', 'pip', 'install', '--break-system-packages', pkg])
    if r.returncode != 0:
        sys.exit('자동 설치 실패. 직접 설치하세요: %s -m pip install %s' % (sys.executable, pkg))
    importlib.invalidate_caches()

# --------------------------------------------------------------------------
# SRT
# --------------------------------------------------------------------------
_TS = re.compile(r'(?:(\d+):)?(\d+):(\d+)[,.](\d+)')


def parse_ts(s):
    m = _TS.search(s.strip())
    h, mi, se, ms = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(se) + int(ms.ljust(3, '0')[:3]) / 1000


def fmt_ts(t):
    t = max(0.0, t)
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return '%02d:%02d:%02d,%03d' % (h, m, s, ms)


def read_text_auto(path):
    """UTF-8(BOM 포함) / UTF-16 / CP949(EUC-KR) 자동 판별."""
    data = Path(path).read_bytes()
    if data[:2] in (b'\xff\xfe', b'\xfe\xff'):
        return data.decode('utf-16')
    for enc in ('utf-8-sig', 'cp949'):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            pass
    return data.decode('utf-8', errors='replace')


_ARROW = re.compile(r'((?:\d+:)?\d+:\d+[,.]\d+)\s*-->\s*((?:\d+:)?\d+:\d+[,.]\d+)')


def read_srt(path):
    """SRT와 WebVTT(.vtt) 모두 읽는다."""
    raw = read_text_auto(path).replace('\r\n', '\n').replace('\r', '\n')
    cues = []
    for block in re.split(r'\n\s*\n', raw.strip()):
        lines = [l for l in block.split('\n') if l.strip() != '']
        idx = next((i for i, l in enumerate(lines) if _ARROW.search(l)), None)
        if idx is None:
            continue
        m = _ARROW.search(lines[idx])
        text = ' '.join(l.strip() for l in lines[idx + 1:]).strip()
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'\{\\an?\d\}', '', text).strip()
        cues.append({'start': parse_ts(m.group(1)), 'end': parse_ts(m.group(2)), 'text': text})
    cues.sort(key=lambda c: c['start'])
    return cues


def write_srt(path, cues):
    out = []
    for i, c in enumerate(cues, 1):
        out.append('%d\n%s --> %s\n%s\n' % (i, fmt_ts(c['start']), fmt_ts(c['end']), c['text']))
    Path(path).write_text('\n'.join(out), encoding='utf-8')


# --------------------------------------------------------------------------
# ffmpeg helpers
# --------------------------------------------------------------------------
def run(cmd, quiet=True):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        sys.exit('명령 실패: %s\n%s' % (' '.join(map(str, cmd)), p.stderr[-2000:]))
    return p.stdout


def media_duration(path):
    out = run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
               '-of', 'default=nw=1:nk=1', str(path)])
    return float(out.strip())


def need_bin(name):
    if not shutil.which(name):
        sys.exit('%s 를 찾을 수 없습니다. ffmpeg를 설치하고 PATH에 추가하세요.' % name)


# --------------------------------------------------------------------------
# 1) transcribe
# --------------------------------------------------------------------------
def cmd_transcribe(a):
    # conda(MKL)와 ctranslate2가 libiomp5를 중복 로드하면 OMP Error #15로 강제 종료된다.
    # 아래 변수는 그 검사를 끄는 비공식 우회책이다(Intel은 unsafe라고 경고). 근본 해결은 venv 사용.
    if sys.platform == 'darwin' and 'KMP_DUPLICATE_LIB_OK' not in os.environ:
        os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
        print('주의: OpenMP 중복 로드 우회(KMP_DUPLICATE_LIB_OK) 적용. 결과가 이상하면 venv로 옮기세요.', flush=True)
    ensure('faster_whisper', 'faster-whisper')
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit('pip install faster-whisper')
    need_bin('ffmpeg')
    t0 = time.time()
    print('모델 준비 중: %s (처음이면 수 GB 다운로드, 이 단계는 진행 표시가 없을 수 있음)' % a.model, flush=True)
    model = WhisperModel(a.model, device='auto', compute_type='int8')
    print('모델 로딩 완료 (%.0f초). 인식 시작...' % (time.time() - t0), flush=True)
    segs, info = model.transcribe(a.video, language=a.lang, vad_filter=True,
                                  initial_prompt=a.prompt or None)
    total = max(1, int(info.duration))
    print('영상 길이 %d분 %d초' % (total // 60, total % 60), flush=True)
    cues = []
    for s in segs:
        t = s.text.strip()
        if t:
            cues.append({'start': s.start, 'end': s.end, 'text': t})
            print('[%s] %s' % (fmt_ts(s.start), t), flush=True)
        print('진행 %d/%d' % (min(int(s.end), total), total), flush=True)
    out = a.out or str(Path(a.video).with_suffix('.srt'))
    write_srt(out, cues)
    print('\n저장: %s  (%d문장)\n전문용어(JMAG 등)는 오인식이 많습니다. --prompt "JMAG, FEM, 자속밀도" 처럼 힌트를 주거나 직접 수정하세요.' % (out, len(cues)))


# --------------------------------------------------------------------------
# 2) check (맞춤법)
# --------------------------------------------------------------------------
CHECK_PROMPT = (
    '다음은 발표 영상의 한국어 자막(JSON 배열)이다. 각 항목의 맞춤법, 띄어쓰기, 명백한 오탈자만 고쳐라.\n'
    '규칙: 문장을 다시 쓰거나 의미를 바꾸지 말 것. 고유명사/전문용어/영문 약어(JMAG, FEM 등)는 그대로 둘 것. '
    '음성 합성용이므로 숫자와 단위 표기는 읽기 쉽게 유지. 입력과 같은 길이의 JSON 배열만 출력하고 다른 말은 하지 말 것.\n\n'
)


def check_claude(texts, model):
    ensure('anthropic', 'anthropic')
    try:
        import anthropic
    except ImportError:
        sys.exit('pip install anthropic  (그리고 ANTHROPIC_API_KEY 설정)')
    client = anthropic.Anthropic()
    out = []
    for i in range(0, len(texts), 40):
        chunk = texts[i:i + 40]
        msg = client.messages.create(
            model=model, max_tokens=8000,
            messages=[{'role': 'user', 'content': CHECK_PROMPT + json.dumps(chunk, ensure_ascii=False)}])
        body = ''.join(b.text for b in msg.content if getattr(b, 'text', None))
        m = re.search(r'\[.*\]', body, re.S)
        fixed = json.loads(m.group(0)) if m else None
        if not fixed or len(fixed) != len(chunk):
            print('경고: 응답 길이 불일치, 해당 묶음은 원문 유지', file=sys.stderr)
            fixed = chunk
        out.extend(fixed)
    return out


def check_claude_cli(texts, model):
    """Claude Code CLI(claude -p)로 교정. API 키 대신 Claude 구독 로그인을 쓴다."""
    if not shutil.which('claude'):
        sys.exit('claude 명령을 찾을 수 없습니다. Claude Code를 설치하고 터미널에서 claude 로 로그인하세요.')
    env = dict(os.environ)
    env.pop('ANTHROPIC_API_KEY', None)  # 이 변수가 있으면 구독 대신 API 과금으로 인증된다
    out = []
    for i in range(0, len(texts), 40):
        chunk = texts[i:i + 40]
        cmd = ['claude', '-p', CHECK_PROMPT + json.dumps(chunk, ensure_ascii=False), '--output-format', 'text']
        if model:
            cmd += ['--model', model]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', env=env, timeout=600)
        if r.returncode != 0:
            sys.exit('claude 실행 실패(로그인 여부/사용량 한도를 확인하세요):\n' + (r.stderr or r.stdout)[-800:])
        m = re.search(r'\[.*\]', r.stdout, re.S)
        try:
            fixed = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            fixed = None
        if not fixed or len(fixed) != len(chunk):
            print('경고: 응답 형식/길이 불일치, 해당 묶음은 원문 유지', file=sys.stderr)
            fixed = chunk
        out.extend(fixed)
        print('진행 %d/%d' % (min(i + 40, len(texts)), len(texts)), flush=True)
    return out


def check_dummy(texts):
    # 테스트용: 일부 단어를 바꿔 diff UI를 확인한다
    return [t.replace('모델', '모형').replace('소개합니다', '소개합니다.') if t else t for t in texts]


def check_hanspell(texts):
    ensure('hanspell', 'py-hanspell')
    try:
        from hanspell import spell_checker
    except ImportError:
        sys.exit('pip install py-hanspell  (네이버 비공식 API라 자주 깨집니다)')
    out = []
    for t in texts:
        try:
            out.append(spell_checker.check(t[:500]).checked)
        except Exception as e:  # noqa
            print('hanspell 실패, 원문 유지: %s' % e, file=sys.stderr)
            out.append(t)
    return out


def cmd_check(a):
    cues = read_srt(a.srt)
    texts = [c['text'] for c in cues]
    if a.backend == 'claude':
        fixed = check_claude(texts, a.model)
    elif a.backend == 'claude-cli':
        fixed = check_claude_cli(texts, a.model)
    elif a.backend == 'dummy':
        fixed = check_dummy(texts)
    else:
        fixed = check_hanspell(texts)
    changed = 0
    for c, new in zip(cues, fixed):
        if new != c['text']:
            changed += 1
            sm = difflib.SequenceMatcher(None, c['text'], new)
            print('[%s]\n  - %s\n  + %s' % (fmt_ts(c['start']), c['text'], new))
            c['text'] = new
    out = a.out or str(Path(a.srt).with_suffix('')) + '.checked.srt'
    write_srt(out, cues)
    print('\n수정 %d/%d 문장 -> %s\n교정 결과를 그대로 믿지 말고 SRT를 열어 직접 확인한 뒤 build 하세요.' % (changed, len(cues), out))


# --------------------------------------------------------------------------
# TTS engines  (새 엔진은 ENGINES에 클래스 하나 추가하면 됨)
# --------------------------------------------------------------------------
class EdgeTTS:
    """무료. Edge 읽어주기 서비스를 쓰는 비공식 라이브러리라 언제든 막힐 수 있음."""
    default_voice = 'ko-KR-SunHiNeural'

    def list_voices(self):
        ensure('edge_tts', 'edge-tts')
        import edge_tts
        vs = asyncio.run(edge_tts.list_voices())
        return [(v['ShortName'], v['Gender']) for v in vs if v['Locale'] == 'ko-KR']

    def synth(self, text, voice, rate, out_path):
        ensure('edge_tts', 'edge-tts')
        import edge_tts
        pct = int(round((rate - 1.0) * 100))
        asyncio.run(edge_tts.Communicate(text, voice or self.default_voice,
                                         rate='%+d%%' % pct).save(str(out_path)))


class GoogleTTS:
    """Google Cloud Text-to-Speech. GOOGLE_APPLICATION_CREDENTIALS 필요. 월 무료 한도 있음(요금제 확인)."""
    default_voice = 'ko-KR-Neural2-A'

    def _client(self):
        ensure('google.cloud.texttospeech', 'google-cloud-texttospeech')
        from google.cloud import texttospeech
        return texttospeech, texttospeech.TextToSpeechClient()

    def list_voices(self):
        tts, c = self._client()
        r = c.list_voices(language_code='ko-KR')
        return sorted((v.name, tts.SsmlVoiceGender(v.ssml_gender).name) for v in r.voices)

    def synth(self, text, voice, rate, out_path):
        tts, c = self._client()
        r = c.synthesize_speech(
            input=tts.SynthesisInput(text=text),
            voice=tts.VoiceSelectionParams(language_code='ko-KR', name=voice or self.default_voice),
            audio_config=tts.AudioConfig(audio_encoding=tts.AudioEncoding.MP3, speaking_rate=rate))
        Path(out_path).write_bytes(r.audio_content)


class MacSay:
    """macOS 내장 음성(say). 무료, 오프라인. 한국어는 Yuna 등 (시스템 설정에서 음성을 내려받아야 할 수 있음)."""
    default_voice = '시스템 기본 음성'
    # Siri 음성은 say -v ? 목록에 안 나온다. -v 없이 실행하면 시스템 설정의 '시스템 음성'을 쓰므로
    # 그걸 별도 항목으로 노출한다.
    SYSTEM_VOICE = '시스템 기본 음성'

    def list_voices(self):
        if not shutil.which('say'):
            sys.exit('macOS 전용입니다 (say 명령이 없습니다).')
        out = run(['say', '-v', '?'])
        res = []
        for line in out.splitlines():
            m = re.match(r'^(.+?)\s{2,}([a-z]{2}_[A-Z]{2})\s+#', line)
            if m and m.group(2) == 'ko_KR':
                res.append((m.group(1).strip(), 'ko_KR'))
        extra = [(self.SYSTEM_VOICE, '설정의 시스템 음성(Siri 음성 2 등)')]
        if not any(n.lower() == 'siri' for n, _ in res):
            extra.append(('siri', 'ko_KR (목록엔 안 나오지만 say -v siri 로 동작)'))
        return extra + (res or [('Yuna', 'ko_KR')])

    def synth(self, text, voice, rate, out_path):
        tmp = Path(str(out_path) + '.aiff')
        voice = voice or self.default_voice
        cmd = ['say'] if voice == self.SYSTEM_VOICE else ['say', '-v', voice]
        cmd += ['-o', str(tmp)]
        if abs(rate - 1.0) > 0.01:
            cmd += ['-r', str(int(175 * rate))]
        cmd += ['--', text]
        run(cmd)
        run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(tmp), str(out_path)])
        tmp.unlink()


class GTTS:
    """gTTS: 무료, 비공식(Google 번역 음성), 인터넷 필요, 목소리 1개, 말속도 조절 없음."""
    default_voice = 'ko'

    def list_voices(self):
        return [('ko', 'default')]

    def synth(self, text, voice, rate, out_path):
        ensure('gtts', 'gTTS')
        from gtts import gTTS
        gTTS(text=text, lang='ko').save(str(out_path))


class PiperTTS:
    """Piper: 무료, 오프라인, 로컬 모델 파일(.onnx) 사용. voice = .onnx 경로.
    목록은 ~/piper_voices (또는 환경변수 PIPER_VOICES_DIR) 아래의 *.onnx 를 찾아 보여준다."""
    default_voice = ''

    def __init__(self):
        self._cache = {}

    def _scan(self):
        dirs = [os.environ.get('PIPER_VOICES_DIR'), str(Path.home() / 'piper_voices')]
        found = []
        for d in dirs:
            if d and Path(d).expanduser().is_dir():
                found += sorted(str(p) for p in Path(d).expanduser().rglob('*.onnx'))
        return found

    DEFAULT_MODEL = 'ko_KR-kss-medium'
    HF_BASE = 'https://huggingface.co/rhasspy/piper-voices/resolve/main'

    @staticmethod
    def _model_url(stem):
        m = re.match(r'^([a-z]{2})_([A-Z]{2})-([\w]+)-(x_low|low|medium|high)$', stem)
        if not m:
            return None
        lang, reg, name, q = m.groups()
        return '%s/%s/%s_%s/%s/%s/%s' % (PiperTTS.HF_BASE, lang, lang, reg, name, q, stem)

    def _download(self, path):
        """없는 .onnx(+.onnx.json)를 Hugging Face rhasspy/piper-voices 에서 받는다."""
        import urllib.request
        path = Path(path).expanduser()
        base = self._model_url(path.stem)
        if not base:
            return False
        if os.environ.get('NARRATE_NO_AUTOINSTALL'):
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        for suffix, dest in (('.onnx', path), ('.onnx.json', Path(str(path) + '.json'))):
            if dest.is_file() and dest.stat().st_size > 0:
                continue
            url = base + suffix
            print('Piper 모델 내려받는 중: %s' % url, flush=True)
            tmp = Path(str(dest) + '.part')
            try:
                with urllib.request.urlopen(url, timeout=60) as r, open(tmp, 'wb') as f:
                    shutil.copyfileobj(r, f)
                tmp.replace(dest)
            except Exception as e:  # noqa
                if tmp.exists():
                    tmp.unlink()
                print('내려받기 실패: %s (%s)' % (url, e), flush=True)
                return False
        print('Piper 모델 준비 완료: %s' % path, flush=True)
        return True

    def _default_path(self):
        return Path(os.environ.get('PIPER_VOICES_DIR') or (Path.home() / 'piper_voices')).expanduser() \
            / 'ko_KR' / (self.DEFAULT_MODEL + '.onnx')

    def list_voices(self):
        found = self._scan()
        if not found:
            dp = self._default_path()
            if self._download(dp):
                found = [str(dp)]
        if not found:
            sys.exit('Piper 음성(.onnx)을 찾지 못했습니다. ~/piper_voices 에 두거나 PIPER_VOICES_DIR 를 지정하세요.')
        return [(p, 'piper') for p in found]

    def synth(self, text, voice, rate, out_path):
        ensure('piper', 'piper-tts')
        try:
            from piper.voice import PiperVoice
        except ImportError:
            sys.exit('pip install piper-tts')
        path = Path(voice).expanduser() if voice else None
        if path and not path.is_file() and path.suffix.lower() == '.onnx':
            self._download(path)
        if not path or not path.is_file():
            found = self._scan()
            if not found and not voice:
                dp = self._default_path()
                if self._download(dp):
                    found = [str(dp)]
            if not found:
                sys.exit('Piper 모델(.onnx)을 찾지 못했습니다. 찾은 위치: %s\n'
                         '목소리 칸에 .onnx 파일의 전체 경로를 직접 입력하세요.' % (
                             os.environ.get('PIPER_VOICES_DIR') or str(Path.home() / 'piper_voices')))
            path = Path(found[0])
        key = str(path)
        if key not in self._cache:
            self._cache[key] = PiperVoice.load(key)
        kwargs = {}
        if abs(rate - 1.0) > 0.01:
            try:
                from piper import SynthesisConfig
                kwargs['syn_config'] = SynthesisConfig(length_scale=1.0 / rate)
            except ImportError:
                print('참고: 이 piper 버전은 말속도 조절을 지원하지 않아 무시합니다.')
        tmp = Path(str(out_path) + '.wav')
        with wave.open(str(tmp), 'wb') as wf:
            self._cache[key].synthesize_wav(text, wf, **kwargs)
        run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(tmp), str(out_path)])
        tmp.unlink()


class DummyTTS:
    """테스트용: 글자수 비례 길이의 사인파. 속도 배율 미리보기에도 쓸 수 있음."""
    default_voice = 'dummy'

    def list_voices(self):
        return [('dummy', 'n/a')]

    def synth(self, text, voice, rate, out_path):
        dur = max(0.4, len(text) * 0.16 / rate)
        run(['ffmpeg', '-y', '-f', 'lavfi', '-i', 'sine=frequency=330:duration=%.3f' % dur, str(out_path)])


ENGINES = {'edge': EdgeTTS, 'macsay': MacSay, 'piper': PiperTTS, 'gtts': GTTS, 'google': GoogleTTS, 'dummy': DummyTTS}


def get_engine(name):
    try:
        return ENGINES[name]()
    except KeyError:
        sys.exit('엔진: %s' % ', '.join(ENGINES))


def cmd_voices(a):
    for name, gender in get_engine(a.engine).list_voices():
        print('%-40s %s' % (name, gender))


def cmd_sample(a):
    eng = get_engine(a.engine)
    out = a.out or ('sample_%s.mp3' % a.engine)
    eng.synth(a.text, a.voice, a.rate, out)
    print('저장: %s  (길이 %.2fs)' % (out, media_duration(out)))


# --------------------------------------------------------------------------
# 5) build
# --------------------------------------------------------------------------
TRIM = ('silenceremove=start_periods=1:start_threshold=-50dB,areverse,'
        'silenceremove=start_periods=1:start_threshold=-50dB,areverse')


def make_segment(video, v_start, v_len, speed, audio, seg_len, fps, out):
    """video[v_start : v_start+v_len]을 speed배로 재생, 길이 seg_len까지 마지막 프레임 정지로 채움."""
    vf = ('[0:v]setpts=(PTS-STARTPTS)/%.5f,tpad=stop_mode=clone:stop_duration=%.3f,fps=%d,format=yuv420p[v];'
          '[1:a]aresample=44100,apad[a]' % (speed, seg_len + 1, fps))
    cmd = ['ffmpeg', '-y', '-ss', '%.3f' % v_start, '-t', '%.3f' % v_len, '-i', str(video)]
    if audio:
        cmd += ['-i', str(audio)]
    else:
        cmd += ['-f', 'lavfi', '-i', 'anullsrc=r=44100:cl=mono']
    cmd += ['-filter_complex', vf, '-map', '[v]', '-map', '[a]', '-t', '%.3f' % seg_len,
            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
            '-c:a', 'aac', '-ar', '44100', '-ac', '1', str(out)]
    run(cmd)


def cmd_build(a):
    need_bin('ffmpeg')
    need_bin('ffprobe')
    cues = read_srt(a.srt)
    if not cues:
        sys.exit('SRT가 비어 있습니다.')
    eng = get_engine(a.engine)
    total = media_duration(a.video)
    work = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix='narrate_'))
    work.mkdir(parents=True, exist_ok=True)

    # 문장 사이 겹침 제거
    for i in range(len(cues) - 1):
        cues[i]['end'] = min(cues[i]['end'], cues[i + 1]['start'])
    for c in cues:
        c['end'] = min(c['end'], total)

    segs, report, t = [], [], 0.0
    for i, c in enumerate(cues):
        if c['start'] - t > 0.05:  # 자막 없는 구간: 무음 + 1배속
            segs.append(('gap', t, c['start'] - t, None, i))
        segs.append(('cue', c['start'], c['end'] - c['start'], c, i))
        t = c['end']
    if total - t > 0.05:
        segs.append(('gap', t, total - t, None, len(cues)))

    seg_files = []
    for n, (kind, start, length, c, i) in enumerate(segs):
        print('진행 %d/%d' % (n + 1, len(segs)), flush=True)
        out = work / ('seg_%04d.mp4' % n)
        if kind == 'gap':
            make_segment(a.video, start, length, 1.0, None, length, a.fps, out)
        else:
            raw = work / ('tts_%04d.mp3' % i)
            wav = work / ('tts_%04d.wav' % i)
            eng.synth(c['text'], a.voice, a.rate, raw)
            run(['ffmpeg', '-y', '-i', str(raw), '-af', TRIM, str(wav)])
            adur = media_duration(wav) + a.pad
            want = length / adur                       # 영상을 이 배속으로 재생하면 음성과 딱 맞음
            speed = min(max(want, a.min_speed), a.max_speed)
            vdur = length / speed
            seg_len = max(vdur, adur)                  # 음성이 더 길면 마지막 프레임 정지
            flag = ''
            if want < a.min_speed:
                flag = 'LONG  음성이 너무 김 -> 마지막 화면 정지 %.1fs (문장을 줄이세요)' % (seg_len - vdur)
            elif want > a.max_speed:
                flag = 'SHORT 음성이 너무 짧음 -> 무음 %.1fs (문장을 늘리거나 합치세요)' % (seg_len - adur)
            report.append((i + 1, c['text'], length, adur, speed, flag))
            make_segment(a.video, start, length, speed, wav, seg_len, a.fps, out)
        seg_files.append(out)

    lst = work / 'list.txt'
    lst.write_text(''.join("file '%s'\n" % str(p.resolve()).replace("'", "'\\''") for p in seg_files), encoding='utf-8')
    run(['ffmpeg', '-y', '-f', 'concat', '-safe', '0', '-i', str(lst), '-c', 'copy', a.out])

    print('%4s %7s %7s %6s  %s' % ('#', '원본(s)', '음성(s)', '배속', '문장'))
    for n, text, ln, ad, sp, flag in report:
        print('%4d %7.2f %7.2f %6.2f  %s' % (n, ln, ad, sp, text[:40]))
        if flag:
            print('       ^^ ' + flag)
    bad = sum(1 for r in report if r[5])
    print('\n완료: %s  (%.1fs -> %.1fs, 문제 문장 %d개)' % (a.out, total, media_duration(a.out), bad))
    if not a.work:
        shutil.rmtree(work, ignore_errors=True)


# --------------------------------------------------------------------------
# doctor (환경 점검)
# --------------------------------------------------------------------------
def cmd_doctor(a):
    import importlib.util as iu

    def mod(name):
        try:
            return iu.find_spec(name) is not None
        except (ImportError, ValueError):
            return False
    items = [
        {'id': 'ffmpeg', 'ok': bool(shutil.which('ffmpeg')), 'pip': None},
        {'id': 'ffprobe', 'ok': bool(shutil.which('ffprobe')), 'pip': None},
        {'id': 'faster_whisper', 'ok': mod('faster_whisper'), 'pip': 'faster-whisper'},
        {'id': 'anthropic', 'ok': mod('anthropic'), 'pip': 'anthropic'},
        {'id': 'edge_tts', 'ok': mod('edge_tts'), 'pip': 'edge-tts'},
        {'id': 'gtts', 'ok': mod('gtts'), 'pip': 'gTTS'},
        {'id': 'piper', 'ok': mod('piper'), 'pip': 'piper-tts'},
        {'id': 'google.cloud.texttospeech', 'ok': mod('google.cloud.texttospeech'), 'pip': 'google-cloud-texttospeech'},
        {'id': 'say', 'ok': bool(shutil.which('say')), 'pip': None},
    ]
    print(json.dumps({'python': sys.executable, 'items': items}))


# --------------------------------------------------------------------------
# mux: 음성 파일(mp3 등) + 영상(mp4) 합성
# --------------------------------------------------------------------------
def has_audio(path):
    out = run(['ffprobe', '-v', 'error', '-select_streams', 'a', '-show_entries', 'stream=index',
               '-of', 'csv=p=0', str(path)])
    return bool(out.strip())


def cmd_mux(a):
    need_bin('ffmpeg')
    need_bin('ffprobe')
    vdur, adur = media_duration(a.video), media_duration(a.audio)
    off = a.offset
    aend = max(0.1, adur + off)                    # 음성이 끝나는 시각(영상 시간 기준)
    keep_orig = a.orig == 'mix' and a.mode != 'stretch' and has_audio(a.video)
    if a.orig == 'mix' and a.mode == 'stretch':
        print('참고: 속도 맞춤 모드에서는 원본 소리를 쓰지 않습니다.')
    elif a.orig == 'mix' and not keep_orig:
        print('참고: 영상에 원본 소리가 없어 음성 파일만 넣습니다.')

    vfilter = None
    if a.mode == 'video':
        total = vdur
        if aend > vdur:
            print('주의: 음성이 영상보다 %.1f초 길어 뒤쪽이 잘립니다.' % (aend - vdur))
    elif a.mode == 'audio':
        total = max(vdur, aend)
        if aend > vdur:
            vfilter = 'tpad=stop_mode=clone:stop_duration=%.3f,fps=%d,format=yuv420p' % (aend - vdur + 0.5, a.fps)
            print('영상 마지막 화면을 %.1f초 정지시켜 음성 길이에 맞춥니다.' % (aend - vdur))
    else:  # stretch
        total = aend
        factor = total / vdur
        vfilter = 'setpts=PTS*%.6f,fps=%d,format=yuv420p' % (factor, a.fps)
        print('영상 속도 %.2f배 (%.1fs -> %.1fs)' % (1 / factor, vdur, total))
        if not 0.5 <= 1 / factor <= 2.0:
            print('경고: 배속이 0.5~2.0배를 벗어나 화면이 부자연스러울 수 있습니다.')

    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-i', str(a.video)]
    if off < 0:
        cmd += ['-ss', '%.3f' % (-off)]
    cmd += ['-i', str(a.audio)]
    ms = int(round(max(off, 0) * 1000))
    narr = '[1:a]' + ('adelay=%d|%d,' % (ms, ms) if ms else '') + 'apad'
    fc = []
    if keep_orig:
        fc.append(narr + '[n]')
        fc.append('[0:a]volume=%.3f,apad[o]' % a.orig_vol)
        fc.append('[o][n]amix=inputs=2:duration=longest:dropout_transition=0,volume=2[a]')
    else:
        fc.append(narr + '[a]')
    if vfilter:
        fc.append('[0:v]%s[v]' % vfilter)
        vmap, vcodec = '[v]', ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20']
    else:
        vmap, vcodec = '0:v', ['-c:v', 'copy']
    cmd += ['-filter_complex', ';'.join(fc), '-map', vmap, '-map', '[a]', '-t', '%.3f' % total] + vcodec + \
           ['-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', str(a.out)]
    run(cmd)
    print('완료: %s  (영상 %.1fs, 음성 %.1fs -> 결과 %.1fs)' % (a.out, vdur, adur, media_duration(a.out)))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('transcribe', help='영상 -> SRT')
    p.add_argument('video')
    p.add_argument('--out')
    p.add_argument('--model', default='large-v3', help='tiny/base/small/medium/large-v3')
    p.add_argument('--lang', default='ko')
    p.add_argument('--prompt', help='전문용어 힌트 문자열')
    p.set_defaults(fn=cmd_transcribe)

    p = sub.add_parser('check', help='SRT 맞춤법 교정')
    p.add_argument('srt')
    p.add_argument('--out')
    p.add_argument('--backend', choices=['claude', 'claude-cli', 'hanspell', 'dummy'], default='claude')
    p.add_argument('--model', default='claude-sonnet-5-5')
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser('voices', help='엔진별 한국어 목소리 목록')
    p.add_argument('--engine', default='edge', choices=list(ENGINES))
    p.set_defaults(fn=cmd_voices)

    p = sub.add_parser('sample', help='목소리 미리듣기')
    p.add_argument('text')
    p.add_argument('--engine', default='edge', choices=list(ENGINES))
    p.add_argument('--voice')
    p.add_argument('--rate', type=float, default=1.0)
    p.add_argument('--out')
    p.set_defaults(fn=cmd_sample)

    p = sub.add_parser('build', help='TTS 생성 + 영상 속도 맞춤 + 합성')
    p.add_argument('video')
    p.add_argument('srt')
    p.add_argument('--out', default='narrated.mp4')
    p.add_argument('--engine', default='edge', choices=list(ENGINES))
    p.add_argument('--voice')
    p.add_argument('--rate', type=float, default=1.0, help='TTS 자체 말속도 (1.0=기본)')
    p.add_argument('--min-speed', type=float, default=0.75, help='영상 최저 배속')
    p.add_argument('--max-speed', type=float, default=1.35, help='영상 최고 배속')
    p.add_argument('--pad', type=float, default=0.15, help='문장 뒤 여유(초)')
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--work', help='중간 파일 폴더(지정하면 보존)')
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser('doctor', help='환경 점검(JSON)')
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser('mux', help='음성 파일 + 영상 합성')
    p.add_argument('video')
    p.add_argument('audio')
    p.add_argument('--out', default='muxed.mp4')
    p.add_argument('--mode', choices=['audio', 'video', 'stretch'], default='audio',
                   help='audio: 음성이 길면 마지막 화면 정지 / video: 영상 길이로 자름 / stretch: 영상 속도를 음성에 맞춤')
    p.add_argument('--orig', choices=['mute', 'mix'], default='mute', help='영상 원본 소리')
    p.add_argument('--orig-vol', type=float, default=0.3)
    p.add_argument('--offset', type=float, default=0.0, help='음성 시작 지연(초, 음수면 앞부분 자름)')
    p.add_argument('--fps', type=int, default=30)
    p.set_defaults(fn=cmd_mux)

    a = ap.parse_args()
    a.fn(a)


if __name__ == '__main__':
    main()

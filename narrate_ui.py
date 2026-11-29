#!/usr/bin/env python3
"""narrate_ui.py - narrate.py 용 로컬 웹 UI (메뉴형)

사용법
  python narrate_ui.py                 # http://127.0.0.1:8765 이 열림
  python narrate_ui.py --dir D:\\work --port 9000

- narrate.py 와 같은 폴더에 두세요. 표준 라이브러리만 사용합니다(추가 설치 불필요).
- 영상/자막은 작업 폴더(기본: ./narrate_work) 안에서만 읽고 씁니다.
- 127.0.0.1 에만 열리고, 페이지가 발급한 토큰 없이는 API가 동작하지 않습니다.
"""
import argparse
import json
import mimetypes
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import narrate  # noqa: E402

TOKEN = secrets.token_urlsafe(24)
WORK = Path('narrate_work').resolve()
PORT = 8765
MEDIA_EXT = {'.mp4', '.mov', '.mkv', '.webm', '.avi', '.srt', '.vtt', '.txt', '.mp3', '.wav', '.m4a'}
PIP_OK = {'faster-whisper', 'anthropic', 'edge-tts', 'gTTS', 'google-cloud-texttospeech', 'piper-tts'}
JOBS = {}
ENV_EXTRA = {}
LOCK = threading.Lock()


# --------------------------------------------------------------------------
def safe_name(name):
    name = os.path.basename(str(name or '').replace('\\', '/'))
    name = re.sub(r'[^\w.\- ()]', '_', name).strip()
    if not name or name.startswith('.'):
        raise ValueError('잘못된 파일명')
    return name


def work_file(name, must_exist=True):
    p = (WORK / safe_name(name)).resolve()
    if WORK not in p.parents:
        raise ValueError('작업 폴더 밖 경로')
    if must_exist and not p.is_file():
        raise ValueError('파일 없음: %s' % name)
    return p


def num(v, lo, hi, default):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return min(max(f, lo), hi)


def voice_ok(engine, v):
    if not v:
        return False
    if engine == 'piper':
        q = Path(str(v)).expanduser()
        return q.suffix.lower() == '.onnx' and (q.is_file() or bool(re.match(
            r'^[a-z]{2}_[A-Z]{2}-\w+-(x_low|low|medium|high)$', q.stem)))
    return bool(re.match(r'^[\w .()\-]+$', str(v)))


def check_voice(engine, v):
    if engine == 'piper' and v and not voice_ok(engine, v):
        raise ValueError('Piper 모델 파일을 찾을 수 없습니다(.onnx 전체 경로 확인): %s' % v)


def build_args(cmd, p):
    """UI 파라미터 -> narrate.py 인자 (화이트리스트 검증)."""
    voice_re = re.compile(r'^[\w .()\-]+$')
    engine = p.get('engine', 'edge')
    if engine not in narrate.ENGINES:
        raise ValueError('엔진 오류')
    check_voice(engine, p.get('voice'))
    if cmd == 'transcribe':
        video = work_file(p['video'])
        model = p.get('model', 'large-v3')
        if model not in ('tiny', 'base', 'small', 'medium', 'large-v3'):
            raise ValueError('모델 오류')
        a = ['transcribe', video.name, '--out', video.stem + '.srt', '--model', model,
             '--lang', re.sub(r'[^a-z]', '', p.get('lang', 'ko'))[:3] or 'ko']
        if p.get('prompt'):
            a += ['--prompt', str(p['prompt'])[:500]]
        return a
    if cmd == 'check':
        srt = work_file(p['srt'])
        backend = p.get('backend', 'claude')
        if backend not in ('claude', 'claude-cli', 'hanspell', 'dummy', 'rule'):
            raise ValueError('백엔드 오류')
        base = srt.name[:-len('.checked.srt')] if srt.name.endswith('.checked.srt') else srt.stem
        mode = p.get('mode', 'spell')
        if mode not in ('spell', 'pron', 'both'):
            raise ValueError('교정 방식 오류')
        a = ['check', srt.name, '--backend', backend, '--mode', mode, '--out', base + '.checked.srt']
        if p.get('model') and voice_re.match(p['model']):
            a += ['--model', p['model']]
        return a
    if cmd == 'voices':
        return ['voices', '--engine', engine]
    if cmd == 'sample':
        a = ['sample', str(p.get('text') or '안녕하세요. 목소리 미리듣기입니다.')[:300], '--engine', engine,
             '--rate', str(num(p.get('rate'), 0.5, 2.0, 1.0)), '--out', 'sample_preview.mp3']
        if voice_ok(engine, p.get('voice')):
            a += ['--voice', p['voice']]
        return a
    if cmd == 'build':
        video, srt = work_file(p['video']), work_file(p['srt'])
        out = safe_name(p.get('out') or 'narrated.mp4')
        if not out.lower().endswith('.mp4'):
            out += '.mp4'
        a = ['build', video.name, srt.name, '--out', out, '--engine', engine,
             '--rate', str(num(p.get('rate'), 0.5, 2.0, 1.0)),
             '--min-speed', str(num(p.get('min_speed'), 0.3, 1.0, 0.75)),
             '--max-speed', str(num(p.get('max_speed'), 1.0, 4.0, 1.35)),
             '--pad', str(num(p.get('pad'), 0, 2, 0.15)),
             '--fps', str(int(num(p.get('fps'), 10, 60, 30)))]
        if voice_ok(engine, p.get('voice')):
            a += ['--voice', p['voice']]
        return a
    if cmd == 'mux':
        video, audio = work_file(p['video']), work_file(p['audio'])
        if audio.suffix.lower() not in ('.mp3', '.wav', '.m4a'):
            raise ValueError('음성 파일은 mp3/wav/m4a')
        out = safe_name(p.get('out') or 'muxed.mp4')
        if not out.lower().endswith('.mp4'):
            out += '.mp4'
        mode = p.get('mode', 'audio')
        orig = p.get('orig', 'mute')
        if mode not in ('audio', 'video', 'stretch') or orig not in ('mute', 'mix'):
            raise ValueError('옵션 오류')
        return ['mux', video.name, audio.name, '--out', out, '--mode', mode, '--orig', orig,
                '--orig-vol', str(num(p.get('orig_vol'), 0, 2, 0.3)),
                '--offset', str(num(p.get('offset'), -600, 600, 0.0))]
    raise ValueError('알 수 없는 명령')


def start_job(cmd, p):
    if cmd == 'pip':
        if p.get('pkg') not in PIP_OK:
            raise ValueError('허용되지 않은 패키지')
        args = [sys.executable, '-m', 'pip', 'install', p['pkg']]
    else:
        args = [sys.executable, '-u', str(HERE / 'narrate.py')] + build_args(cmd, p)
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
    env.update(ENV_EXTRA)
    if p.get('api_key'):
        ENV_EXTRA['ANTHROPIC_API_KEY'] = env['ANTHROPIC_API_KEY'] = str(p['api_key']).strip()
    if p.get('google_cred'):
        gc = Path(str(p['google_cred']).strip().strip('"'))
        if not gc.is_file():
            raise ValueError('구글 인증 JSON 파일을 찾을 수 없습니다')
        ENV_EXTRA['GOOGLE_APPLICATION_CREDENTIALS'] = env['GOOGLE_APPLICATION_CREDENTIALS'] = str(gc)
    jid = uuid.uuid4().hex[:8]
    job = {'status': 'running', 'lines': [], 'code': None, 'proc': None}
    JOBS[jid] = job

    def runner():
        try:
            proc = subprocess.Popen(args, cwd=str(WORK), env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
            job['proc'] = proc
            for line in proc.stdout:
                with LOCK:
                    job['lines'].append(line.rstrip('\n'))
            proc.wait()
            job['code'] = proc.returncode
            job['status'] = 'done' if proc.returncode == 0 else ('cancelled' if job.get('cancel') else 'error')
        except Exception as e:  # noqa
            job['lines'].append('실행 오류: %s' % e)
            job['status'] = 'error'

    threading.Thread(target=runner, daemon=True).start()
    return jid


# --------------------------------------------------------------------------
class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    # ---- helpers
    def host_ok(self):
        return self.headers.get('Host', '') in ('127.0.0.1:%d' % PORT, 'localhost:%d' % PORT)

    def tok_ok(self, query=None):
        t = self.headers.get('X-Token') or (query or {}).get('t', [''])[0]
        return secrets.compare_digest(t or '', TOKEN)

    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path, download=False):
        size = path.stat().st_size
        start, end, code = 0, size - 1, 200
        rng = self.headers.get('Range')
        if rng:
            m = re.match(r'bytes=(\d*)-(\d*)', rng)
            if m:
                if m.group(1):
                    start = int(m.group(1))
                    if m.group(2):
                        end = min(int(m.group(2)), size - 1)
                elif m.group(2):
                    start = max(0, size - int(m.group(2)))
                if start > end:
                    self.send_response(416)
                    self.send_header('Content-Range', 'bytes */%d' % size)
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
                code = 206
        self.send_response(code)
        self.send_header('Content-Type', mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Cache-Control', 'no-store')
        if code == 206:
            self.send_header('Content-Range', 'bytes %d-%d/%d' % (start, end, size))
        if download:
            self.send_header('Content-Disposition', "attachment; filename*=UTF-8''%s" % quote(path.name))
        self.send_header('Content-Length', str(end - start + 1))
        self.end_headers()
        try:
            with open(path, 'rb') as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def read_json(self):
        n = int(self.headers.get('Content-Length') or 0)
        return json.loads(self.rfile.read(n).decode('utf-8') or '{}') if n else {}

    # ---- routes
    def do_GET(self):
        if not self.host_ok():
            return self.send_json({'error': 'host'}, 403)
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == '/':
                body = PAGE.replace('__TOKEN__', TOKEN).replace('__WORK__', str(WORK)).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if u.path.startswith('/media/'):
                if not self.tok_ok(q):
                    return self.send_json({'error': 'token'}, 403)
                return self.send_file(work_file(unquote(u.path[7:])), download='dl' in q)
            if not self.tok_ok():
                return self.send_json({'error': 'token'}, 403)
            if u.path == '/api/files':
                items = []
                for p in sorted(WORK.iterdir(), key=lambda x: -x.stat().st_mtime):
                    if p.is_file() and p.suffix.lower() in MEDIA_EXT and not p.name.startswith('.') and not p.name.startswith('_tmp_'):
                        items.append({'name': p.name, 'size': p.stat().st_size, 'ext': p.suffix.lower()[1:]})
                return self.send_json({'files': items})
            if u.path == '/api/doctor':
                r = subprocess.run([sys.executable, str(HERE / 'narrate.py'), 'doctor'], capture_output=True,
                                   text=True, encoding='utf-8', errors='replace')
                line = [l for l in r.stdout.splitlines() if l.startswith('{')]
                if not line:
                    return self.send_json({'error': (r.stderr or 'doctor 실패')[-400:]}, 500)
                return self.send_json(json.loads(line[-1]))
            if u.path == '/api/probe':
                pth = work_file(q['name'][0])
                d = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of',
                                    'default=nw=1:nk=1', str(pth)], capture_output=True, text=True)
                a = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a', '-show_entries',
                                    'stream=index', '-of', 'csv=p=0', str(pth)], capture_output=True, text=True)
                return self.send_json({'duration': float(d.stdout.strip()), 'has_audio': bool(a.stdout.strip())})
            if u.path == '/api/srt':
                cues = narrate.read_srt(work_file(q['name'][0]))
                return self.send_json({'cues': [{'start': narrate.fmt_ts(c['start']), 'end': narrate.fmt_ts(c['end']),
                                                 'text': c['text']} for c in cues]})
            if u.path == '/api/job':
                job = JOBS.get(q['id'][0])
                if not job:
                    return self.send_json({'error': 'no job'}, 404)
                frm = int(q.get('from', ['0'])[0])
                with LOCK:
                    lines = job['lines'][frm:]
                    n = len(job['lines'])
                return self.send_json({'status': job['status'], 'lines': lines, 'n': n, 'code': job['code']})
            self.send_json({'error': 'not found'}, 404)
        except Exception as e:  # noqa
            self.send_json({'error': str(e)}, 400)

    def do_POST(self):
        if not self.host_ok() or not self.tok_ok():
            return self.send_json({'error': 'forbidden'}, 403)
        u = urlparse(self.path)
        try:
            if u.path == '/api/upload':
                name = safe_name(unquote(self.headers.get('X-Filename', '')))
                if Path(name).suffix.lower() not in MEDIA_EXT:
                    return self.send_json({'error': '지원하지 않는 확장자'}, 400)
                left = int(self.headers.get('Content-Length') or 0)
                dest = (WORK / name)
                with open(dest, 'wb') as f:
                    while left > 0:
                        chunk = self.rfile.read(min(1 << 20, left))
                        if not chunk:
                            break
                        f.write(chunk)
                        left -= len(chunk)
                return self.send_json({'ok': True, 'name': name})
            data = self.read_json()
            if u.path == '/api/srt':
                p = work_file(data['name'], must_exist=False)
                if p.suffix.lower() != '.srt':
                    return self.send_json({'error': '.srt 만 저장 가능'}, 400)
                cues = [{'start': narrate.parse_ts(c['start']), 'end': narrate.parse_ts(c['end']),
                         'text': str(c['text']).strip()} for c in data['cues'] if str(c.get('text', '')).strip()]
                narrate.write_srt(p, cues)
                return self.send_json({'ok': True, 'name': p.name, 'n': len(cues)})
            if u.path == '/api/delete':
                if data.get('all'):
                    names = [p.name for p in WORK.iterdir() if p.is_file()]
                else:
                    names = [safe_name(n) for n in data.get('names', [])]
                n = 0
                for nm in names:
                    pth = work_file(nm, must_exist=False)
                    if pth.is_file():
                        pth.unlink()
                        n += 1
                return self.send_json({'ok': True, 'deleted': n})
            if u.path == '/api/run':
                return self.send_json({'job': start_job(data['cmd'], data.get('params', {}))})
            if u.path == '/api/cancel':
                job = JOBS.get(data.get('id'))
                if job and job.get('proc') and job['status'] == 'running':
                    job['cancel'] = True
                    job['proc'].terminate()
                return self.send_json({'ok': True})
            self.send_json({'error': 'not found'}, 404)
        except Exception as e:  # noqa
            self.send_json({'error': str(e)}, 400)


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # 브라우저가 연결을 끊는 경우(새로고침, 탭 닫기 등)는 정상이므로 조용히 무시
        if isinstance(sys.exc_info()[1], (ConnectionError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


# --------------------------------------------------------------------------
PAGE = r'''<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="tok" content="__TOKEN__">
<title>Narrate - AI 내레이션 싱크 도구</title>
<style>
:root{--bg:#f4f6fb;--card:#fff;--ink:#1c2333;--mute:#6b7488;--line:#e3e7f0;--acc:#4f46e5;--acc2:#eef0ff;
--ok:#16a34a;--warn:#d97706;--bad:#dc2626;--side:#141a2e;--sidei:#aab2c8}
*{box-sizing:border-box}
body{margin:0;font-family:'Pretendard','Malgun Gothic','Apple SD Gothic Neo','Noto Sans KR',system-ui,sans-serif;
background:var(--bg);color:var(--ink);font-size:14px}
.app{display:grid;grid-template-columns:230px 1fr;height:100vh}
aside{background:var(--side);color:var(--sidei);padding:18px 14px;display:flex;flex-direction:column;gap:14px;overflow:auto}
.brand{color:#fff;font-weight:700;font-size:18px;letter-spacing:.2px;padding:4px 8px}
.brand small{display:block;font-weight:400;font-size:11px;color:var(--sidei);margin-top:2px}
nav{display:flex;flex-direction:column;gap:4px}
nav button{all:unset;cursor:pointer;display:flex;align-items:center;gap:10px;padding:10px 12px;border-radius:10px;color:var(--sidei)}
nav button:hover{background:#1e2640;color:#fff}
nav button.on{background:var(--acc);color:#fff}
nav i{font-style:normal;width:22px;height:22px;border-radius:50%;background:#262f4d;display:grid;place-items:center;font-size:12px}
nav button.on i{background:#ffffff33}
.cur{margin-top:auto;font-size:12px;background:#1b2340;border-radius:10px;padding:10px 12px;line-height:1.7}
.cur b{color:#fff;font-weight:600;word-break:break-all}
main{display:flex;flex-direction:column;min-width:0;height:100vh}
.top{display:flex;align-items:center;gap:12px;padding:14px 24px;background:var(--card);border-bottom:1px solid var(--line)}
.top h1{font-size:17px;margin:0;flex:1}
.chip{padding:4px 10px;border-radius:99px;font-size:12px;background:var(--acc2);color:var(--acc)}
.chip.busy{background:#fff4e0;color:var(--warn)}
.work{flex:1;overflow:auto;padding:22px 24px}
.panel{display:none;max-width:1100px}.panel.on{display:block}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin-bottom:16px}
.card h2{margin:0 0 4px;font-size:15px}.card h3{margin:14px 0 8px;font-size:13px}
.card p.d{margin:0 0 14px;color:var(--mute);font-size:13px;line-height:1.6}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:flex-end;margin-bottom:12px}
label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:var(--mute)}
input,select,textarea{font:inherit;color:var(--ink);padding:8px 10px;border:1px solid var(--line);border-radius:9px;background:#fff;min-width:140px}
input[type=checkbox],input[type=radio]{min-width:0;width:auto}
input:focus,select:focus,textarea:focus{outline:2px solid #c7caff;border-color:var(--acc)}
button.b{font:inherit;cursor:pointer;border:0;border-radius:9px;padding:9px 16px;background:var(--acc);color:#fff;font-weight:600}
button.b:hover{filter:brightness(1.08)}button.b:disabled{opacity:.45;cursor:not-allowed}
button.g{background:#fff;color:var(--ink);border:1px solid var(--line)}button.s{padding:5px 10px;font-weight:500}
button.r{background:#fff;color:var(--bad);border:1px solid #f3c4c4}
a.b{font:inherit;cursor:pointer;border-radius:9px;padding:9px 16px;background:var(--acc);color:#fff;font-weight:600;text-decoration:none;display:inline-block}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#fff}
.seg button{all:unset;cursor:pointer;padding:8px 14px;font-size:13px;color:var(--mute)}
.seg button.on{background:var(--acc);color:#fff}
.drop{border:2px dashed #c9cfe2;border-radius:14px;padding:30px;text-align:center;color:var(--mute);cursor:pointer;background:#fafbff}
.drop.over{border-color:var(--acc);background:var(--acc2);color:var(--acc)}
table{width:100%;border-collapse:collapse}
th{font-size:12px;color:var(--mute);text-align:left;font-weight:500;padding:6px 8px;border-bottom:1px solid var(--line)}
td{padding:6px 8px;border-bottom:1px solid #f0f2f8;vertical-align:middle}
tr.cl:hover{background:#fafbff}tr.chg{background:#fffbea}
.tag{font-size:11px;padding:2px 7px;border-radius:6px;background:#eef1f7;color:var(--mute)}
.tag.v{background:#e6f4ff;color:#0b6bcb}.tag.t{background:#eaf7ee;color:var(--ok)}.tag.a{background:#fff4e0;color:var(--warn)}
.tag.f{background:#eaf7ee;color:var(--ok)}.tag.p{background:#fdeaea;color:var(--bad)}
.ed{display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:16px;align-items:start}
.ed td input{min-width:0;width:100%;padding:5px 7px;font-size:13px}
.ed td:nth-child(4){min-width:240px}.ed td .b{white-space:nowrap}
.ed td.tm input{width:104px;font-family:ui-monospace,Consolas,monospace;font-size:12px}
.ed .vp{position:sticky;top:0}video{width:100%;border-radius:12px;background:#000}
.orig{font-size:11px;color:var(--mute);margin-top:4px;display:flex;gap:8px;align-items:center}
.orig s{color:#a15c00}
.cps{font-size:11px;padding:2px 6px;border-radius:6px;white-space:nowrap}
.cps.ok{background:#eaf7ee;color:var(--ok)}.cps.w{background:#fff4e0;color:var(--warn)}.cps.x{background:#fdeaea;color:var(--bad)}
.aibox{background:#f7f8ff;border:1px solid #dfe2ff;border-radius:12px;padding:12px 14px;margin-bottom:14px}
#tArea{width:100%;line-height:1.7;font-size:14px;resize:vertical}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.engs{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px;margin-bottom:6px}
.eng{border:2px solid var(--line);border-radius:12px;padding:12px 14px;cursor:pointer;background:#fff}
.eng:hover{border-color:#c7caff}.eng.on{border-color:var(--acc);background:var(--acc2)}
.eng b{font-size:14px}.eng .tg{margin:6px 0;display:flex;gap:5px;flex-wrap:wrap}.eng p{margin:4px 0 8px;font-size:12px;color:var(--mute);line-height:1.55}
.grp{font-size:13px;font-weight:700;margin:12px 0 8px;display:flex;align-items:center;gap:8px}
.bar{height:8px;border-radius:99px;background:#eceff7;position:relative;min-width:120px}
.bar i{position:absolute;top:0;bottom:0;border-radius:99px;background:var(--acc)}
.bar u{position:absolute;top:-3px;bottom:-3px;width:2px;background:#9aa3bd}
.st{font-size:11px;padding:2px 7px;border-radius:6px}.st.ok{background:#eaf7ee;color:var(--ok)}
.st.LONG{background:#fdeaea;color:var(--bad)}.st.SHORT{background:#fff4e0;color:var(--warn)}
#console{background:#0f1424;color:#cdd5ea;border-top:1px solid #000;height:200px;display:flex;flex-direction:column}
#console.min{height:34px}
#chead{display:flex;align-items:center;gap:10px;padding:6px 14px;font-size:12px;color:#8e98b5;cursor:pointer;flex:none}
#chead .prog{flex:1;height:5px;background:#222b47;border-radius:9px;overflow:hidden}#chead .prog i{display:block;height:100%;width:0;background:#7c83ff}
#log{flex:1;overflow:auto;padding:4px 14px 10px;font:12px/1.55 ui-monospace,Consolas,monospace;white-space:pre-wrap}
#log .err{color:#ff8b8b}#log .ok{color:#6ee7a0}#log .w{color:#ffcf70}
#toast{position:fixed;right:24px;top:20px;max-width:420px;background:#1c2333;color:#fff;padding:10px 16px;border-radius:10px;opacity:0;transition:.25s;pointer-events:none;z-index:9;line-height:1.5}
#toast.on{opacity:1}
.hint{font-size:12px;color:var(--mute);line-height:1.7}
.radios{display:flex;flex-direction:column;gap:8px;font-size:13px;color:var(--ink)}
.radios label{flex-direction:row;align-items:flex-start;gap:8px;color:var(--ink);font-size:13px}
.radios small{color:var(--mute);display:block}
@media(max-width:900px){.app{grid-template-columns:1fr}aside{display:none}.ed,.grid2{grid-template-columns:1fr}}
</style></head><body>
<div class="app">
<aside>
  <div class="brand">Narrate<small>화면녹화 + AI 내레이션 싱크</small></div>
  <nav id="nav">
    <button data-p="files" class="on"><i>1</i>파일</button>
    <button data-p="stt"><i>2</i>자막 추출</button>
    <button data-p="edit"><i>3</i>자막 편집·교정</button>
    <button data-p="voice"><i>4</i>목소리 선택</button>
    <button data-p="build"><i>5</i>합성</button>
    <button data-p="mux"><i>6</i>음성파일 합성</button>
  </nav>
  <div class="cur">영상 <b id="curV">-</b><br>자막 <b id="curS">-</b><br>목소리 <b id="curVo">-</b></div>
</aside>
<main>
  <div class="top"><h1 id="title">파일</h1><span class="chip" id="state">대기</span></div>
  <div class="work">

  <!-- 1. 파일 -->
  <section class="panel on" id="p-files">
    <div class="card"><h2>파일 올리기</h2>
      <p class="d">화면 녹화 영상(mp4 등), 자막(.srt/.txt), 음성(mp3/wav/m4a)을 올리세요. 작업 폴더: <code>__WORK__</code><br>
      Vids 녹화본은 Vids에서 mp4로 다운로드해서 올리면 됩니다.</p>
      <div class="drop" id="drop">여기에 파일을 끌어다 놓거나 클릭해서 선택 (파일 선택 창이 열립니다)<input type="file" id="fin" multiple hidden></div>
      <div class="bar" style="margin-top:12px;display:none" id="upbar"><i style="left:0;width:0"></i></div>
    </div>
    <div class="card"><h2>작업 폴더 파일</h2>
      <p class="d">영상/자막을 골라 현재 작업 대상으로 지정하거나, 지난 작업 파일을 지울 수 있습니다. 삭제하면 되돌릴 수 없습니다.</p>
      <div class="row"><button class="b g s" id="fDelSel">선택 삭제</button><button class="b r s" id="fDelAll">전체 삭제</button>
        <button class="b g s" id="fRefresh">새로고침</button><span class="hint" id="fInfo"></span></div>
      <table><thead><tr><th style="width:30px"><input type="checkbox" id="fAll"></th><th>이름</th><th>크기</th><th>종류</th><th></th></tr></thead><tbody id="flist"></tbody></table>
    </div>
    <div class="card"><h2>환경 점검</h2>
      <p class="d">필요한 프로그램/패키지가 이 도구를 실행한 파이썬에 설치돼 있는지 확인합니다. 미설치 항목은 버튼으로 바로 설치할 수 있습니다.<br>
      <span id="pyPath"></span></p>
      <table><thead><tr><th>항목</th><th>용도</th><th>상태</th><th></th></tr></thead><tbody id="dlist"></tbody></table>
      <div class="row" style="margin-top:10px"><button class="b g s" id="dRe">다시 점검</button></div>
    </div>
  </section>

  <!-- 2. 자막 추출 -->
  <section class="panel" id="p-stt">
    <div class="card"><h2>영상에서 자막 추출 (Whisper, 로컬)</h2>
      <p class="d">영상의 말소리를 인식해 문장별 시작/끝 시간이 있는 SRT를 만듭니다. 첫 실행 시 모델 다운로드로 시간이 걸립니다.
      전문용어(JMAG 등)는 자주 틀리게 인식되니 힌트를 넣고, 결과는 반드시 직접 확인하세요.</p>
      <div class="row">
        <label>모델<select id="sModel"><option>large-v3</option><option>medium</option><option>small</option><option>base</option><option>tiny</option></select></label>
        <label>언어<input id="sLang" value="ko" style="min-width:60px;width:70px"></label>
        <label style="flex:1">용어 힌트<input id="sPrompt" value="JMAG, FEM, 자속밀도, 철손, 모터"></label>
      </div>
      <button class="b" id="bStt">자막 추출 시작</button>
    </div>
  </section>

  <!-- 3. 자막 편집·교정 -->
  <section class="panel" id="p-edit">
    <div class="card"><h2>자막 편집 · 교정</h2>
      <p class="d">시간별로 보거나 텍스트 전체로 보며 고칠 수 있습니다. 교정은 직접 하거나 AI 모델에 맡길 수 있고, AI가 바꾼 문장은 노란색으로 표시되어 하나씩 되돌릴 수 있습니다.
      글자수/초(CPS)는 <b>참고용 추정</b>입니다. 높을수록 합성 때 음성이 구간보다 길어질 가능성이 큽니다.</p>
      <div class="row">
        <label>작업 폴더 저장 이름<input id="eName" style="min-width:220px"></label>
        <button class="b" id="eSave">저장</button>
        <button class="b g" id="eImport">불러오기…</button>
        <button class="b g" id="eExpSrt">내보내기 .srt…</button>
        <button class="b g" id="eExpTxt">내보내기 .txt…</button>
        <input type="file" id="eImpIn" hidden>
      </div>
      <div class="row">
        <div class="seg" id="segView"><button data-v="time" class="on">시간별 보기</button><button data-v="text">텍스트 전체 보기</button></div>
        <div class="seg" id="segMode"><button data-m="manual" class="on">직접 수정</button><button data-m="ai">AI 교정</button></div>
        <span class="hint" id="eInfo"></span>
      </div>
      <div class="aibox" id="aiBox" style="display:none">
        <div class="row" style="margin-bottom:6px">
          <label>교정 방식<select id="aiMode">
            <option value="spell">맞춤법·띄어쓰기</option>
            <option value="pron">발음 변환 (숫자·단위·영어 -> 한글)</option>
            <option value="both">둘 다</option></select></label>
          <label>AI 모델<select id="aiModel">
            <optgroup label="Claude Code 구독 로그인 (API 키 불필요)">
            <option value="cli:claude-sonnet-5-5">Claude Code · Sonnet 5.5</option>
            <option value="cli:claude-opus-5-5">Claude Code · Opus 5.5</option>
            <option value="cli:claude-haiku-5-5">Claude Code · Haiku 5.5</option></optgroup>
          <optgroup label="Anthropic API (API 키 필요, 별도 과금)">
            <option value="claude-sonnet-5-5">Claude Sonnet 5.5 (균형)</option>
            <option value="claude-opus-5-5">Claude Opus 5.5 (정밀)</option>
            <option value="claude-haiku-5-5">Claude Haiku 5.5 (빠름·저렴)</option>
            <option value="claude-fable-5-2">Claude Fable 5.2</option></optgroup>
          <optgroup label="AI 없이 (오프라인)">
            <option value="rule">규칙 기반 · 숫자/단위/용어집만 한글로 (발음 변환 전용)</option></optgroup>
          <optgroup label="기타">
            <option value="hanspell">hanspell (네이버 맞춤법, 비공식·불안정)</option></optgroup></select></label>
          <label style="flex:1;min-width:240px">API 키 (Anthropic API 선택 시에만 · 서버 실행 중에만 메모리 보관)<input id="aiKey" type="password" placeholder="비워두면 환경변수 ANTHROPIC_API_KEY 사용"></label>
          <button class="b" id="aiRun">AI 교정 실행</button>
          <button class="b g" id="aiRevert" style="display:none">AI 수정 전부 되돌리기</button>
        </div>
        <div class="hint">맞춤법·띄어쓰기·오탈자만 고치고 문장은 다시 쓰지 않도록 지시합니다. 계정에 없는 모델을 고르면 오류가 납니다. 시간은 바뀌지 않습니다.<br>
          <b>발음 변환</b>: 10kW -> 십킬로와트, 10,028개 -> 만이십팔개, 57.773 -> 오십칠쩜칠칠삼, Nm -> 뉴톤미터, 2D -> 투디, FEM -> 에프이엠 처럼 TTS가 잘못 읽는 표기를 한글 읽기로 바꿉니다. 영상 자막으로도 같이 쓰면 화면 글자가 한글 읽기로 바뀌니, 합성용 SRT는 따로 저장해 쓰세요(되돌리기 가능). 자주 쓰는 용어는 작업 폴더의 <code>pron_dict.json</code> ({"JMAG": "제이맥"} 형식)에 적으면 항상 그 발음을 씁니다. 변환 결과는 반드시 훑어보세요.</div>
      </div>
      <div class="ed" id="vTime">
        <div style="overflow:auto;max-height:62vh">
          <table><thead><tr><th>#</th><th>시작</th><th>끝</th><th>문장</th><th>CPS</th><th></th></tr></thead><tbody id="etb"></tbody></table>
          <div class="row" style="margin-top:10px"><button class="b g s" id="eAdd">행 추가</button></div></div>
        <div class="vp"><video id="vp" controls></video></div>
      </div>
      <div id="vText" style="display:none">
        <div class="row"><button class="b g s" id="tCopy">전체 복사</button><button class="b g s" id="tPaste">클립보드에서 붙여넣기</button>
          <span class="hint" id="tInfo"></span></div>
        <textarea id="tArea" rows="18" placeholder="한 줄 = 한 자막. 여기에 대본을 붙여넣어도 됩니다."></textarea>
        <p class="hint">줄 수가 자막 수와 같으면 시간은 그대로 두고 문장만 바뀝니다. 줄 수가 다르면 전체 구간을 글자 수 비례로 다시 나눕니다(확인 창이 뜹니다).</p>
      </div>
    </div>
  </section>

  <!-- 4. 목소리 -->
  <section class="panel" id="p-voice">
    <div class="card"><h2>TTS 엔진 / 목소리</h2>
      <p class="d">무료와 유료를 구분해 두었습니다. 카드를 눌러 엔진을 고르고, 목소리를 불러와 미리 들어보세요.</p>
      <div class="grp"><span class="tag f">무료</span>결제 없이 사용</div>
      <div class="engs" id="engFree"></div>
      <div class="grp"><span class="tag p">유료</span>결제 계정/API 키 필요</div>
      <div class="engs" id="engPaid"></div>
      <p class="hint">OpenAI TTS는 공식 문서상 사용 중단 예정(2027-01-06 종료)이라 넣지 않았습니다.</p>
    </div>
    <div class="card"><h2 id="vTitle">목소리 설정</h2>
      <div class="row">
        <button class="b g" id="vLoad">목소리 불러오기</button>
        <label style="flex:1;min-width:260px">목소리<select id="vVoice"><option value="">(기본값)</option></select></label>
        <label>말속도 <span id="vRateV">1.00</span><input id="vRate" type="range" min="0.6" max="1.6" step="0.05" value="1" style="min-width:140px;padding:0"></label>
      </div>
      <div class="row" id="pRow" style="display:none"><label style="flex:1">Piper 모델(.onnx) 전체 경로 (위 목록보다 우선)<input id="vPiper" placeholder="/Users/me/piper_voices/ko_KR/ko_KR-kss-medium.onnx" value="/Users/jakallee/piper_voices/ko_KR/ko_KR-kss-medium.onnx"></label></div>
      <div class="row" id="gRow" style="display:none"><label style="flex:1">Google 인증 JSON 경로<input id="vCred" placeholder="/Users/me/keys/service-account.json"></label></div>
      <div class="row"><label style="flex:1">미리듣기 문장<input id="vText2" value="안녕하세요. 오늘은 모터 해석 결과를 소개하겠습니다."></label>
        <button class="b" id="vPlay">미리듣기</button></div>
      <audio id="au" controls style="width:100%;display:none"></audio>
    </div>
  </section>

  <!-- 5. 합성 -->
  <section class="panel" id="p-build">
    <div class="card"><h2>합성</h2>
      <p class="d">문장마다 TTS를 만들고, 그 길이에 맞게 영상 구간 속도를 조절해 이어 붙입니다. 영상 속도가 범위를 넘는 문장은
      결과 표에 표시됩니다. 그 문장만 자막에서 줄이거나 늘려 다시 합성하세요. 사용 중: <b id="bSum">-</b></p>
      <div class="row">
        <label>영상 최저 배속<input id="bMin" type="number" step="0.05" value="0.75" style="min-width:90px;width:100px"></label>
        <label>영상 최고 배속<input id="bMax" type="number" step="0.05" value="1.35" style="min-width:90px;width:100px"></label>
        <label>문장 뒤 여유(초)<input id="bPad" type="number" step="0.05" value="0.15" style="min-width:90px;width:100px"></label>
        <label>FPS<input id="bFps" type="number" value="30" style="min-width:70px;width:80px"></label>
        <label>출력 파일<input id="bOut" value="narrated.mp4"></label>
      </div>
      <div class="row"><button class="b" id="bGo">합성 시작</button><button class="b r" id="bCancel" style="display:none">중지</button></div>
    </div>
    <div id="resWrap" style="display:none">
      <div class="card"><h2>문장별 결과</h2>
        <table><thead><tr><th>#</th><th>원본</th><th>음성</th><th>배속</th><th style="width:170px">배속 위치</th><th>문장</th><th>상태</th></tr></thead><tbody id="rtb"></tbody></table></div>
      <div class="card"><h2>결과 영상</h2><video id="rv" controls></video>
        <div style="margin-top:10px"><button class="b" id="dl">저장…</button></div></div>
    </div>
  </section>

  <!-- 6. 음성파일 합성 -->
  <section class="panel" id="p-mux">
    <div class="card"><h2>음성 파일(mp3 등) + 영상(mp4) 합성</h2>
      <p class="d">이미 만들어 둔 음성 파일을 영상에 입히는 메뉴입니다. TTS나 자막은 쓰지 않습니다.</p>
      <div class="row">
        <label style="flex:1;min-width:240px">영상<select id="mxVideo"></select></label>
        <label style="flex:1;min-width:240px">음성 파일<select id="mxAudio"></select></label>
        <button class="b g" id="mxUp">음성 파일 불러오기…</button>
        <input type="file" id="mxUpIn" accept=".mp3,.wav,.m4a,audio/*" hidden>
      </div>
      <div class="hint" id="mxInfo" style="margin-bottom:10px"></div>
      <audio id="mxAu" controls style="width:100%;display:none;margin-bottom:12px"></audio>
      <h3>길이가 다를 때</h3>
      <div class="radios">
        <label><input type="radio" name="mxMode" value="audio" checked><span>음성 기준 (권장)<small>음성이 영상보다 길면 마지막 화면을 멈춰 줍니다. 짧으면 나머지는 무음.</small></span></label>
        <label><input type="radio" name="mxMode" value="video"><span>영상 기준<small>결과 길이 = 영상 길이. 음성이 길면 뒤쪽이 잘립니다.</small></span></label>
        <label><input type="radio" name="mxMode" value="stretch"><span>영상 속도를 음성에 맞춤<small>영상 전체를 빠르게/느리게. 0.5~2배를 넘으면 화면이 어색합니다. 이 모드는 원본 소리를 쓰지 않습니다.</small></span></label>
      </div>
      <div class="row" style="margin-top:14px">
        <label>음성 시작 지연(초, 음수면 앞부분 자름)<input id="mxOff" type="number" step="0.1" value="0" style="min-width:90px;width:120px"></label>
        <label>영상 원본 소리<select id="mxOrig"><option value="mute">없앰</option><option value="mix">섞기</option></select></label>
        <label>원본 볼륨 <span id="mxVolV">0.30</span><input id="mxVol" type="range" min="0" max="1" step="0.05" value="0.3" style="min-width:140px;padding:0"></label>
        <label>출력 파일<input id="mxOut" value="muxed.mp4"></label>
      </div>
      <button class="b" id="mxGo">합성 시작</button>
    </div>
    <div class="card" id="mxRes" style="display:none"><h2>결과 영상</h2><video id="mxRv" controls></video>
      <div style="margin-top:10px"><button class="b" id="mxDl">저장…</button></div></div>
  </section>

  </div>
  <div id="console"><div id="chead"><b>실행 로그</b><div class="prog"><i id="prog"></i></div><span id="ctog">접기</span></div><div id="log"></div></div>
</main></div>
<div id="toast"></div>
<script>
const T=document.querySelector('meta[name=tok]').content;
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const S={video:'',srt:'',voice:'',engine:'edge',files:[],cues:[],view:'time',mode:'manual',dmap:{},lastBuild:'',lastMux:''};
const TITLES={files:'파일',stt:'자막 추출',edit:'자막 편집 · 교정',voice:'목소리 선택',build:'합성',mux:'음성파일 합성'};
const VID=['mp4','mov','mkv','webm','avi'], AUD=['mp3','wav','m4a'];
const mu=n=>'/media/'+encodeURIComponent(n)+'?t='+encodeURIComponent(T);
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
async function api(path,opt={}){const r=await fetch(path,{...opt,headers:{'X-Token':T,'Content-Type':'application/json',...(opt.headers||{})}});return r.json();}
let toastT=null;
function toast(m,ms){const t=$('#toast');t.textContent=m;t.classList.add('on');clearTimeout(toastT);toastT=setTimeout(()=>t.classList.remove('on'),ms||2600);}
function go(p){$$('#nav button').forEach(b=>b.classList.toggle('on',b.dataset.p===p));$$('.panel').forEach(x=>x.classList.toggle('on',x.id==='p-'+p));$('#title').textContent=TITLES[p];
  if(p==='build')$('#bSum').textContent=engLabel();}
$$('#nav button').forEach(b=>b.onclick=()=>{if(S.view==='text'&&$('#p-edit').classList.contains('on')&&b.dataset.p!=='edit'){if(!applyText())return;}go(b.dataset.p);});
function fsz(n){return n>1e6?(n/1e6).toFixed(1)+' MB':Math.max(1,Math.round(n/1e3))+' KB';}
const ENG=[
 {id:'edge',grp:'free',name:'edge-tts',tags:['인터넷 필요','비공식'],dep:'edge_tts',pip:'edge-tts',desc:'Microsoft Edge 읽어주기 음성. 한국어 신경망 음성(선희, 인준 등). 서비스 정책이 바뀌면 막힐 수 있습니다.'},
 {id:'macsay',grp:'free',name:'macOS 내장 음성',tags:['오프라인','macOS 전용'],dep:'say',pip:null,desc:'Yuna 등 시스템 한국어 음성. Siri 음성은 목록에 안 나오므로 [시스템 기본 음성]을 고르세요(시스템 설정의 말하기 음성을 그대로 사용). 목소리가 없으면 macOS 설정의 음성 항목에서 한국어 음성을 내려받아야 할 수 있습니다.'},
 {id:'piper',grp:'free',name:'Piper (로컬 모델)',tags:['오프라인','모델 파일 필요'],dep:'piper',pip:'piper-tts',desc:'내려받은 .onnx 한국어 모델(예: ko_KR-kss-medium)을 씁니다. ~/piper_voices 폴더(또는 환경변수 PIPER_VOICES_DIR) 아래를 자동으로 찾습니다.'},
 {id:'voicebox',grp:'free',name:'Voicebox (내 목소리)',tags:['로컬','내 음성 클로닝','Voicebox 앱 실행 필요'],dep:null,pip:null,desc:'Voicebox 앱(127.0.0.1:17493)에서 만든 내 음성 프로필로 합성합니다. 앱을 켜 두고 [목소리 목록 불러오기]에서 프로필을 고르세요. 말속도 조절은 무시되고, 싱크는 영상 배속으로 맞춥니다. 한국어는 Voicebox 앱에서 Qwen3-TTS 등 한국어 지원 모델로 만든 프로필이어야 합니다. 서버 주소를 바꾸려면 환경변수 VOICEBOX_URL.'},
 {id:'gtts',grp:'free',name:'gTTS',tags:['인터넷 필요','비공식','음성 1개'],dep:'gtts',pip:'gTTS',desc:'Google 번역 음성. 목소리 선택과 말속도 조절이 안 되고 억양이 단조롭습니다.'},
 {id:'dummy',grp:'free',name:'테스트(사인파)',tags:['테스트용'],dep:null,pip:null,desc:'사람 목소리가 아닌 사인파. 영상 배속이 어떻게 나올지 미리 볼 때만 쓰세요.'},
 {id:'google',grp:'paid',name:'Google Cloud TTS',tags:['월 무료 한도 후 과금','결제 계정 필요','JSON 키 필요'],dep:'google.cloud.texttospeech',pip:'google-cloud-texttospeech',desc:'Standard/WaveNet/Neural2 등. 음성 종류마다 단가와 무료 한도가 다르니 요금 페이지를 확인하세요.'}
];
const engOf=id=>ENG.find(e=>e.id===id);
const engLabel=()=>engOf(S.engine).name+(S.voice?' / '+S.voice.split('/').pop():'');
function summary(){$('#curV').textContent=S.video||'-';$('#curS').textContent=S.srt||'-';$('#curVo').textContent=engLabel();$('#bSum').textContent=engLabel();}
/* ---------- 저장/불러오기 대화상자 ---------- */
async function saveAs(name,src,mime,desc,ext){
  if(window.showSaveFilePicker){
    try{
      const h=await window.showSaveFilePicker({suggestedName:name,types:[{description:desc,accept:{[mime]:['.'+ext]}}]});
      const w=await h.createWritable();
      if(typeof src==='string'){const r=await fetch(src);await r.body.pipeTo(w);}else{await w.write(src);await w.close();}
      toast('저장됨: '+h.name);return;
    }catch(e){if(e&&e.name==='AbortError')return;console.warn(e);}
  }
  const a=document.createElement('a');
  a.href=typeof src==='string'?src+'&dl=1':URL.createObjectURL(src);a.download=name;document.body.appendChild(a);a.click();a.remove();
  toast('이 브라우저는 저장 위치 창을 지원하지 않아 다운로드 폴더로 저장했습니다. 위치를 고르려면 Chrome/Edge를 쓰거나 브라우저 설정의 "다운로드 전에 저장 위치 확인"을 켜세요.',7000);
}
/* ---------- 업로드 / 파일 ---------- */
function uploadFile(f){return new Promise(res=>{const x=new XMLHttpRequest();x.open('POST','/api/upload');
  x.setRequestHeader('X-Token',T);x.setRequestHeader('X-Filename',encodeURIComponent(f.name));
  const bar=$('#upbar');bar.style.display='block';
  x.upload.onprogress=e=>{bar.firstChild.style.width=(e.loaded/e.total*100)+'%';};
  x.onload=()=>{bar.style.display='none';let r={};try{r=JSON.parse(x.responseText);}catch(e){r={error:'응답 오류'};}
    if(r.error){toast(r.error);res(null);return;}res(r.name);};
  x.onerror=()=>{bar.style.display='none';toast('업로드 실패');res(null);};
  x.send(f);});}
async function uploadMany(files){for(const f of [...files]){const n=await uploadFile(f);if(!n)continue;toast('업로드 완료: '+n);
  const ext=n.split('.').pop().toLowerCase();await refresh();
  if(ext==='srt'||ext==='vtt')await setSrt(n);else if(VID.includes(ext)){S.video=n;$('#vp').src=mu(n);summary();syncSelects();}}}
async function refresh(){const r=await api('/api/files');S.files=r.files||[];
  const kind=e=>VID.includes(e)?['v','영상']:(e==='srt'||e==='vtt')?['t','자막']:e==='txt'?['t','텍스트']:['a','음성'];
  $('#flist').innerHTML=S.files.map(f=>{const k=kind(f.ext);return `<tr class="cl"><td><input type="checkbox" class="fck" data-n="${esc(f.name)}"></td>
   <td>${esc(f.name)}</td><td>${fsz(f.size)}</td><td><span class="tag ${k[0]}">${k[1]}</span></td>
   <td>${VID.includes(f.ext)?`<button class="b s g" data-vsel="${esc(f.name)}">영상으로 선택</button>`:(f.ext==='srt'||f.ext==='vtt')?`<button class="b s g" data-ssel="${esc(f.name)}">자막으로 선택</button>`:''}</td></tr>`;}).join('')
   ||'<tr><td colspan="5" class="hint">파일이 없습니다.</td></tr>';
  $('#fInfo').textContent=S.files.length+'개 파일, '+fsz(S.files.reduce((a,f)=>a+f.size,0));
  $$('[data-vsel]').forEach(b=>b.onclick=()=>{S.video=b.dataset.vsel;summary();$('#vp').src=mu(S.video);syncSelects();toast('영상 선택: '+S.video);});
  $$('[data-ssel]').forEach(b=>b.onclick=()=>{setSrt(b.dataset.ssel);toast('자막 선택: '+b.dataset.ssel);});
  if(S.video&&!S.files.some(f=>f.name===S.video)){S.video='';$('#vp').removeAttribute('src');}
  if(!S.video){const v=S.files.find(f=>VID.includes(f.ext)&&!/^(narrated|final|muxed)/i.test(f.name)&&f.name!==$('#bOut').value);if(v){S.video=v.name;$('#vp').src=mu(v.name);}}
  syncSelects();summary();}
function syncSelects(){
  const fill=(sel,list,keep)=>{const el=$(sel);const cur=keep||el.value;el.innerHTML=list.map(f=>`<option value="${esc(f.name)}">${esc(f.name)}</option>`).join('')||'<option value="">(없음)</option>';
    if(list.some(f=>f.name===cur))el.value=cur;};
  fill('#mxVideo',S.files.filter(f=>VID.includes(f.ext)),S.video);
  fill('#mxAudio',S.files.filter(f=>AUD.includes(f.ext)));
  mxProbe();}
$('#fAll').onchange=e=>$$('.fck').forEach(c=>c.checked=e.target.checked);
$('#fRefresh').onclick=refresh;
async function delFiles(body,msg){if(!confirm(msg))return;const r=await api('/api/delete',{method:'POST',body:JSON.stringify(body)});
  if(r.error){toast(r.error);return;}toast(r.deleted+'개 삭제됨');$('#fAll').checked=false;
  const names=new Set(S.files.map(f=>f.name));await refresh();
  if(S.srt&&!S.files.some(f=>f.name===S.srt)){S.srt='';S.cues=[];$('#eName').value='';render();summary();}}
$('#fDelSel').onclick=()=>{const n=$$('.fck:checked').map(c=>c.dataset.n);if(!n.length){toast('삭제할 파일을 체크하세요');return;}
  delFiles({names:n},n.length+'개 파일을 삭제합니다.\n되돌릴 수 없습니다.\n\n'+n.slice(0,8).join('\n')+(n.length>8?'\n...':''));};
$('#fDelAll').onclick=()=>{if(!S.files.length){toast('지울 파일이 없습니다');return;}
  delFiles({all:true},'작업 폴더의 모든 파일('+S.files.length+'개)을 삭제합니다.\n되돌릴 수 없습니다. 계속할까요?');};
const drop=$('#drop');drop.onclick=()=>$('#fin').click();$('#fin').onchange=e=>{uploadMany(e.target.files);e.target.value='';};
['dragover','dragenter'].forEach(ev=>drop.addEventListener(ev,e=>{e.preventDefault();drop.classList.add('over');}));
['dragleave','drop'].forEach(ev=>drop.addEventListener(ev,e=>{e.preventDefault();drop.classList.remove('over');}));
drop.addEventListener('drop',e=>uploadMany(e.dataTransfer.files));
/* ---------- 환경 점검 ---------- */
const DLAB={ffmpeg:['ffmpeg','영상/음성 처리 (필수)'],ffprobe:['ffprobe','길이 측정 (필수)'],faster_whisper:['faster-whisper','2. 자막 추출'],
 anthropic:['anthropic','3. AI 교정 (Claude)'],edge_tts:['edge-tts','4. 무료 TTS'],gtts:['gTTS','4. 무료 TTS'],piper:['piper-tts','4. 무료 TTS (로컬 Piper)'],
 'google.cloud.texttospeech':['google-cloud-texttospeech','4. 유료 TTS (Google)'],say:['say (macOS)','4. 무료 TTS (내장 음성)']};
async function doctor(){const r=await api('/api/doctor');if(r.error){$('#pyPath').textContent='점검 실패: '+r.error;return;}
  $('#pyPath').textContent='이 도구가 쓰는 파이썬: '+r.python;S.dmap={};r.items.forEach(i=>S.dmap[i.id]=i);
  $('#dlist').innerHTML=r.items.map(i=>{const l=DLAB[i.id]||[i.id,''];return `<tr><td>${esc(l[0])}</td><td>${esc(l[1])}</td>
   <td><span class="tag ${i.ok?'f':'p'}">${i.ok?'준비됨':'없음'}</span></td>
   <td>${!i.ok&&i.pip?`<button class="b s g" data-pip="${esc(i.pip)}">설치</button>`:''}</td></tr>`;}).join('');
  $$('[data-pip]').forEach(b=>b.onclick=async()=>{const r=await runJob('pip',{pkg:b.dataset.pip});if(r&&r.ok){toast('설치 완료');}doctor();});
  renderEngines();}
$('#dRe').onclick=doctor;
/* ---------- 로그/작업 ---------- */
let cur=null;
function setBusy(b,label){const c=$('#state');c.textContent=b?(label||'실행 중'):'대기';c.classList.toggle('busy',b);
  $$('button.b').forEach(x=>{x.disabled=b&&x.id!=='bCancel';});$('#bCancel').style.display=b?'inline-block':'none';}
function logAdd(t,cls){const l=$('#log');const d=document.createElement('div');if(cls)d.className=cls;
  else if(/LONG|\^\^|경고|SHORT|주의/.test(t))d.className='w';else if(/Traceback|오류|실패|Error|error/.test(t))d.className='err';
  d.textContent=t;l.appendChild(d);l.scrollTop=l.scrollHeight;}
$('#chead').onclick=()=>{const c=$('#console');c.classList.toggle('min');$('#ctog').textContent=c.classList.contains('min')?'펼치기':'접기';};
async function runJob(cmd,params){
  if(cur){toast('이미 실행 중입니다');return null;}
  $('#log').innerHTML='';$('#prog').style.width='0';$('#console').classList.remove('min');$('#ctog').textContent='접기';
  setBusy(true,cmd+' 실행 중');
  const r=await api('/api/run',{method:'POST',body:JSON.stringify({cmd,params})});
  if(r.error){logAdd('오류: '+r.error,'err');setBusy(false);return null;}
  cur=r.job;let from=0;const lines=[];
  for(;;){const j=await api('/api/job?id='+cur+'&from='+from);
    (j.lines||[]).forEach(l=>{lines.push(l);const m=l.match(/^진행 (\d+)\/(\d+)/);
      if(m){$('#prog').style.width=(m[1]/m[2]*100)+'%';}logAdd(l);});from=j.n;
    if(j.status!=='running'){const ok=j.status==='done';cur=null;setBusy(false);
      logAdd(ok?'-- 완료 --':'-- '+(j.status==='cancelled'?'중지됨':'실패 (코드 '+j.code+')')+' --',ok?'ok':'err');
      if(ok)$('#prog').style.width='100%';return{ok,lines};}
    await new Promise(r=>setTimeout(r,500));}}
$('#bCancel').onclick=()=>{if(cur)api('/api/cancel',{method:'POST',body:JSON.stringify({id:cur})});};
/* ---------- 2. 자막 추출 ---------- */
$('#bStt').onclick=async()=>{if(!S.video){toast('먼저 영상을 선택하세요');go('files');return;}
  const r=await runJob('transcribe',{video:S.video,model:$('#sModel').value,lang:$('#sLang').value,prompt:$('#sPrompt').value});
  if(r&&r.ok){await refresh();await setSrt(S.video.replace(/\.[^.]+$/,'')+'.srt');go('edit');}};
/* ---------- 3. 자막 편집/교정 ---------- */
function ts(s){const m=String(s).match(/(\d+):(\d+):(\d+)[,.](\d+)/);return m?(+m[1])*3600+(+m[2])*60+(+m[3])+(+m[4].padEnd(3,'0').slice(0,3))/1000:0;}
function fmt(t){t=Math.max(0,t);let ms=Math.round(t*1000);const h=Math.floor(ms/3600000);ms-=h*3600000;const m=Math.floor(ms/60000);ms-=m*60000;const s=Math.floor(ms/1000);ms-=s*1000;
  const p=(n,w)=>String(n).padStart(w,'0');return p(h,2)+':'+p(m,2)+':'+p(s,2)+','+p(ms,3);}
function cpsOf(c){const t=c.text.replace(/\s/g,'').length;const d=Math.max(0.05,ts(c.end)-ts(c.start));return t/d;}
const srtText=()=>S.cues.map((c,i)=>(i+1)+'\n'+c.start+' --> '+c.end+'\n'+c.text+'\n').join('\n');
const plainText=()=>S.cues.map(c=>c.text).join('\n');
function render(){const tb=$('#etb');
  tb.innerHTML=S.cues.map((c,i)=>{const p=cpsOf(c);const k=p>9?'x':p>7?'w':'ok';const ch=c.orig!==undefined&&c.orig!==c.text;
  return `<tr class="cl${ch?' chg':''}" data-i="${i}"><td>${i+1}</td><td class="tm"><input data-f="start" value="${esc(c.start)}"></td>
  <td class="tm"><input data-f="end" value="${esc(c.end)}"></td>
  <td><input data-f="text" value="${esc(c.text)}">${ch?`<div class="orig">원문: <s>${esc(c.orig)}</s><button class="b s g" data-rv="${i}">되돌리기</button></div>`:''}</td>
  <td><span class="cps ${k}" title="공백 제외 글자수/초 (참고용)">${p.toFixed(1)}</span></td>
  <td><button class="b s r" data-del="${i}">삭제</button></td></tr>`;}).join('')
  ||'<tr><td colspan="6" class="hint">자막이 없습니다. 자막 추출, 불러오기, 또는 텍스트 전체 보기에서 대본 붙여넣기를 쓰세요.</td></tr>';
  const nchg=S.cues.filter(c=>c.orig!==undefined&&c.orig!==c.text).length;
  $('#eInfo').textContent=S.cues.length+'문장'+(nchg?' · AI 수정 '+nchg+'개':'');$('#aiRevert').style.display=nchg?'inline-block':'none';
  $$('#etb tr[data-i]').forEach(tr=>{const i=+tr.dataset.i;
    tr.querySelectorAll('input').forEach(inp=>{inp.oninput=()=>{S.cues[i][inp.dataset.f]=inp.value;
      const s=tr.querySelector('.cps');const p=cpsOf(S.cues[i]);s.textContent=p.toFixed(1);s.className='cps '+(p>9?'x':p>7?'w':'ok');};
      inp.onfocus=()=>{const v=$('#vp');if(v.src&&isFinite(v.duration)){v.currentTime=ts(S.cues[i].start);}};});});
  $$('[data-del]').forEach(b=>b.onclick=()=>{S.cues.splice(+b.dataset.del,1);render();});
  $$('[data-rv]').forEach(b=>b.onclick=()=>{const c=S.cues[+b.dataset.rv];c.text=c.orig;delete c.orig;render();});}
async function setSrt(name){S.srt=name;summary();$('#eName').value=name.replace(/\.[^.]+$/,'')+'.srt';const r=await api('/api/srt?name='+encodeURIComponent(name));
  if(r.error){toast('자막을 읽지 못했습니다: '+r.error,8000);logAdd('자막 읽기 오류: '+r.error,'err');return;}
  if(!r.cues.length)toast('자막 항목을 찾지 못했습니다. 시간 줄(00:00:01,000 --> ...)이 있는 SRT/VTT인지 확인하세요.',8000);S.cues=r.cues;if(S.view==='text')fillText();render();}
function fillText(){$('#tArea').value=plainText();tInfo();}
function tInfo(){const n=$('#tArea').value.split(/\r?\n/).map(s=>s.trim()).filter(Boolean).length;
  const el=$('#tInfo');el.textContent='줄 '+n+' / 자막 '+S.cues.length+(n!==S.cues.length?' (다르면 시간을 다시 나눕니다)':'');el.style.color=n!==S.cues.length?'#d97706':'';}
$('#tArea').oninput=tInfo;
function applyText(){
  const lines=$('#tArea').value.split(/\r?\n/).map(s=>s.trim()).filter(Boolean);
  if(!lines.length){if(S.cues.length&&!confirm('텍스트가 비어 있습니다. 모든 자막을 지울까요?'))return false;S.cues=[];render();return true;}
  if(lines.length===S.cues.length){lines.forEach((t,i)=>{S.cues[i].text=t;});render();return true;}
  if(S.cues.length&&!confirm('줄 수가 달라졌습니다 ('+S.cues.length+'줄 → '+lines.length+'줄).\n전체 구간을 글자 수에 비례해 시간을 다시 나눕니다. 계속할까요?'))return false;
  let t0=0,t1;
  if(S.cues.length){t0=ts(S.cues[0].start);t1=ts(S.cues[S.cues.length-1].end);}
  else{const v=$('#vp');t1=(v&&isFinite(v.duration)&&v.duration>0)?v.duration:lines.length*3;}
  if(t1<=t0)t1=t0+lines.length*3;
  const w=lines.map(l=>Math.max(1,l.replace(/\s/g,'').length));const sum=w.reduce((a,b)=>a+b,0);let c=t0;
  S.cues=lines.map((l,i)=>{const d=(t1-t0)*w[i]/sum;const o={start:fmt(c),end:fmt(c+d),text:l};c+=d;return o;});
  if(!$('#eName').value)$('#eName').value='script.srt';render();return true;}
function setView(v){if(v===S.view)return;
  if(S.view==='text'&&!applyText())return;
  S.view=v;$$('#segView button').forEach(b=>b.classList.toggle('on',b.dataset.v===v));
  $('#vTime').style.display=v==='time'?'grid':'none';$('#vText').style.display=v==='text'?'block':'none';
  if(v==='text')fillText();}
$$('#segView button').forEach(b=>b.onclick=()=>setView(b.dataset.v));
$$('#segMode button').forEach(b=>b.onclick=()=>{S.mode=b.dataset.m;$$('#segMode button').forEach(x=>x.classList.toggle('on',x===b));
  $('#aiBox').style.display=S.mode==='ai'?'block':'none';});
$('#eAdd').onclick=()=>{const l=S.cues[S.cues.length-1];const st=l?l.end:'00:00:00,000';S.cues.push({start:st,end:st,text:''});render();};
$('#eSave').onclick=async()=>{if(S.view==='text'&&!applyText())return;let n=$('#eName').value.trim()||'script.srt';if(!n.toLowerCase().endsWith('.srt'))n=n.replace(/\.[^.]+$/,'')+'.srt';
  const keep=S.cues.map(({start,end,text})=>({start,end,text}));
  const r=await api('/api/srt',{method:'POST',body:JSON.stringify({name:n,cues:keep})});
  if(r.error){toast(r.error);return;}toast('작업 폴더에 저장됨: '+r.name+' ('+r.n+'문장)');S.srt=r.name;$('#eName').value=r.name;summary();refresh();};
$('#eImport').onclick=()=>$('#eImpIn').click();
$('#eImpIn').onchange=async e=>{const f=e.target.files[0];e.target.value='';if(!f)return;
  const ext=f.name.split('.').pop().toLowerCase();
  if(ext==='srt'||ext==='vtt'){const n=await uploadFile(f);if(n){await refresh();await setSrt(n);if(S.cues.length)toast('불러옴: '+n+' ('+S.cues.length+'문장)');}return;}
  if(ext!=='txt'){toast('.srt, .vtt, .txt 파일만 불러올 수 있습니다.',5000);return;}
  const text=await f.text();setView('text');if(S.view!=='text')return;$('#tArea').value=text;tInfo();
  $('#eName').value=f.name.replace(/\.[^.]+$/,'')+'.srt';toast('텍스트를 불러왔습니다. 보기 전환/저장 시 시간이 배분됩니다.');};
$('#eExpSrt').onclick=()=>{if(S.view==='text'&&!applyText())return;if(!S.cues.length){toast('내보낼 자막이 없습니다');return;}
  const n=($('#eName').value||'script.srt').replace(/\.[^.]+$/,'')+'.srt';
  saveAs(n,new Blob([srtText()],{type:'application/x-subrip'}),'application/x-subrip','SRT 자막','srt');};
$('#eExpTxt').onclick=()=>{if(S.view==='text'&&!applyText())return;if(!S.cues.length){toast('내보낼 자막이 없습니다');return;}
  const n=($('#eName').value||'script.srt').replace(/\.[^.]+$/,'')+'.txt';
  saveAs(n,new Blob([plainText()+'\n'],{type:'text/plain'}),'text/plain','텍스트','txt');};
$('#tCopy').onclick=async()=>{try{await navigator.clipboard.writeText($('#tArea').value);toast('복사됨');}catch(e){$('#tArea').select();document.execCommand('copy');toast('복사됨');}};
$('#tPaste').onclick=async()=>{try{const t=await navigator.clipboard.readText();$('#tArea').value=t;tInfo();}catch(e){toast('클립보드 읽기가 막혀 있습니다. 텍스트 칸에 직접 붙여넣기(Cmd/Ctrl+V) 하세요.',4000);}};
$('#aiRevert').onclick=()=>{S.cues.forEach(c=>{if(c.orig!==undefined){c.text=c.orig;delete c.orig;}});if(S.view==='text')fillText();render();};
$('#aiRun').onclick=async()=>{
  if(S.view==='text'&&!applyText())return;
  if(!S.cues.length){toast('교정할 자막이 없습니다');return;}
  const snap=S.cues.map(c=>({...c}));
  const w=await api('/api/srt',{method:'POST',body:JSON.stringify({name:'_tmp_edit.srt',cues:snap.map(({start,end,text})=>({start,end,text}))})});
  if(w.error){toast(w.error);return;}
  const sel=$('#aiModel').value;const cli=sel.startsWith('cli:');const backend=cli?'claude-cli':sel.startsWith('claude-')?'claude':sel;if(sel==='hanspell'&&$('#aiMode').value==='pron'){toast('hanspell은 맞춤법 전용입니다. 규칙 기반이나 Claude를 고르세요.',4000);return;}
  const model=cli?sel.slice(4):backend==='claude'?sel:undefined;
  const j=await runJob('check',{srt:'_tmp_edit.srt',backend,mode:$('#aiMode').value,model,api_key:backend==='claude'?$('#aiKey').value:''});
  if(!j||!j.ok)return;$('#aiKey').value='';
  const o=await api('/api/srt?name='+encodeURIComponent('_tmp_edit.checked.srt'));
  if(o.error){toast(o.error);return;}
  if(o.cues.length!==snap.length){toast('AI 결과의 문장 수가 달라 적용하지 않았습니다');return;}
  let n=0;S.cues=o.cues.map((c,i)=>{const p=snap[i];const nc={start:p.start,end:p.end,text:c.text};
    if(c.text!==p.text){nc.orig=p.orig!==undefined?p.orig:p.text;n++;}else if(p.orig!==undefined)nc.orig=p.orig;return nc;});
  if(S.view==='text')fillText();render();toast(n?('AI가 '+n+'개 문장을 고쳤습니다. 노란 줄을 확인하세요.'):'고칠 곳이 없습니다.');};
/* ---------- 4. 목소리 ---------- */
function renderEngines(){
  const card=e=>{const d=e.dep?S.dmap[e.dep]:null;const ok=!e.dep||(d&&d.ok);
   return `<div class="eng${S.engine===e.id?' on':''}" data-e="${e.id}"><b>${esc(e.name)}</b>
   <div class="tg">${e.tags.map(t=>`<span class="tag ${e.grp==='free'?'f':'p'}">${esc(t)}</span>`).join('')}
   ${e.dep&&d?`<span class="tag ${ok?'f':'a'}">${ok?'준비됨':(e.pip?'미설치':'이 컴퓨터에 없음')}</span>`:''}</div>
   <p>${esc(e.desc)}</p>${e.dep&&d&&!ok&&e.pip?`<button class="b s g" data-ip="${esc(e.pip)}">설치</button>`:''}</div>`;};
  $('#engFree').innerHTML=ENG.filter(e=>e.grp==='free').map(card).join('');
  $('#engPaid').innerHTML=ENG.filter(e=>e.grp==='paid').map(card).join('');
  $$('.eng').forEach(c=>c.onclick=ev=>{if(ev.target.closest('[data-ip]'))return;selEngine(c.dataset.e);});
  $$('[data-ip]').forEach(b=>b.onclick=async()=>{const r=await runJob('pip',{pkg:b.dataset.ip});if(r&&r.ok)toast('설치 완료');doctor();});}
function selEngine(id){S.engine=id;S.voice='';$('#vVoice').innerHTML='<option value="">(기본값)</option>';
  $('#gRow').style.display=id==='google'?'flex':'none';$('#pRow').style.display=id==='piper'?'flex':'none';$('#vTitle').textContent='목소리 설정 - '+engOf(id).name;renderEngines();summary();}
$('#vRate').oninput=e=>$('#vRateV').textContent=(+e.target.value).toFixed(2);
$('#vVoice').onchange=e=>{S.voice=e.target.value;summary();};
const gc=()=>S.engine==='google'?$('#vCred').value:'';
const curVoice=()=>S.engine==='piper'&&$('#vPiper').value.trim()?$('#vPiper').value.trim().replace(/^["']|["']$/g,''):S.voice;
$('#vLoad').onclick=async()=>{const r=await runJob('voices',{engine:S.engine,google_cred:gc()});
  if(r&&r.ok){const opts=r.lines.map(l=>l.trim().split(/\s+/)).filter(a=>a.length>=2&&/[A-Za-z\uAC00-\uD7A3]/.test(a[0]))
    .map(a=>{const name=a.slice(0,-1).join(' ');const lab=name.includes('/')?name.split('/').pop():name;return `<option value="${esc(name)}">${esc(lab)} (${esc(a[a.length-1])})</option>`;});
    $('#vVoice').innerHTML='<option value="">(기본값)</option>'+opts.join('');toast(opts.length+'개 목소리');}};
$('#vPlay').onclick=async()=>{const r=await runJob('sample',{engine:S.engine,voice:curVoice(),rate:$('#vRate').value,text:$('#vText2').value,google_cred:gc()});
  if(r&&r.ok){const a=$('#au');a.style.display='block';a.src=mu('sample_preview.mp3')+'&_='+Date.now();a.play();}};
/* ---------- 5. 합성 ---------- */
$('#bGo').onclick=async()=>{if(!S.video||!S.srt){toast('영상과 자막을 먼저 선택하세요');go('files');return;}
  const out=$('#bOut').value||'narrated.mp4';
  const r=await runJob('build',{video:S.video,srt:S.srt,engine:S.engine,voice:curVoice(),rate:$('#vRate').value,
    min_speed:$('#bMin').value,max_speed:$('#bMax').value,pad:$('#bPad').value,fps:$('#bFps').value,out,google_cred:gc()});
  if(!r)return;const rows=[];
  r.lines.forEach(l=>{const m=l.match(/^\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(.*)$/);
    if(m&&!/^\s*#/.test(l))rows.push({n:m[1],a:m[2],b:m[3],sp:+m[4],t:m[5],flag:''});
    else if(/\^\^\s+(LONG|SHORT)/.test(l)&&rows.length)rows[rows.length-1].flag=l.match(/(LONG|SHORT)/)[1];});
  const lo=+$('#bMin').value,hi=+$('#bMax').value,span=Math.max(hi,1.5)-Math.min(lo,0.5);
  const pos=v=>Math.min(100,Math.max(0,(v-Math.min(lo,0.5))/span*100));
  $('#rtb').innerHTML=rows.map(x=>`<tr><td>${x.n}</td><td>${x.a}s</td><td>${x.b}s</td><td>${x.sp.toFixed(2)}x</td>
   <td><div class="bar"><u style="left:${pos(lo)}%"></u><u style="left:${pos(hi)}%"></u><i style="left:${pos(x.sp)-2}%;width:8px"></i></div></td>
   <td>${esc(x.t)}</td><td><span class="st ${x.flag||'ok'}">${x.flag==='LONG'?'음성 김':x.flag==='SHORT'?'음성 짧음':'OK'}</span></td></tr>`).join('');
  if(r.ok){$('#resWrap').style.display='block';const o=out.toLowerCase().endsWith('.mp4')?out:out+'.mp4';S.lastBuild=o;
    $('#rv').src=mu(o)+'&_='+Date.now();refresh();}};
$('#dl').onclick=()=>S.lastBuild&&saveAs(S.lastBuild,mu(S.lastBuild),'video/mp4','MP4 영상','mp4');
/* ---------- 6. 음성파일 합성 ---------- */
async function mxProbe(){const v=$('#mxVideo').value,a=$('#mxAudio').value;const info=$('#mxInfo');let vd=null,ad=null;
  if(a){$('#mxAu').style.display='block';const src=mu(a);if(!$('#mxAu').src.includes(encodeURIComponent(a)))$('#mxAu').src=src;}else $('#mxAu').style.display='none';
  if(v){const r=await api('/api/probe?name='+encodeURIComponent(v));if(!r.error)vd=r;}
  if(a){const r=await api('/api/probe?name='+encodeURIComponent(a));if(!r.error)ad=r;}
  if(!vd||!ad){info.textContent=!v?'영상이 없습니다. 1. 파일에서 올리세요.':!a?'음성 파일이 없습니다. "음성 파일 불러오기"를 누르세요.':'';return;}
  const d=ad.duration-vd.duration;
  info.textContent='영상 '+vd.duration.toFixed(1)+'초 / 음성 '+ad.duration.toFixed(1)+'초 → '+(Math.abs(d)<0.3?'길이가 거의 같습니다.':d>0?'음성이 '+d.toFixed(1)+'초 깁니다.':'음성이 '+(-d).toFixed(1)+'초 짧습니다.')+(vd.has_audio?' (영상에 원본 소리 있음)':' (영상에 원본 소리 없음)');}
$('#mxVideo').onchange=mxProbe;$('#mxAudio').onchange=mxProbe;
$('#mxUp').onclick=()=>$('#mxUpIn').click();
$('#mxUpIn').onchange=async e=>{const f=e.target.files[0];e.target.value='';if(!f)return;const n=await uploadFile(f);
  if(n){await refresh();$('#mxAudio').value=n;mxProbe();toast('불러옴: '+n);}};
$('#mxVol').oninput=e=>$('#mxVolV').textContent=(+e.target.value).toFixed(2);
$('#mxGo').onclick=async()=>{const v=$('#mxVideo').value,a=$('#mxAudio').value;if(!v||!a){toast('영상과 음성 파일을 고르세요');return;}
  const out=($('#mxOut').value||'muxed.mp4');const o=out.toLowerCase().endsWith('.mp4')?out:out+'.mp4';
  const r=await runJob('mux',{video:v,audio:a,out:o,mode:document.querySelector('input[name=mxMode]:checked').value,
    orig:$('#mxOrig').value,orig_vol:$('#mxVol').value,offset:$('#mxOff').value});
  if(r&&r.ok){S.lastMux=o;$('#mxRes').style.display='block';$('#mxRv').src=mu(o)+'&_='+Date.now();refresh();}};
$('#mxDl').onclick=()=>S.lastMux&&saveAs(S.lastMux,mu(S.lastMux),'video/mp4','MP4 영상','mp4');
/* ---------- 시작 ---------- */
refresh();doctor();summary();selEngine('edge');
</script></body></html>
'''


def main():
    global WORK, PORT
    ap = argparse.ArgumentParser(description='narrate.py 웹 UI')
    ap.add_argument('--dir', default='narrate_work', help='작업 폴더')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--no-open', action='store_true')
    a = ap.parse_args()
    WORK = Path(a.dir).resolve()
    WORK.mkdir(parents=True, exist_ok=True)
    PORT = a.port
    srv = Server(('127.0.0.1', PORT), H)
    url = 'http://127.0.0.1:%d/' % PORT
    print('Narrate UI: %s\n작업 폴더: %s\n종료: Ctrl+C' % (url, WORK))
    if not a.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('\n종료')


if __name__ == '__main__':
    main()

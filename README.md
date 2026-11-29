# ai_voice_dubbing

화면 녹화 발표 영상(구글 Vids 등)에서 **내 목소리를 AI 내레이션(TTS)으로 바꾸고, 영상 길이에 맞게 싱크를 자동으로 맞춰 주는** 로컬 도구입니다.

구글 Vids의 AI 보이스오버는 장면 길이를 늘리기만 할 뿐 녹화된 화면과 싱크를 맞춰 주지 않습니다. 이 도구는 자막(큐) 단위로 음성을 만들고, 각 큐의 시간 구간에 맞도록 음성/영상 속도를 조절해 mp4로 합칩니다.

## 흐름
1. **자막 추출** - faster-whisper(Whisper)로 한국어 자막 생성 (또는 SRT/VTT 불러오기)
2. **편집·교정** - 시간별/전체 텍스트 보기, 직접 수정, AI 맞춤법 교정(Anthropic API / `claude` CLI / hanspell) 후 diff 확인
3. **목소리 선택** - 무료: edge-tts, macOS 내장(Yuna), gTTS, Piper(로컬) / 유료: Google Cloud TTS
4. **합성** - 큐별 TTS 생성 -> 무음 제거 -> 속도 보정(최소/최대 제한) -> 영상에 합성
5. **음성파일 합성** - 이미 있는 mp3/wav를 mp4에 입히기 (오디오/영상/늘이기 모드, 원본 소리 믹스, 오프셋)

## 파일
- `narrate.py` - CLI (`transcribe`, `check`, `voices`, `sample`, `build`, `doctor`, `mux`)
- `narrate_ui.py` - 메뉴형 웹 UI (표준 라이브러리 서버, 127.0.0.1 전용)

## 실행
    python narrate_ui.py          # 브라우저에서 http://127.0.0.1:8765/
    python narrate.py --help

필요: Python 3.9+, ffmpeg/ffprobe (PATH). 파일 저장/불러오기 대화상자는 Chrome/Edge에서 지원되고, 그 외 브라우저는 다운로드로 대체됩니다.

## 발음 변환 (숫자/단위/영어 -> 한글 읽기)
편집 메뉴의 AI 교정에서 **교정 방식**을 `발음 변환`/`둘 다`로 고르면 TTS가 잘 못 읽는 표기를 한글로 바꿉니다. 예: `10kW` -> 십킬로와트, `10,028개` -> 만이십팔개, `57.773` -> 오십칠쩜칠칠삼, `2D` -> 투디, `Nm` -> 뉴톤미터, `%` -> 퍼센트, `FEM` -> 에프이엠.
- Claude(구독 CLI/API)는 문맥까지 보고 영어 단어도 변환하고, 그 뒤 규칙 기반으로 남은 숫자/단위를 한 번 더 정리합니다.
- `규칙 기반` 백엔드는 AI 없이 오프라인으로 숫자/단위/용어집만 변환합니다.
- 자주 쓰는 용어는 작업 폴더의 `pron_dict.json`(`{"JMAG": "제이맥"}`)에 적으면 항상 그 발음을 씁니다.
- CLI: `python narrate.py check in.srt --backend rule --mode pron`
- 변환된 SRT를 영상 자막으로도 쓰면 화면 글자가 한글 읽기로 바뀌니 합성용 SRT는 따로 저장하세요.

## Voicebox 내 목소리로 더빙
[Voicebox](https://github.com/jamiepine/voicebox) 앱에서 만든 음성 프로필(내 목소리 클론)을 TTS 엔진으로 쓸 수 있습니다.
- Voicebox 앱을 켜 둔 상태에서 UI의 목소리 선택 > `Voicebox (내 목소리)` > 목소리 목록 불러오기 > 프로필 선택
- 기본 주소 `http://127.0.0.1:17493`, 바꾸려면 환경변수 `VOICEBOX_URL`. 언어는 기본 `ko` (`VOICEBOX_LANG`).
- 한국어는 프로필이 한국어를 지원하는 모델(예: Qwen3-TTS)로 만들어져 있어야 합니다.
- 동작이 이상하면 `python narrate.py voicebox-probe --generate` 출력으로 서버 응답 형식을 확인하세요.

## 자동 설치
없는 파이썬 모듈(faster-whisper, edge-tts, gTTS, piper-tts, anthropic, google-cloud-texttospeech 등)은 해당 기능을 처음 쓸 때 `pip`로 자동 설치됩니다. Piper 모델(`ko_KR-kss-medium`)도 없으면 Hugging Face(rhasspy/piper-voices)에서 약 63MB를 받아 `~/piper_voices`에 둡니다. 끄려면 `NARRATE_NO_AUTOINSTALL=1`.

## 참고 / 주의
- edge-tts, gTTS는 비공식 라이브러리라 서비스 정책이 바뀌면 막힐 수 있습니다.
- Google Cloud TTS는 `GOOGLE_APPLICATION_CREDENTIALS`(서비스 계정 JSON 키)가 필요하며 월 무료 한도 이후 과금됩니다.
- conda 환경에서 OpenMP 중복 오류(OMP Error #15)가 나면 venv를 쓰세요(macOS는 우회 변수를 자동 적용).
- Piper 음성 모델의 라이선스는 모델마다 다르니 상업 이용 전 확인하세요.
- 실제 Whisper/TTS 엔진 호출은 개발 환경에서 가짜 모듈로만 검증했습니다. 실사용 중 오류는 이슈로 남겨 주세요.

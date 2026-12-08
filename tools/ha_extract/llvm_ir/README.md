# controllerPid 한 tick의 메모리·출력 전이 추출

`controllerPid()`와 `controllerPidInit()`를 분석 경계로 지정하고, 그 안에서 호출되는
함수의 LLVM IR을 따라 **실행 가능한 전이 프로그램**을 추출한다. 기존
`ha_extract`의 mode/reset 패턴, 자동화 결과 JSON, 수동 PID 식을 사용하지 않는다.
애플리케이션 함수명과 필드명은 진단 표시일 뿐 분류 기준이 아니다.

## 실행

Linux x86-64, Python 3.10 이상, Clang/LLVM 18 및 GCC가 필요하다. 최초 검증 환경은
Python 3.12, Clang 18.1.3이다. 이 디렉터리에서:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run.py
```

`run.py`는 추출, 기본 2,000 tick 무작위 시퀀스를 포함한 원본 비교, 의미론·이름 변경·
코드 구조 변경 테스트를 실행한다. 불일치 또는 지원하지 않는 동작이 있으면 실패한다.
짧게 확인하려면 `--random-ticks 100`을 지정한다. 추출과 원본 비교만 실행하는 명령은
`.venv/bin/python verify.py --random-ticks 250`이다.

모든 생성물은 Git에서 제외한 `generated/`에 저장한다. 원본 펌웨어와 기존 추출기는
수정하지 않는다. 기존 `tools/ha_extract/tests` 및 `review`와 독립적이다.

## 무엇이 추출되는가

한 tick의 의미는 다음과 같다.

```text
(M_next, control_next) = F(M_old, control_old, setpoint, sensors, state, tick)
```

`M`은 도달하는 함수들이 참조하는 전역·static 메모리 전체다. 함수 안의 static 변수도
LLVM의 전역 저장 공간으로 표현되므로 `previous_mode`가 포함된다. 게인과 필터 설정도
메모리로 보존한다. 이것은 보수적인 전체 메모리 모델이며 최소 상태 변수 집합 추출은 아니다.
첫 초기값은 컴파일된 C 전역 초기화 데이터에서 읽어 `initial_memory.json`에 기록한다.
그 다음 초기화 함수는 C와 추출 모델에서 **각자 실행하여** 결과를 비교한다.

두 종류의 수식 산출물을 구분한다.

| 생성물 | 의미 |
|---|---|
| `transition.json` | 모든 도달 함수의 타입, 메모리 배치, 분기, SSA 연산, load/store, 호출, 반복을 담은 전이 프로그램 |
| `transition.equations.txt` | 같은 전이 프로그램의 텍스트 표현. 각 store는 순서 있는 메모리 갱신이고 각 branch의 Boolean 식은 guard |
| `*.equations.json` | 특정 검증 경로의 기호식 DAG, 해당 경로가 성립하는 guard, 순서 있는 메모리 갱신식 |
| `*.equations.txt` | 해당 경로 수식의 읽기용 표현. `read`는 항상 tick 시작 시 메모리를 가리킴 |
| `verification.json` | 시나리오, 비교 범위, tick 수, 의미론 테스트 결과와 구현 hash |
| `manifest.json`, `reference_build.json` | 소스·헤더 hash, 설정, 컴파일 명령, 관찰용 참조 빌드 설명 |

전체 전이 프로그램은 루프를 유지한다. 모든 경로를 나열한 단일 폐형식이나 최소 hybrid
automaton을 생성한다고 주장하지 않는다. 경로 수식은 그 guard가 모두 성립하는 입력·
이전 메모리에 대해 사용할 수 있으며, 다른 경로를 대표하지 않는다. 포인터 인자의 바인딩과
메모리 배치는 고정하고 이를 guard로 검사한다. 원래의 한 입력에만
맞춘 숫자 재생이 아니라, 새로운 입력과 이전 메모리에 재사용하는 테스트도 포함한다.

## 함수명이나 reset 패턴을 사용하지 않는 방법

1. `build.py`: CF2/PID source slice를 원본 `.c` 파일 그대로 포함해 Clang LLVM IR로 만든다.
   빌드할 파일, 진입/초기화 함수, 실험 입력 필드만 이 경계에서 명시한다.
2. `llvm_extract.py`: 진입점에서 직접 호출을 재귀적으로 따라간다. LLVM의 instruction
   종류와 ABI 타입 배치로 구조화된 JSON을 만든다. mode/reset/rate 이름은 검사하지 않는다.
3. `transition.py`: JSON만 읽어 독립적인 바이트 메모리에서 실행한다. 원본 제어 함수를
   호출하지 않는다. 모드 전환은 비교·분기·memcpy이고, reset은 일반 store의 효과다.
4. 기록 모드에서는 숫자 실행과 함께 이전 메모리·입력에 대한 기호식을 전달한다. 각 분기
   결과를 guard로 기록하고, 쓰기 순서를 유지한다. 별도 `replay_equations()`는 CFG를
   실행하지 않고 이 기호식만 평가해 같은 C 결과가 나오는지 확인한다.

외부 호출에는 명시적인 **표준 연산 의미**가 필요하다. `memcmp`, LLVM memcpy/fpclass/
minnum/maxnum과 표준 단정도 libm 함수를 지원한다. 이것은 Crazyflie 함수명 추정 규칙과
다르다. 본문도 의미 정의도 없는 외부 함수, 간접 호출, 지원하지 않는 instruction/type,
volatile/atomic 메모리를 조용히 무시하지 않고 거부한다.

## 검증 범위

원본 C에서 생성한 IR에 **전역 주소를 읽는 관찰 함수만 추가**해 native 참조 라이브러리를
빌드한다. 기존 제어 instruction, 분기, 메모리 쓰기는 바꾸지 않는다. 따라서 LLVM 프런트엔드
자체의 오역을 검증하는 비교는 아니다. 작은 일반 의미론 테스트의 참조는 독립적으로 GCC로
컴파일한다.

비교는 매 tick 후 전역·static 메모리와 네 인자 버퍼 전체를 **바이트 단위**로 수행한다.
현재 기본 빌드에는 33개 도달 함수, 49개 전역·static root와 4개 인자 버퍼가 있다.
control 출력뿐 아니라 PID 메모리, 필터 delay, 이전 모드, held output도 비교한다.
시나리오 사이에는 동일한 초기 스냅샷을 복원하지만, 시나리오 안에서는 상태를 연속 유지한다.
새 모드로 미리 호출해 reset을 없애는 warm-up은 없다.

포함하는 사례:

- 100/500 Hz 갱신 tick과 미갱신 tick, 초기 호출.
- Abs/Velocity/Disable 사이의 z축 9종 전환을 갱신/미갱신 tick에서 각각 비교.
- `velocity_body`만 변경, 동일 모드에서 목표값 변경, yaw 모드 변경.
- 모드 변경 시 계산 전 reset, 최종 추력 0에서 계산 후 reset, 반복 0 및 재시작.
- yaw wrapping, quaternion 명령, 포화, 필터 상태, 무작위 모드·입력 시퀀스.
- 적분값이 실제로 쌓인 뒤: 좌표계 flag만 바꾸면 유지되고, hold tick의 모드 변경이면
  즉시 0으로 초기화됨을 별도로 확인. 따라서 reset 검증이 0인 초기 메모리에만 의존하지 않는다.
- 모든 도달 애플리케이션 함수·전역 LLVM 기호를 무의미한 이름으로 바꿔 재추출·비교.
- reset 이름이 없는 helper, inline/early-return 형태, `-O0`/`-O1`, 포인터 alias,
  음수 GEP, phi를 포함하는 loop, 알 수 없는 외부 함수 거부.
- FILTER_ALL와 IMPROVED_BARO_Z_HOLD를 활성화한 별도 빌드.

## 적용 조건과 한계

- 명시한 호스트 source slice의 검증이다. ARM 실행, 전체 RTOS, commander/supervisor,
  추정기, 모터 mixer나 물리 기체의 모델은 포함하지 않는다.
- CF2/PID, 기본 FILTER_ALL=0 / IMPROVED_BARO_Z_HOLD=0을 고정한다. 변경 가능한 게인은
  저장 공간으로 모델에 남지만, 유효한 모든 튜닝 조합을 검사한 것은 아니다.
- 펌웨어 수치 연산에는 float32 반올림·정수 폭·cast를 반영한다. 표준 초월함수는 두 실행
  모두 호스트 libm을 사용하므로 libm 자체의 독립 검증은 아니다. signaling NaN, 모든 NaN
  payload, 모든 undefined/poison 동작에 대한 비트 동등성 주장은 하지 않는다.
- 유효한 입력과 초기화된 메모리에서 비교한다. 정의되지 않은 정수 변환/나눗셈, 잘못된
  메모리 접근, 미초기화 load는 실패한다. 한 호출당 instruction 상한을 넘으면 부분 결과를
  유효한 모델 결과로 반환하지 않는다.
- 실험 결과는 검사한 시퀀스에서의 일치다. 모든 가능한 입력·메모리에 대한 SMT/형식 증명,
  모든 분기 방문, 상태 최소화, CEGAR 또는 자동적인 물리 모드 의미 부여는 구현 범위 밖이다.

원본 펌웨어의 GPL-3.0 저작권·라이선스는 유지된다. 참조 라이브러리는 그 원본을 컴파일한다.

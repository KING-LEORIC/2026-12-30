# 명령행 인자(장치·폴더·에폭·모델 선택) 파싱 및 기본값 관리를 위함
import argparse

# 최적 검증 가중치 저장 시 이후 학습 갱신과의 참조 공유 방지를 위함
import copy

# 원본 전력 소비량 CSV 파일 행 단위 딕셔너리 파싱을 위함
import csv

# 날짜 유효성 검증, 분할 기준일 탐색, 일수 오프셋 계산을 위함
import datetime as dt

# 데이터 및 가중치 파일 무결성(SHA-256) 검증을 위함
import hashlib

# 비교 결과 및 최종 평가 지표의 JSON 직렬화·역직렬화를 위함
import json

# 유한값 검증, 원형 인코딩(2π), 부동소수점 근사 비교를 위함
import math

# 환경 변수(DEVICE, POWER_DIR) 조회를 위함
import os

# GPU/CPU 학습 구간 정밀 시간 측정을 위함
import time

# OS 독립적 파일 경로 조작 및 상대 경로 해석을 위함
from pathlib import Path

# 텐서 연산, 난수 고정, 체크포인트 입출력, 추론 모드 제어를 위함
import torch

# 미완성 TODO 식별 및 교시별 단계 진행 가드 연동을 위함
from lab import Need

# 신경망 모듈(RNN, LSTM, TransformerEncoderLayer, Linear) 구성을 위함
from torch import nn

"""
일별 전력 소비량(2006~2017) 시계열 기반 28일 입력·다음 날 예측 파이프라인 모듈.
원본 로드, 주기성 특성 생성, 슬라이딩 윈도우 구성, 모델 학습·복원, 최종 평가 흐름을 단일 파일로 통합.
"""

ROOT = Path(__file__).resolve().parent
N = 28
KINDS = ("rnn", "lstm", "transformer")
FEATURES = ["gwh_z", "weekday_sin", "weekday_cos"]


def read_series():
    """power.csv 로드 및 기간·연속성·양수 유효성 검증 후 날짜 목록과 float32 소비량 텐서 반환"""
    with (ROOT / "power.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    dates = [dt.date.fromisoformat(r["date"]) for r in rows]
    values = [float(r["gwh"]) for r in rows]
    # 전체 기간 및 총 일수 불일치 시 잘못된 데이터 학습 방지
    if (
        len(dates) != 4383
        or dates[0] != dt.date(2006, 1, 1)
        or dates[-1] != dt.date(2017, 12, 31)
    ):
        raise ValueError("공통 전력 자료 2006~2017년 4,383일을 확인하세요.")
    # 시계열 연속성 훼손(누락·중복·역순)으로 인한 윈도우 왜곡 차단
    if not all((b - a).days == 1 for a, b in zip(dates, dates[1:])):
        raise ValueError("날짜 누락, 중복 또는 정렬 오류")
    # 결측·무한대·비양수 이상치 유입에 따른 손실 발산 방지
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("일별 소비량을 확인하세요.")
    return dates, torch.tensor(values, dtype=torch.float32)


def features(dates, values, mean, std):
    """소비량 표준화 및 요일의 원형(sin/cos) 인코딩을 결합한 3차원 일별 특성 텐서 생성"""
    # BEGIN 20261230-A-01-01
    # 일요일(6)과 월요일(0) 간 인접성을 유지하고 dtype 일관성을 확보하기 위해 float32 라디안 각도로 변환
    phase = torch.tensor(
        [2 * math.pi * d.weekday() / 7 for d in dates], dtype=torch.float32
    )
    # END 20261230-A-01-01
    z = (torch.as_tensor(values, dtype=torch.float32) - mean) / std
    return torch.stack([z, phase.sin(), phase.cos()], dim=-1)


def windows(x, values):
    """과거 N일 입력 창 X와 대응하는 다음 날 실제 소비량 정답 y 생성"""
    # BEGIN 20261230-A-01-02
    # 정답 날짜 t의 정보 누수를 막기 위해 직전 N일 구간만 잘라 표본 축으로 적층
    X = torch.stack([x[t - N : t] for t in range(N, len(values))])
    # END 20261230-A-01-02
    # BEGIN 20261230-A-01-03
    # 입력 창 길이 N 확보 직후 시점부터 마지막 날까지 원본 단위 정답 정렬
    y = values[N:]
    # END 20261230-A-01-03
    return X, y


class Forecast(nn.Module):
    """RNN·LSTM·Transformer 계열 시퀀스 백본과 단일 시점 회귀 헤드를 캡슐화한 예측 모델"""

    def __init__(self, kind, width=32):
        """지정된 아키텍처 종류와 은닉 차원으로 특성 추출기 및 출력 선형층 초기화"""
        super().__init__()
        self.kind = kind
        # 동일 입력·출력 인터페이스 아래 세 가지 시퀀스 구조 비교를 위한 분기
        if kind == "rnn":
            self.body = nn.RNN(3, width, batch_first=True)
        elif kind == "lstm":
            self.body = nn.LSTM(3, width, batch_first=True)
        elif kind == "transformer":
            self.proj = nn.Linear(3, width)
            # 순서 정보가 없는 자기어텐션에 28일 내 상대 위치 정보 부여
            self.pos = nn.Parameter(torch.randn(1, N, width) * 0.02)
            self.body = nn.TransformerEncoderLayer(
                width, nhead=4, dim_feedforward=64, dropout=0.1, batch_first=True
            )
        else:
            raise ValueError(kind)
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        """입력 시퀀스 전체를 인코딩한 뒤 마지막 시점 은닉 상태에서 다음 날 표준화 값 예측"""
        # Transformer는 위치 임베딩 합산 후 단일 텐서 반환, RNN/LSTM은 (출력, 상태) 튜플 반환
        if self.kind == "transformer":
            h = self.body(self.proj(x) + self.pos)
        else:
            h, _ = self.body(x)
        return self.head(h[:, -1, :]).squeeze(-1)


def restore(ck):
    """체크포인트 전처리 계약 검증 후 가중치를 엄격 로드해 평가 모드 모델 반환"""
    # 학습 시점과 다른 통계·특성·창 크기·단위 조합으로 인한 오추론 방지
    if (
        not math.isfinite(ck["mean"])
        or not math.isfinite(ck["std"])
        or ck["features"] != FEATURES
        or ck["window"] != N
        or ck["unit"] != "GWh"
        or ck["std"] <= 0
    ):
        raise ValueError("전처리 계약이 다릅니다.")
    model = Forecast(ck["kind"], ck["width"])
    # 키 누락·불일치를 허용하지 않아 손상된 체크포인트 조기 차단
    model.load_state_dict(ck["state"], strict=True)
    model.eval()
    return model


def metrics(pred, truth):
    """동일 단위(GWh) 예측과 정답 간 MAE·RMSE 딕셔너리 계산"""
    error = pred - truth
    return {
        "mae": error.abs().mean().item(),
        "rmse": error.square().mean().sqrt().item(),
    }


def fit(kind, x, y, a, b, mean, std, device, epochs, out):
    """단일 모델 시드 고정 학습, 검증 MAE 기준 최적 가중치 보관 및 체크포인트 저장"""
    # 모델 간 공정 비교를 위한 초기화·배치 셔플 난수 재현성 확보
    torch.manual_seed(42)
    gen = torch.Generator().manual_seed(42)
    model = Forecast(kind).to(device)
    # 본격 학습 전 모델 내부 텐서 계산 및 출력 형태 사전 점검
    # - probe : 단계별 모델 구조 및 내부 연산 검증 함수
    from inspect_step import probe

    probe(kind, model, x[:16])
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    history, best = [], float("inf")
    # 비동기 CUDA 커널 실행을 동기화해 정확한 학습 시간 및 피크 메모리 계측
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        # 창 내부 시간 순서는 보존하고 완성된 훈련 표본 순서만 무작위 배치 분할
        for ids in torch.randperm(a, generator=gen).split(128):
            opt.zero_grad(set_to_none=True)
            pred_z = model(x[ids])
            # BEGIN 20261230-A-03-01
            # 단위 불일치 방지를 위해 정답도 훈련 통계로 표준화하고 역전파 가능한 스칼라 MAE 계산
            loss = nn.functional.l1_loss(pred_z, (y[ids] - mean) / std)
            # END 20261230-A-03-01
            loss.backward()
            # 순환·어텐션 신경망의 기울기 폭발 억제
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach() * len(ids)
        model.eval()
        # 검증 시 기울기 추적 비활성화로 메모리 절약 및 추론 속도 향상
        with torch.inference_mode():
            pred = model(x[a:b]) * std + mean
            score = metrics(pred, y[a:b])
        history.append(dict(epoch=epoch, train=total.item() / a * std, **score))
        # 검증 MAE 개선 시점에만 상태 딕셔너리 깊은 복사로 최적 가중치 보존
        if score["mae"] < best:
            best = score["mae"]
            ck = dict(
                kind=kind,
                epoch=epoch,
                width=32,
                window=N,
                features=FEATURES,
                mean=mean,
                std=std,
                unit="GWh",
                state=copy.deepcopy(model.state_dict()),
                validation=pred.cpu().clone(),
            )
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None
    torch.save(ck, out / (kind + ".pt"))
    return dict(
        kind=kind,
        history=history,
        epoch=ck["epoch"],
        seconds=seconds,
        params=sum(p.numel() for p in model.parameters()),
        peak=peak,
        predictions=ck["validation"].tolist(),
        **metrics(ck["validation"], y[a:b].cpu()),
    )


def train(device, epochs, out, kinds=KINDS):
    """후보 모델 일괄 학습, 최적 모델 CPU 복원 재현성 검증 및 무결성 해시 포함 scores.json 저장"""
    # 잘못된 실행 장치·에폭·중복 모델 설정으로 인한 무의미한 연산 조기 차단
    if device not in ("cpu", "cuda"):
        raise SystemExit("DEVICE는 cpu, cuda 또는 빈 값으로 지정하세요.")
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA를 확인하거나 --device cpu 로 실행하세요.")
    if epochs < 1:
        raise ValueError("epochs는 1 이상입니다.")
    if len(set(kinds)) != len(kinds):
        raise ValueError("동일한 모델을 두 번 선택할 수 없습니다.")
    # 기존 실험 산출물 덮어쓰기 및 평가·가중치 세트 혼선 방지
    if (out / "scores.json").exists() or (out / "test.json").exists():
        raise SystemExit(
            "이미 결과가 있는 폴더입니다. 재학습은 --out run4_new처럼 새 이름을 사용하세요."
        )
    # TF32 근사 연산 비활성화로 GPU 학습·CPU 복원 간 수치 편차 최소화
    torch.set_float32_matmul_precision("highest")
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    ds, raw = read_series()
    # 선택 모델 조합에 대응하는 교시 선행 과제 완료 여부 확인
    # - require : 실습 단계별 완료 상태 검증 함수
    from lab import require

    require(3 if "transformer" not in kinds else 4)
    v = ds.index(dt.date(2015, 1, 1))
    t = ds.index(dt.date(2017, 1, 1))
    # 검증·시험 미래 정보 누수 차단을 위해 훈련 구간에서만 정규화 통계 산출
    mean, std = raw[:v].mean().item(), raw[:v].std(unbiased=False).item()
    X, Y = windows(features(ds, raw, mean, std), raw)
    # 창 생성으로 앞 N일이 줄어든 인덱스에 맞춰 분할 경계 조정
    a, b = v - N, t - N
    x, y = X.to(device), Y.to(device)
    base = raw[v - 7 : t - 7]
    report = dict(
        device=torch.cuda.get_device_name() if device == "cuda" else "CPU",
        version=str(torch.__version__),
        sizes=[a, b - a, len(Y) - b],
        valid=raw[v:t].tolist(),
        baseline=dict(predictions=base.tolist(), **metrics(base, raw[v:t])),
        models=[],
    )
    out.mkdir(exist_ok=True, parents=True)
    for name in kinds:
        item = fit(name, x, y, a, b, mean, std, device, epochs, out)
        print(name, "검증 MAE", item["mae"], "최적 회차", item["epoch"], flush=True)
        report["models"].append(item)
    winner = min(report["models"], key=lambda m: m["mae"])["kind"]
    # 저장된 체크포인트를 CPU로 다시 로드해 학습 당시 검증 예측과의 수치 일치성 확인
    ck = torch.load(out / (winner + ".pt"), map_location="cpu", weights_only=True)
    net = restore(ck)
    with torch.inference_mode():
        reload_pred = net(X[a:b]) * std + mean
        delta = (reload_pred - ck["validation"]).abs().max().item()
        torch.testing.assert_close(reload_pred, ck["validation"], rtol=1e-5, atol=0.01)
    # 이후 최종 시험 시 데이터·가중치 변조 및 실행 혼선을 막기 위한 SHA-256 기록
    report.update(
        winner=winner,
        reload_max=delta,
        epochs=epochs,
        seed=42,
        batch=128,
        data_sha256=hashlib.sha256((ROOT / "power.csv").read_bytes()).hexdigest(),
        files={
            name + ".pt": hashlib.sha256(
                (out / (name + ".pt")).read_bytes()
            ).hexdigest()
            for name in kinds
        },
    )
    (out / "scores.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), "utf8"
    )
    print("검증 예측 복원 최대 차이", delta, "선정", winner, "저장", out)
    if set(kinds) == set(KINDS):
        print("선정 근거를 확인한 뒤 5교시에서 같은 폴더로 --final을 한 번 실행하세요.")
    else:
        print("모든 후보를 비교하려면 4교시에서 세 모델을 새 폴더에 학습하세요.")


@torch.inference_mode()
def final(out):
    """검증 MAE 기준 최종 선정 모델의 무결성 확인 후 시험 구간 단 1회 평가 및 기준선 대비 개선율 저장"""
    # 최종 평가 진입 전 5교시 선행 조건 확인
    # - require : 실습 단계별 완료 상태 검증 함수
    from lab import require

    require(5)
    # 시험셋 반복 열람으로 인한 과적합 및 사후 선택 편향 방지
    if (out / "test.json").exists():
        raise SystemExit("이미 시험한 실행입니다. 결과는 test.json에서 확인하세요.")
    report = json.loads((out / "scores.json").read_text("utf8"))
    rows = report["models"]
    # 일부 후보만 학습한 중간 실행 결과로 최종 평가 진행 차단
    if {row["kind"] for row in rows} != set(KINDS):
        raise SystemExit("4교시 세 모델을 모두 학습한 run4를 지정하세요.")
    # BEGIN 20261230-A-05-01
    # 시험셋 열람 전 검증 MAE 최저 모델을 최종 후보로 확정
    winner = min(rows, key=lambda row: row["mae"])["kind"]
    # END 20261230-A-05-01
    # 저장된 선정 모델·데이터·가중치 해시 불일치 시 최종 평가 중단
    if winner != report["winner"]:
        raise ValueError("검증 MAE로 선택한 모델과 저장된 모델이 다릅니다.")
    if (
        hashlib.sha256((ROOT / "power.csv").read_bytes()).hexdigest()
        != report["data_sha256"]
    ):
        raise ValueError("훈련 당시의 전력 자료와 다릅니다.")
    if (
        hashlib.sha256((out / (winner + ".pt")).read_bytes()).hexdigest()
        != report["files"][winner + ".pt"]
    ):
        raise ValueError("선택한 가중치의 SHA-256이 다릅니다.")
    val = next(row for row in rows if row["kind"] == winner)
    residuals = torch.tensor(report["valid"]) - torch.tensor(val["predictions"])
    worst = int(residuals.abs().argmax())
    if (
        not 0 <= worst < len(residuals)
        or residuals[worst].abs() != residuals.abs().max()
    ):
        raise ValueError("731개 검증 잔차 중 절댓값이 가장 큰 날을 다시 찾으세요.")
    worst_day = dt.date(2015, 1, 1) + dt.timedelta(days=worst)
    print(
        "검증 최대 절대 오차의 날짜",
        worst_day,
        "잔차",
        round(float(residuals[worst]), 3),
        "GWh",
    )
    for row in rows:
        print(
            row["kind"],
            "검증 MAE",
            round(row["mae"], 3),
            "피크 MiB",
            row["peak"],
            "시간",
            round(row["seconds"], 3),
        )
    ck = torch.load(out / (winner + ".pt"), map_location="cpu", weights_only=True)
    net = restore(ck)
    dates, raw = read_series()
    v = dates.index(dt.date(2015, 1, 1))
    t = dates.index(dt.date(2017, 1, 1))
    X, Y = windows(features(dates, raw, ck["mean"], ck["std"]), raw)
    # 시험셋 평가 직전 검증 구간 복원 오차를 재확인해 파이프라인 정합성 보장
    pred = net(X[v - N : t - N]) * ck["std"] + ck["mean"]
    torch.testing.assert_close(pred, ck["validation"], rtol=1e-5, atol=0.01)
    delta = (pred - ck["validation"]).abs().max().item()
    test = net(X[t - N :]) * ck["std"] + ck["mean"]
    truth = Y[t - N :]
    # BEGIN 20261230-A-05-02
    # 시험 기간 각 일자의 7일 전 실측값(2016-12-25 ~ 2017-12-24)을 동일 요일 기준선으로 정렬
    baseline = raw[t - 7 : -7]
    # END 20261230-A-05-02
    diff = test - truth
    # BEGIN 20261230-A-05-03
    # 양·음 오차 상쇄 방지를 위해 절댓값 평균을 Python 실수형 MAE로 산출
    mae = diff.abs().mean().item()
    # END 20261230-A-05-03
    # BEGIN 20261230-A-05-04
    # 큰 오차에 가중치를 부여하는 RMSE를 동일 단위(GWh) 실수로 산출
    rmse = diff.square().mean().sqrt().item()
    # END 20261230-A-05-04
    measured = dict(mae=mae, rmse=rmse)
    # 직접 구현한 지표와 기준 metrics 함수 간 부동소수점 오차 범위 내 일치 검증
    for key, reference in metrics(test, truth).items():
        if not math.isclose(measured[key], reference, rel_tol=1e-6, abs_tol=1e-5):
            raise ValueError(
                f"{key.upper()} 계산을 확인하세요. 시험 구간의 단위는 GWh입니다."
            )
    # 단순 길이 일치가 아닌 실제 날짜 기준 7일 전 실측값 정렬 여부 대조
    by_date = dict(zip(dates, raw))
    reference = torch.stack([by_date[day - dt.timedelta(days=7)] for day in dates[t:]])
    if baseline.shape != truth.shape or not torch.equal(baseline, reference):
        raise ValueError(
            "기준선은 각 시험일의 7일 전 실측값입니다. 2016-12-25부터 2017-12-24까지 확인하세요."
        )
    report.update(test=measured, test_baseline=metrics(baseline, truth))
    report["worst_day"] = worst_day.isoformat()
    report["residual"] = float(residuals[worst])
    # BEGIN 20261230-A-05-05
    # 기준선 오차 대비 모델 오차 감소 비율을 백분율로 산출
    report["gain_pct"] = 100 * (1 - mae / report["test_baseline"]["mae"])
    # END 20261230-A-05-05
    expected_gain = (
        100 * (report["test_baseline"]["mae"] - mae) / report["test_baseline"]["mae"]
    )
    if not math.isclose(report["gain_pct"], expected_gain, rel_tol=1e-6, abs_tol=1e-5):
        raise ValueError("기준선 MAE를 분모로 감소율(%)을 다시 계산하세요.")
    print("기준선 대비 MAE 감소율", round(report["gain_pct"], 2), "%")
    (out / "test.json").write_text(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "winner",
                    "test",
                    "test_baseline",
                    "worst_day",
                    "residual",
                    "gain_pct",
                )
            },
            indent=2,
        ),
        "utf8",
    )
    print(
        "복원 최대 차이",
        delta,
        "선정",
        winner,
        "시험",
        report["test"],
        "기준선",
        report["test_baseline"],
    )


def result_dir(option=None, hour=4):
    """CLI 옵션, 교시 기본값, 환경 변수(POWER_DIR) 우선순위로 결과 폴더 절대 경로 해석"""
    if option is not None:
        return Path(option).expanduser().resolve()
    if hour == 3:
        return ROOT / "run3"
    value = os.getenv("POWER_DIR", "").strip()
    return (ROOT / Path(value or "run4").expanduser()).resolve()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default=os.environ.get("DEVICE")
        or ("cuda" if torch.cuda.is_available() else "cpu"),
    )
    p.add_argument(
        "--out",
        type=Path,
        help="학습 결과 폴더. 최종 평가에는 학습 때와 같은 폴더를 지정하세요.",
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--models", nargs="+", choices=KINDS, default=KINDS)
    p.add_argument("--final", action="store_true")
    args = p.parse_args()
    # 소규모 모델 CPU 실행 시 과도한 스레드 경합에 따른 속도 저하 방지
    torch.set_num_threads(2)
    # 학습 재실행 시 기존 추론 폴더 덮어쓰기를 막기 위해 POWER_DIR는 --final 조회에만 적용
    args.out = result_dir(args.out) if args.final else (args.out or ROOT / "run4")
    # 배포된 원본 기준 가중치 보존을 위한 보호 가드
    if args.out.resolve() == (ROOT / "weights").resolve():
        raise SystemExit("제공된 weights 폴더를 보존하세요. --out run4를 사용합니다.")
    if args.final and not (args.out / "scores.json").is_file():
        raise SystemExit(
            f"{args.out}/scores.json이 없습니다. 4교시 학습을 먼저 완료하고 --out 경로를 확인하세요."
        )
    if args.final:
        final(args.out)
    else:
        train(args.device, args.epochs, args.out, args.models)

"""
데이터 무결성 검증, 훈련 기간 한정 정규화, 시계열 누수 차단 윈도우, 체크포인트 SHA-256 봉인,
단 1회 최종 시험 가드를 단계적으로 강제해 실험 재현성과 평가 신뢰성을 확보한 설계.
"""

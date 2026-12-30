# 이미지 요청의 Base64 디코딩 및 샘플 인코딩을 위함
import base64

# 잘못된 Base64 패딩·문자열 예외(binascii.Error) 처리를 위함
import binascii

# 시계열 날짜 연속성 검증 및 다음 날 예측 날짜 계산을 위함
import datetime as dt

# 체크포인트 level 메타데이터 기반 이전 난이도 모듈 동적 로드를 위함
import importlib

# 디코딩된 이미지 바이트를 파일 객체처럼 PIL에 전달하기 위함
import io

# 직렬화 관련 기본 유틸리티 호환성을 위함
import json

# 환경 변수(TABLE_MODEL, *_DEVICE) 조회를 위함
import os

# OS 독립적 경로 조작 및 체크포인트 경로 결합을 위함
from pathlib import Path

# 판별 유니언 및 엄격한 숫자 타입 명세 구성을 위함
# - Annotated : Pydantic 메타데이터 부착 타입
# - Literal : 작업 종류(task) 고정 리터럴 타입
from typing import Annotated, Literal

# 모델 가중치 로드, 텐서 연산, 장치 배치 및 추론 모드 제어를 위함
import torch

# 기본 전력 모델 경로 및 번들·계약 검증 유틸리티 연동을 위함
# - DEFAULT_POWER : 기본 전력 체크포인트 경로 별칭
# - bundle : 모델·샘플·메타데이터 번들 경로 조회 함수
# - check_contract : 표·이미지 모델 간 메타데이터 계약 검증 함수
# - power_choice : 인수·환경변수·기본값 우선순위의 전력 모델 선택 함수
# - read_obj : JSON 샘플 파일 로드 함수
from assets import DEFAULT_POWER as WEIGHTS
from assets import bundle, check_contract, power_choice, read_obj

# 미완성 TODO 단계 식별 예외 연동을 위함
# - Need : 미구현 과제 실행 시 안내 예외 발생
from lab import Need

# 이미지 포맷 검증·RGB 변환 및 손상/과대 이미지 예외 처리를 위함
# - Image : 이미지 열기·크기 점검·색 공간 변환 모듈
# - UnidentifiedImageError : 비이미지·손상 바이트 예외
from PIL import Image, UnidentifiedImageError

# 입력 요청 스키마 강제 및 날짜 연속성 사전 검증을 위함
# - BaseModel : 요청 데이터 검증 모델 기반 클래스
# - ConfigDict : 추가 필드 금지(extra="forbid") 설정 객체
# - Field : 범위·길이·판별자 제약 정의
# - model_validator : 다중 필드(28일 연속성) 교차 검증 데코레이터
from pydantic import BaseModel, ConfigDict, Field, model_validator

# 사용자 정의 표 잔차망 및 CNN 구조 복원을 위함
# - build_cnn : MyCNN_v4 잔차 블록 2개 구조 생성 함수
# - project_table : 잔차망 기반 표 분류 모델 복원 함수
from residual_models import build_cnn, project_table

# 시계열 모델 상수·전처리·복원 로직 재사용을 위함
# - KINDS : 지원 시퀀스 모델 종류 튜플
# - ROOT : 프로젝트 기준 디렉터리 경로
# - N : 입력 시퀀스 길이 상수(28)
# - features : 표준화·요일 원형 인코딩 특성 생성 함수
# - read_series : 원본 전력 시계열 로드 함수
# - restore : 체크포인트 계약 검증 후 시퀀스 모델 복원 함수
from sequence import KINDS, ROOT, N, features, read_series, restore

# Day 07 평가 변환(Resize·CenterCrop·ImageNet 정규화) 재현을 위함
# - T : torchvision.transforms 모듈 별칭
from torchvision import transforms as T

# 전이학습 계열(head·last·two·all) 이미지 모델 골격 생성을 위함
# - resnet18 : ResNet18 아키텍처 생성 함수
from torchvision.models import resnet18

"""
표(Dry Bean/MyNet_B)·이미지(MyCNN_v4/ResNet18)·전력 시계열(RNN/LSTM/Transformer)
세 가지 모델을 단일 인터페이스(Core.invoke)로 등록하고,
엄격한 입력 검증과 전처리 계약을 거쳐 일관된 응답 형식으로 추론하는 핵심 엔진 모듈.
"""

# 문자열·NaN·Inf·극단값 유입 차단을 위한 엄격한 유한 실수 타입
Number = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=-1e10, le=1e10)]


class Strict(BaseModel):
    """정의되지 않은 추가 필드를 허용하지 않는 모든 요청 스키마의 공통 기반 클래스"""

    model_config = ConfigDict(extra="forbid")


class Table(Strict):
    """열 이름-수치 매핑 딕셔너리를 입력받는 표 분류 요청 스키마"""

    task: Literal["table"]
    values: dict[str, Number]


class Picture(Strict):
    """Base64 인코딩 JPEG/PNG 이미지를 입력받는 이미지 분류 요청 스키마"""

    task: Literal["image"]
    image_b64: str = Field(min_length=4, max_length=4000000)


class Point(Strict):
    """전력 시계열 입력의 단일 일자-소비량(GWh) 관측치 스키마"""

    date: dt.date
    gwh: Annotated[float, Field(strict=True, gt=0, le=100000, allow_inf_nan=False)]


class Power(Strict):
    """정확히 N일(28일) 연속 시계열 관측치를 강제하는 전력 예측 요청 스키마"""

    task: Literal["power"]
    days: list[Point] = Field(min_length=N, max_length=N)

    @model_validator(mode="after")
    def check_days(self):
        """날짜 누락·역순·중복 및 날짜 오버플로우 사전 차단"""
        for a, b in zip(self.days, self.days[1:]):
            if (b.date - a.date).days != 1:
                raise ValueError("오래된 날짜부터 하루 간격으로 28일을 입력하세요.")
        if self.days[-1].date == dt.date.max:
            raise ValueError("다음 날짜를 계산할 수 없습니다.")
        return self


# task 필드 값에 따라 적절한 요청 스키마로 자동 분기하는 판별 유니언
Request = Annotated[Table | Picture | Power, Field(discriminator="task")]


def load(path):
    """임의 코드 실행 방지를 위해 weights_only=True로 CPU 안전 체크포인트 로드"""
    return torch.load(path, map_location="cpu", weights_only=True)


def previous(level):
    """체크포인트 난이도 문자열에 대응하는 이전 실습 모듈 동적 임포트"""
    name = level.lower()
    # 허용되지 않은 모듈 경로 임포트 시도 차단
    if name not in ("basic", "intermediate", "advanced"):
        raise ValueError("지원하지 않는 난이도")
    return importlib.import_module("previous_" + name)


def table_model(ck):
    """체크포인트 메타데이터에 기록된 난이도·입력 차원·드롭아웃으로 DNN 표 모델 복원"""
    net = previous(ck["level"]).Model(
        len(ck["columns"]), len(ck["classes"]), ck["config"]["drop"]
    )
    net.load_state_dict(ck["state"], strict=True)
    return net.eval()


def image_model(ck):
    """평가 변환 계약 검증 후 모드별(MyCNN_v4·기본 CNN·ResNet18) 이미지 분류 모델 복원"""
    cfg = ck["config"]
    k = len(cfg["classes"])
    # 학습 시점과 다른 전처리로 인한 예측 왜곡 차단
    if cfg["transform"] != "RGB / Resize 256 / CenterCrop 224 / ImageNet":
        raise ValueError("Day 07 평가 변환과 다릅니다.")
    if ck["mode"] == "project":
        if ck.get("architecture") != "MyCNN_v4" or ck.get("blocks") != 2:
            raise ValueError("12/29 MyCNN_v4의 잔차 블록 2개를 확인하세요.")
        net = build_cnn(k, ck["width"])
    elif ck["mode"] == cfg["level"].lower():
        net = previous(cfg["level"]).build(k)
    elif ck["mode"] in ("head", "last", "two", "all"):
        # BEGIN 20261230-A-06-02
        # 외부 가중치 다운로드 없이 ResNet18 골격만 생성하고 출력 클래스 수 k에 맞게 fc 교체
        net = resnet18(weights=None)
        net.fc = torch.nn.Linear(net.fc.in_features, k)
        # END 20261230-A-06-02
    else:
        raise ValueError("알 수 없는 CNN 구조")
    net.load_state_dict(ck["state"], strict=True)
    return net.eval()


def image_tensor(text):
    """Base64 문자열 검증·디코딩 및 Day 07 동일 평가 변환을 적용한 [1, 3, 224, 224] 텐서 생성"""
    try:
        raw = base64.b64decode(text, validate=True)
        # 허용 포맷(JPEG/PNG) 제한 및 압축 폭탄/메모리 고갈 방지를 위한 픽셀 상한 검사
        with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"]) as im:
            if im.width * im.height > 12000000:
                raise ValueError("1200만 픽셀 이하의 사진을 사용하세요.")
            rgb = im.convert("RGB")
    except (
        OSError,
        ValueError,
        Image.DecompressionBombError,
        binascii.Error,
        UnidentifiedImageError,
    ) as exc:
        raise ValueError("JPEG 또는 PNG의 Base64와 크기를 확인하세요.") from exc
    transform = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return transform(rgb).unsqueeze(0)


def device_for(task):
    """작업별 환경 변수 기반 추론 장치 해석 및 CUDA TF32 비활성화로 수치 일관성 확보"""
    name = (os.getenv(task.upper() + "_DEVICE") or "cpu").strip().lower()
    if name not in ("cpu", "cuda") or (
        name == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError(
            f"{task} 장치를 확인하세요. GPU가 없으면 --device cpu로 연결하세요."
        )
    # GPU·CPU 간 근사 연산 편차 방지를 위한 TF32 비활성화
    if name == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device(name)


def describe(net, architecture, device, width=None, blocks=None):
    """모델 구조명·실행 장치·너비·블록 수·총 파라미터 수 요약 메타데이터 생성"""
    return dict(
        architecture=architecture,
        device=str(device),
        width=width,
        blocks=blocks,
        params=sum(p.numel() for p in net.parameters()),
    )


def classify(task, name, labels, logits):
    """분류 로짓에 softmax를 적용해 최상위 라벨과 신뢰도 점수를 공통 응답 형식으로 조립"""
    p, idx = logits.softmax(dim=1).max(dim=1)
    return dict(
        task=task, model=name, label=str(labels[idx.item()]), score=round(p.item(), 6)
    )


class Core:
    """표·이미지·전력 세 모델을 통합 관리하며 단일 invoke 진입점으로 추론하는 핵심 엔진"""

    def __init__(self, kind=None, folder=None, table_path=None, image_path=None):
        """세 작업의 번들·계약 검증, 체크포인트 로드 및 장치 배치 초기화"""
        tp, _, tm = bundle("table", table_path)
        ip, _, im = bundle("image", image_path)
        self.t, self.i = load(tp), load(ip)
        check_contract(self.t, self.i, tm, im)
        self.image_reference = im["sample"]
        self.table_sha = tm["files"]["frozen.pt"]
        self.image_sha = im["files"]["best.pt"]
        # 인수 → 환경 변수 → run4 또는 배포본 우선순위로 전력 모델 선택
        power_home, kind = power_choice(kind, folder)
        # BEGIN 20261230-A-06-01
        # 선택된 폴더와 검증된 모델 이름으로 체크포인트 안전 로드
        self.p = load(power_home / (kind + ".pt"))
        # END 20261230-A-06-01
        # 파일명과 내부 메타데이터 불일치(가중치 바꿔치기) 조기 차단
        if self.p["kind"] != kind:
            raise ValueError("요청한 모델과 파일 내부의 이름이 다릅니다.")
        self.table_kind = (os.getenv("TABLE_MODEL") or "project").lower()
        if self.table_kind == "selected":
            self.table_kind = self.t["selected"].lower()
        if self.table_kind not in ("ml", "dnn", "project"):
            raise ValueError("TABLE_MODEL은 project, ml, dnn, selected 중 하나입니다.")
        self.table_device = (
            device_for("table") if self.table_kind == "project" else torch.device("cpu")
        )
        self.image_device = device_for("image")
        self.tab = (
            project_table(self.t)
            if self.table_kind == "project"
            else table_model(self.t)
        ).to(self.table_device)
        self.cnn = image_model(self.i).to(self.image_device)
        self.seq = restore(self.p)

    def info(self):
        """현재 등록된 표·이미지·전력 모델의 계약·아키텍처·해시 메타데이터 반환"""
        own = self.t["project"] if self.table_kind == "project" else {}
        tab = describe(
            self.tab,
            "MyNet_B" if own else "DNN",
            self.table_device,
            own.get("width"),
            own.get("blocks"),
        )
        if self.table_kind == "ml":
            tab.update(
                architecture="LogisticRegression",
                params=self.t["ml_w"].numel() + self.t["ml_b"].numel(),
            )
        arch = self.i.get("architecture") or (
            "ResNet18" if self.i["mode"] in ("head", "last", "two", "all") else "CNN"
        )
        photo = describe(
            self.cnn, arch, self.image_device, self.i.get("width"), self.i.get("blocks")
        )
        return dict(
            table=dict(
                columns=self.t["columns"],
                classes=self.t["classes"],
                sha256=self.table_sha,
                **tab,
                model=self.table_kind,
                level=self.t["level"],
            ),
            image=dict(
                model=self.i["mode"],
                classes=self.i["config"]["classes"],
                sha256=self.image_sha,
                **photo,
                level=self.i["config"]["level"],
                transform=self.i["config"]["transform"],
            ),
            power=dict(model=self.p["kind"], window=N, horizon=1, unit="GWh"),
        )

    @torch.inference_mode()
    def invoke(self, req: Request):
        """검증된 요청 타입에 따라 표·이미지·전력 모델 추론 수행 및 통일된 딕셔너리 응답 반환"""
        if isinstance(req, Table):
            ck = self.t
            # 누락 열 또는 미정의 추가 열 유입 차단
            if set(req.values) != set(ck["columns"]):
                raise ValueError("필수 열과 추가 열을 model-info에서 대조하세요.")
            # BEGIN 20261230-A-06-03
            # 요청 딕셔너리 키 순서에 무관하게 학습 시점 columns 순서로 [1, F] 텐서 정렬
            x = torch.tensor(
                [[req.values[k] for k in ck["columns"]]], dtype=torch.float32
            )
            # END 20261230-A-06-03
            if self.table_kind == "ml":
                return logistic(ck, x)
            if self.table_kind == "project":
                # 잔차망 B는 첫 DNN의 스케일링 선택과 무관하게 훈련 통계 표준화 고정
                x = (
                    ((x.double() - ck["mean"]) / ck["std"])
                    .float()
                    .to(self.table_device)
                )
                return classify("table", "project", ck["classes"], self.tab(x))
            if ck["config"]["scaled"]:
                x = (x - ck["mean"].float()) / ck["std"].float()
            return classify("table", "dnn", ck["classes"], self.tab(x))
        if isinstance(req, Picture):

            def prepare_photo(text):
                """이미지 전처리 후 모델 배치 장치로 이동"""
                return image_tensor(text).to(self.image_device)

            logits = self.cnn(prepare_photo(req.image_b64))
            return classify(
                "image", self.i["mode"], self.i["config"]["classes"], logits
            )
        if not isinstance(req, Power):
            raise ValueError("지원하지 않는 요청입니다.")
        ck = self.p
        dates = [d.date for d in req.days]
        # BEGIN 20261230-A-06-04
        # 요청 구간 통계 재계산에 따른 스케일 왜곡 방지를 위해 체크포인트 평균·표준편차 재사용
        x = features(dates, [d.gwh for d in req.days], ck["mean"], ck["std"])
        # END 20261230-A-06-04
        # BEGIN 20261230-A-06-05
        # 배치 축 추가 후 모델 예측값을 훈련 통계로 GWh 원본 단위로 역변환
        z = self.seq(x.unsqueeze(0)).item()
        result = z * ck["std"] + ck["mean"]
        # END 20261230-A-06-05
        # NaN·Inf 출력이 응답으로 노출되는 장애 방지
        if not __import__("math").isfinite(result):
            raise ValueError("모델의 출력이 유한한지 확인하세요.")
        return dict(
            task="power",
            model=ck["kind"],
            date=(dates[-1] + dt.timedelta(days=1)).isoformat(),
            value=round(result, 3),
            unit=ck["unit"],
        )


def logistic(ck, x):
    """저장된 표준화 통계와 선형 가중치로 로지스틱 회귀 분류 점수 계산"""
    z = (x - ck["mean"]) / ck["std"]
    scores = z.to(ck["ml_w"]) @ ck["ml_w"].T + ck["ml_b"]
    # 이진 분류 단일 로짓을 [0, logit]으로 확장해 softmax·sigmoid 등가 보장
    if scores.shape[1] == 1:
        scores = torch.cat([torch.zeros_like(scores), scores], dim=1)
    labels = [ck["classes"][i] for i in ck["ml_class"]]
    return classify("table", "ml", labels, scores)


def samples():
    """표·이미지·전력 세 작업의 기본 통신 점검용 요청 객체 목록 생성"""
    dates, data = read_series()
    stop = dates.index(dt.date(2015, 1, 1))
    return [
        Table(task="table", values=read_obj(bundle("table")[1])),
        Picture(
            task="image",
            image_b64=base64.b64encode(bundle("image")[1].read_bytes()).decode(),
        ),
        Power(
            task="power",
            days=[
                Point(date=dates[j], gwh=float(data[j])) for j in range(stop - N, stop)
            ],
        ),
    ]


if __name__ == "__main__":
    # 직접 실행 시 선행 단계 완료 확인 및 추론 결과 파일 저장을 위함
    # - require : 6교시 선행 과제 완료 여부 검증
    # - save_result : predictions.json·model_info.json 기록
    from lab import require, save_result

    require(6)
    torch.set_num_threads(2)
    engine = Core()
    results = [engine.invoke(req) for req in samples()]
    # 통신 점검용 단일 사진 예측이 기준 참조 결과와 일치하는지 확인
    ref = engine.image_reference
    if (
        results[1]["label"] != ref["label"]
        or abs(results[1]["score"] - ref["score"]) > 1e-4
    ):
        raise ValueError("12/29 통신용 사진의 예측을 재현하지 못했습니다.")
    for result in results:
        print(result)
    save_result("predictions", results)
    save_result("model_info", engine.info())

"""
Pydantic 판별 유니언 기반 엄격한 요청 검증, 모델별 체크포인트 계약 검사,
열 순서·정규화 통계 재현, 단일 invoke 인터페이스를 결합해
서로 다른 3종 모델의 안전한 교체와 일관된 추론 응답을 보장하는 설계.
"""

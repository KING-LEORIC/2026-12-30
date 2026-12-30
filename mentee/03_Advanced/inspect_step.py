# 명령행 인자로 점검 대상 모델 종류(rnn, lstm, transformer)를 받기 위함
import argparse

# 검증 경계 날짜 계산 및 기준일 인덱스 탐색을 위함
import datetime as dt

# 텐서 연산, 체크포인트 로드, 수치 근사 비교, 스레드 수 제어를 위함
import torch

# 미완성 TODO 단계 식별을 위함
# - Need : 미구현 과제 실행 시 단계 안내 예외 발생
# 단계별 선행 과제 확인 및 입력 검증 결과 저장을 위함
# - remaining : 지정 교시의 미완성 TODO 목록 조회
# - require : 실행 전 선행 단계 완료 여부 강제
# - save_result : 윈도우 경계 감사 결과 기록
from lab import Need, remaining, require, save_result

# 모델 구성·전처리·복원 공통 유틸리티 및 설정 상수 재사용을 위함
# - ROOT : 프로젝트 기준 디렉터리 경로
# - KINDS : 지원 모델 아키텍처 이름 튜플
# - features : 표준화 및 요일 원형 인코딩 특성 생성 함수
# - read_series : 원본 CSV 로드 및 시계열 무결성 검증 함수
# - windows : 28일 입력 창 및 다음 날 정답 정렬 함수
# - restore : 체크포인트 계약 검증 후 평가 모드 모델 복원 함수
# - N : 입력 시퀀스 길이 상수(28)
from sequence import KINDS, ROOT, N, features, read_series, restore, windows

# 저수준 선형 투영(F.linear)으로 RNN·LSTM·Attention 내부 연산 직접 재현을 위함
# - F : torch.nn.functional 모듈 별칭
from torch.nn import functional as F

"""
시계열 입력 윈도우의 검증 경계 누수 여부와 정답 정렬을 감사하고,
RNN·LSTM·Multi-Head Self-Attention의 단일 시점/행렬 연산을 수동 재현해
PyTorch 공식 모듈 출력과 수치적으로 대조하는 검증 스크립트.
"""


def audit_input(dates, raw, X, y):
    """검증 경계 인덱스 무결성, 정답 1일 정렬, 요일 주기 인코딩 일관성 검증 및 결과 저장"""
    cut = dates.index(dt.date(2015, 1, 1))
    # BEGIN 20261230-A-01-04
    # 검증 첫날(2015-01-01)이 정답이 되는 창 번호 및 해당 창의 시작·정답 날짜 역산
    first = cut - N
    start = dates[first]
    target = dates[first + N]
    # END 20261230-A-01-04
    # 2014년 12월 입력과 2015년 1월 1일 정답 간 경계 누수 차단
    assert start == dt.date(2014, 12, 4) and target == dt.date(2015, 1, 1), (
        "첫 검증 창과 정답 경계를 확인하세요."
    )
    assert tuple(X.shape) == (4355, 28, 3) and tuple(y.shape) == (4355,), (
        "표본 수, 시간 축, 특성 축을 확인하세요."
    )
    # BEGIN 20261230-A-01-05
    # 1일 시프트 오류 검출을 위해 전체 정답 텐서와 원본 슬라이스를 원소별 엄격 비교
    assert torch.equal(y, raw[N:]), "입력의 끝 다음 날이 정답이어야 합니다."
    # END 20261230-A-01-05
    # 7일 간격 동일 요일의 sin/cos 좌표 일치 여부 확인
    assert torch.allclose(X[0, 0, 1:], X[0, 7, 1:], atol=1e-6), (
        "일주일 뒤에도 요일 좌표는 같습니다."
    )
    print("첫 표본", dates[0], dates[27], "→", dates[28], round(y[0].item(), 3), "GWh")
    print("전체", X.shape, y.shape, "첫 검증", start, dates[cut - 1], "→", target)
    print("일주일 간격의 두 행", X[0, [0, 7]])
    save_result(
        "window",
        dict(
            samples=len(X),
            first_target=str(dates[N]),
            validation_start=str(start),
            target=str(target),
        ),
    )


@torch.no_grad()
def probe(kind, net, x):
    """모델 파라미터 수 점검 및 RNN·LSTM·Self-Attention 내부 계산의 수동 재현 검증"""
    # 학습 루프 중 호출 시 Dropout 비활성화로 결정적 연산 보장 후 종료 시 원래 모드 복원
    was_training = net.training
    net.eval()
    count = sum(p.numel() for p in net.parameters() if p.requires_grad)
    # 은닉 차원·편향·회귀 헤드 구조 변경이나 누락 조기 탐지
    assert count == {"rnn": 1217, "lstm": 4769, "transformer": 9601}[kind], (
        "은닉 차원, 편향과 회귀층까지 확인하세요."
    )
    if kind == "rnn":
        h, state = net.body(x)
        # BEGIN 20261230-A-02-01
        # 단방향 RNN 최종 상태(state[0])와의 일치를 검증하기 위해 마지막 시점 은닉 벡터 추출
        last = h[:, -1, :]
        # END 20261230-A-02-01
        torch.testing.assert_close(last, state[0])
        r = net.body
        # 첫 시점 이전 은닉 상태가 없으므로 배치·은닉 차원에 맞춘 영벡터 초기화
        h0 = x.new_zeros((len(x), r.hidden_size))
        # BEGIN 20261230-A-02-02
        # 첫날 입력 특성 [B, 3]에 입력-은닉 가중치 및 편향 적용
        now = F.linear(x[:, 0, :], r.weight_ih_l0, r.bias_ih_l0)
        # END 20261230-A-02-02
        # BEGIN 20261230-A-02-03
        # 영벡터 h0에 순환 가중치 및 편향을 적용해 순환 편향 기여분 분리
        past = F.linear(h0, r.weight_hh_l0, r.bias_hh_l0)
        # END 20261230-A-02-03
        # BEGIN 20261230-A-02-04
        # 입력 항과 순환 항 합산 후 기본 RNN tanh 활성화로 첫 시점 은닉 상태 재현
        first = torch.tanh(now + past)
        # END 20261230-A-02-04
        torch.testing.assert_close(first, h[:, 0, :], rtol=1e-4, atol=2e-5)
        print("RNN 전체·최종·마지막", h.shape, state.shape, last.shape)
    elif kind == "lstm":
        r = net.body
        h, (hn, cn) = r(x)
        # 전체 28일 결과가 아닌 첫 시점 단일 스텝 대조를 위해 길이 1 시퀀스 별도 실행
        _, (h1, c1) = r(x[:, :1, :])
        h0 = x.new_zeros((len(x), r.hidden_size))
        c0 = torch.zeros_like(h0)
        gates = F.linear(x[:, 0, :], r.weight_ih_l0, r.bias_ih_l0) + F.linear(
            h0, r.weight_hh_l0, r.bias_hh_l0
        )
        # BEGIN 20261230-A-03-02
        # PyTorch LSTM 패킹 규격(i, f, g, o)에 맞춰 활성화 전 [B, 128] 텐서 4등분
        i, f, g, o = gates.chunk(4, dim=-1)
        # END 20261230-A-03-02
        # BEGIN 20261230-A-03-03
        # 망각 게이트로 기존 셀 상태를 감쇠하고 입력 게이트로 후보 기억 반영
        cell = f.sigmoid() * c0 + i.sigmoid() * g.tanh()
        # END 20261230-A-03-03
        # BEGIN 20261230-A-03-04
        # 갱신된 셀 상태를 tanh로 정규화한 뒤 출력 게이트 통과 비율 적용
        hidden = o.sigmoid() * cell.tanh()
        # END 20261230-A-03-04
        torch.testing.assert_close(cell, c1[0], rtol=1e-4, atol=2e-5)
        torch.testing.assert_close(hidden, h1[0], rtol=1e-4, atol=2e-5)
        print(
            "LSTM 전체·최종 은닉·셀", h.shape, hn.shape, cn.shape, "첫 시점 검산 완료"
        )
    else:
        z = net.proj(x) + net.pos
        attn = net.body.self_attn
        official, weights = attn(z, z, z, need_weights=True, average_attn_weights=False)
        B, T, H = z.shape
        heads = attn.num_heads
        d = H // heads
        # BEGIN 20261230-A-04-01
        # in_proj 가중치·편향으로 Q, K, V 선형 투영을 단일 행렬곱([B, T, 3H])으로 계산
        packed = F.linear(z, attn.in_proj_weight, attn.in_proj_bias)
        # END 20261230-A-04-01
        # BEGIN 20261230-A-04-02
        # Q·K·V 분리 후 헤드별 병렬 내적을 위해 [B, heads, T, d] 배치 구조로 축 재배치
        q, k, v = [
            u.reshape(B, T, heads, d).transpose(1, 2) for u in packed.chunk(3, dim=-1)
        ]
        # END 20261230-A-04-02
        # BEGIN 20261230-A-04-03
        # 내적 분산 폭주 억제를 위해 헤드 차원 제곱근으로 스케일링
        scores = (q @ k.transpose(-2, -1)) / d**0.5
        # END 20261230-A-04-03
        # BEGIN 20261230-A-04-04
        # 각 질의 시점이 28개 키에 배분하는 가중치 합을 1로 정규화
        alpha = scores.softmax(dim=-1)
        # END 20261230-A-04-04
        # BEGIN 20261230-A-04-05
        # 헤드별 문맥 벡터 가중합 계산 후 출력 투영을 위해 [B, T, H]로 재결합
        mix = (alpha @ v).transpose(1, 2).reshape(B, T, H)
        # END 20261230-A-04-05
        manual = attn.out_proj(mix)
        torch.testing.assert_close(alpha, weights, rtol=1e-4, atol=2e-5)
        torch.testing.assert_close(manual, official, rtol=1e-4, atol=2e-5)
        print(
            "Attention",
            weights.shape,
            "마지막 질의 행 합",
            weights[0, :, -1, :].sum(-1),
        )
        print("헤드별 최대 열 · 1부터 시작", weights[0, :, -1, :].argmax(-1) + 1)
    out = net(x)
    # 단건 추론 시 squeeze 과정에서 배치 축이 소실되는 버그 방지
    assert out.shape == (len(x),) and net(x[:1]).shape == (1,), (
        "표본 한 개일 때도 배치 축을 보존하세요."
    )
    print(kind, "출력", out.shape, "파라미터", count)
    net.train(was_training)


def inspect(kind):
    """데이터 로드, 입력 경계 감사, 해당 모델 구현 완료 시 내부 연산 검증까지 순차 실행"""
    require(1)
    ck = torch.load(
        ROOT / "weights" / (kind + ".pt"), map_location="cpu", weights_only=True
    )
    dates, raw = read_series()
    inputs = features(dates, raw, ck["mean"], ck["std"])
    X, y = windows(inputs, raw)
    audit_input(dates, raw, X, y)
    hour = KINDS.index(kind) + 2
    # 후속 모델 미완성 상태에서도 입력 감사 단계는 정상 종료되도록 조기 반환
    if any(t["hour"] == hour for t in remaining(hour)):
        print(f"1교시 확인 완료. {hour}교시 빈칸을 채우면 {kind} 연산도 확인합니다.")
        return
    probe(kind, restore(ck), X[:16])


if __name__ == "__main__":
    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=KINDS)
    inspect(p.parse_args().kind)

"""
입력 경계 누수 검사와 RNN·LSTM·Self-Attention 내부 수식 재현을 공식 PyTorch 모듈과
수치 허용 오차 내에서 1:1 대조해 모델 구조 이해와 구현 정합성을 동시에 보장하는 검증 설계.
"""

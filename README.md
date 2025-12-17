# 쇼핑몰 리뷰 감성분석 (Full Fine-Tuning vs LoRA 비교)

쇼핑몰 리뷰(JSON) 데이터로 3-class 감성분석(부정/중립/긍정) 모델을 학습하고, Full Fine-Tuning(FFT) 과 PEFT(LoRA) 를 “성능 vs 비용(시간/용량)” 관점에서 비교한 프로젝트입니다.

텍스트: RawText

라벨: GeneralPolarity

-1(부정) → 0

0(중립) → 1

1(긍정) → 2

1) 프로젝트 요약

전자제품(IT기기+가전) 쇼핑몰 리뷰로 감성분석을 만들고, FFT와 LoRA의 차이를 결과로 비교합니다.

2) 내가 선택한 데이터/도메인과 이유

이번 실험은 쇼핑몰 리뷰 중 ‘IT기기 + 가전’ 도메인을 선택했습니다.
두 도메인은 “전자제품 리뷰”라는 점에서 문장 패턴/불만 포인트가 비슷할 가능성이 높습니다.
도메인별 데이터 수가 크게 치우치지 않으면 특정 도메인 과적합 위험이 줄어 FFT vs LoRA를 공정하게 비교하기 유리하다고 판단했습니다.

DATA_ROOT = "/content/drive/MyDrive/review-sentiment-analysis"

# 도메인 및 출처별 디렉토리 설정 (키 충돌 해결) - 키 형식: "분야_출처"
DOMAIN_DIRS = {
    "패션_쇼핑몰": os.path.join(DATA_ROOT, "쇼핑몰", "01. 패션"),
    "화장품_쇼핑몰": os.path.join(DATA_ROOT, "쇼핑몰", "02. 화장품"),
    "가전_쇼핑몰": os.path.join(DATA_ROOT, "쇼핑몰", "03. 가전"),
    "IT기기_쇼핑몰": os.path.join(DATA_ROOT, "쇼핑몰", "04. IT기기"),
    "패션_SNS": os.path.join(DATA_ROOT, "SNS", "01. 패션"),
    "화장품_SNS": os.path.join(DATA_ROOT, "SNS", "02. 화장품"),
    "가전_SNS": os.path.join(DATA_ROOT, "SNS", "03. 가전"),
    "IT기기_SNS": os.path.join(DATA_ROOT, "SNS", "04. IT기기"),
    "생활_SNS": os.path.join(DATA_ROOT, "SNS", "05. 생활"),
}

# 내가 선택한 실험 도메인
SELECTED_KEYS = ["IT기기_쇼핑몰", "가전_쇼핑몰"]

3) 전체 흐름(로드맵)

Drive 마운트 및 데이터 경로 고정

JSON 로드 → (text, label, domain) 형태로 통합

EDA로 “학습 전략” 근거 만들기 (라벨 분포/길이/토큰/패턴/중립 특성)

Tokenizer + Dataset 구성 + Train/Test split(stratify)

Full Fine-Tuning 학습

LoRA 학습

결과 비교(시간/성능/저장용량) + 왜 그런지 해석

4) 한 장 다이어그램 (파이프라인)
flowchart TD
    A[Drive Mount + 데이터 경로 고정] --> B[JSON 로드: RawText, GeneralPolarity]
    B --> C[전처리: 공백 정리 중심 / 감성 신호(ㅠㅠ, ㅎㅎ, !!, ~) 보존]
    C --> D[EDA: 라벨 불균형 / 길이-토큰 / 감성 패턴 / 중립 특징]
    D --> E[Tokenizer + Dataset + Train/Test split(stratify)]
    E --> F1[Full Fine-Tuning 학습]
    E --> F2[LoRA(PEFT) 학습]
    F1 --> G[평가: Accuracy + Macro-F1 + Confusion Matrix]
    F2 --> G
    G --> H[비교분석: 학습시간 / 성능 / 저장용량]
    H --> I[결론: 성능-비용 트레이드오프 선택]

5) EDA에서 얻은 핵심 인사이트 → 설계로 연결
(1) Accuracy만 보면 착시가 생길 수 있음

리뷰 데이터는 보통 긍정 비율이 높아, “긍정만 찍어도” accuracy가 높게 나올 수 있습니다.
그래서 macro-F1(클래스별 F1 평균) 을 같이 봐야 모델이 부정/중립을 제대로 학습했는지 판단 가능합니다.

(2) max_length는 ‘감’이 아니라 토큰 분포로 결정

리뷰는 대체로 짧고, 일부 긴 문장이 꼬리(롱테일)로 존재합니다.
max_length를 너무 키우면 패딩 낭비로 학습/추론이 느려지고,
너무 줄이면 “하지만/다만/근데/그런데” 이후 결론이 잘릴 수 있어
토큰 분포(p95/p99)를 보고 max_length를 설정하는 쪽이 합리적이라고 판단했습니다.

(3) 이모티콘/자모/강조 기호는 감성 신호일 수 있음

ㅠㅠ, ㅎㅎ, !!, ~ 같은 패턴은 감성 단서로 작동할 수 있어
“특수문자 싹 제거” 전처리는 오히려 성능을 떨어뜨릴 위험이 있다고 봤습니다.
그래서 공백 정리만 최소로 하고 감성 신호는 최대한 보존했습니다.

(4) 중립이 어려운 이유(내 해석)

중립 리뷰는 “좋은 점 + 아쉬운 점”처럼 양면 평가가 섞이고,
접속사(하지만/다만/그런데/근데) 이후 결론이 바뀌는 패턴이 많아
단어 하나만으로 구분이 어렵고 문맥 의존도가 높습니다.
따라서 모델 비교에서 중립 F1이 핵심 지표라고 판단했습니다.

6) Full Fine-Tuning vs LoRA 비교 기준(무엇을 비교했나)

1) 학습 시간
LoRA는 업데이트 파라미터가 적어 보통 더 빠릅니다.
이유: Full Fine-Tuning은 모델 전체 파라미터를 업데이트하지만, LoRA는 일부 모듈에 붙인 어댑터만 업데이트해 역전파 비용이 줄어듭니다.

2) 저장 용량
Full Fine-Tuning은 전체 모델 가중치를 저장해야 합니다.
LoRA는 adapter 중심 저장이 가능해 용량이 매우 작고 공유/배포에 유리합니다.

3) 성능 (Accuracy + Macro-F1 + 중립 F1)
Full Fine-Tuning은 보통 성능 상한이 높을 수 있습니다.
LoRA는 비용 효율이 좋지만 표현력 제한 때문에 특히 중립 같은 애매한 클래스에서 손해가 날 수 있습니다.
그래서 accuracy만이 아니라 macro-F1과 중립 F1 중심으로 비교하는 것이 타당하다고 봤습니다.

7) 결론(내가 내린 판단)

성능만 극대화가 목표면 Full Fine-Tuning이 유리할 수 있습니다.
하지만 학습 비용/저장/공유/배포까지 포함하면, **LoRA는 “성능을 크게 잃지 않으면서 비용을 줄이는 현실적인 선택지”**가 될 가능성이 큽니다.
특히 이 프로젝트 데이터는 리뷰가 대체로 짧고 반복 패턴이 많아, LoRA가 효율 대비 성능을 잘 유지할 수 있는 환경이라고 판단했습니다.
최종적으로는 macro-F1 + 중립 F1을 핵심 기준으로 FFT vs LoRA의 “성능-비용 트레이드오프”를 선택하는 것이 가장 합리적입니다.
				
8) 실행 환경

Google Colab (Drive 마운트 기반)

주요 라이브러리: transformers, datasets, peft, scikit-learn

모델 예시: beomi/KcELECTRA-base (Sequence Classification)
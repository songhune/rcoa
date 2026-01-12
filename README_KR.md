# R-CoA: Relation-aware Chain-of-Alignment

**고전문헌 이해를 위한 이중 공간 임베딩**

## 한글 요약

R-CoA는 교차언어 의미 정렬과 지식 그래프 기반 관계 추론을 결합한 새로운 임베딩 모델입니다.

### 주요 특징

- **이중 임베딩 공간**: Anchor head (교차언어 정렬) + KG head (관계 추론)
- **TransE 관계 학습**: h + r ≈ t 형태의 지식 그래프 학습
- **3단계 학습**: 안정적인 수렴을 위한 단계별 학습
- **범용 적용 가능**: 한중 고전문헌 외 다양한 도메인에 적용 가능

### 빠른 시작

```bash
# 설치
git clone https://github.com/yourusername/rcoa.git
cd rcoa
pip install -r requirements.txt

# 데이터 준비 (JSONL 형식)
# {"text1": "첫 번째 텍스트", "text2": "관련된 텍스트"}

# 학습
python scripts/train.py --config config/example_config.yaml --stage all
```

### 데이터 형식

매우 유연한 형식을 지원합니다:

```jsonl
{"text1": "...", "text2": "...", "category": "..."}
{"question": "...", "answer": "...", "category": "..."}
{"source_lang": "...", "target_lang": "...", "domain": "..."}
```

자세한 내용은 [examples/data_format_guide.md](examples/data_format_guide.md)를 참고하세요.

### 문서

- [README.md](README.md) - 영문 전체 문서
- [INSTALL.md](INSTALL.md) - 설치 가이드
- [examples/data_format_guide.md](examples/data_format_guide.md) - 데이터 형식 가이드
- [config/README.md](config/README.md) - 설정 가이드
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) - 아키텍처 설명

### 성능

원논문 결과 (한중 고전문헌):
- Recall@1: 69.6% (XLM-RoBERTa 대비 58배 향상)
- 학습 시간: 4.2시간 (8× H100 GPU)

### 라이센스

MIT License

---

**English documentation**: See [README.md](README.md)

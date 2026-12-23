
# =============================================================================
# kueri.py — Kueri pencarian SLR
# TOPIK: Automatic Essay Scoring menggunakan KaLM-Embedding
#        dan Cosine Similarity
# =============================================================================

TAHUN_MULAI = 2021
TAHUN_AKHIR = 2026


# --- Scopus: enam kelompok kata kunci digabung AND,
#     dicari pada Judul, Abstrak, dan Kata Kunci ---

SCOPUS = (
    'TITLE-ABS-KEY('

    # Kelompok 1: Topik utama
    '("Automatic Essay Scoring" '
    'OR "Automated Essay Scoring" '
    'OR "Automatic Short Answer Scoring" '
    'OR "Automated Short Answer Scoring" '
    'OR "Automated Short Answer Grading" '
    'OR "Essay Assessment" '
    'OR "Automated Writing Evaluation" '
    'OR "Short Answer Assessment") '

    'AND '

    # Kelompok 2: Metode dan pendekatan
    '("Semantic Similarity" '
    'OR "Cosine Similarity" '
    'OR "Semantic Textual Similarity" '
    'OR "Sentence Embedding" '
    'OR "Text Embedding" '
    'OR "Word Embedding" '
    'OR "Transformer" '
    'OR "BERT" '
    'OR "Sentence-BERT" '
    'OR "Large Language Model" '
    'OR "Pre-trained Language Model" '
    'OR "TF-IDF" '
    'OR "Word2Vec" '
    'OR "Machine Learning" '
    'OR "Deep Learning") '

    'AND '

    # Kelompok 3: Konteks penilaian jawaban
    '("Student Answer" '
    'OR "Student Response" '
    'OR "Reference Answer" '
    'OR "Model Answer" '
    'OR "Answer Key" '
    'OR "Indonesian Language" '
    'OR "Bahasa Indonesia")'

    ') '

    # Rentang tahun dan jenis dokumen
    f'AND PUBYEAR > {TAHUN_MULAI - 1} '
    f'AND PUBYEAR < {TAHUN_AKHIR + 1} '
    'AND (DOCTYPE(ar) OR DOCTYPE(cp)) '
    'AND LANGUAGE(english)'
)



# --- Web of Science (TS = Topic) ---
#     Enam kelompok kata kunci digabung menggunakan AND.

# WOS = (
#     'TS=("Automatic Essay Scoring" OR "Automated Essay Scoring" '
#     'OR "Automatic Short Answer Scoring" '
#     'OR "Automated Short Answer Scoring" '
#     'OR "Essay Assessment" OR "Automated Answer Evaluation") '
#     'AND TS=("KaLM-Embedding" OR "KaLM Embedding" '
#     'OR "Transformer-Based Embedding" OR "Transformer Model" '
#     'OR "Large Language Model" OR LLM '
#     'OR "Pre-trained Language Model" OR "Sentence-BERT" '
#     'OR BERT OR "Multilingual Embedding") '
#     'AND TS=("Cosine Similarity" OR "Semantic Similarity" '
#     'OR "Semantic Textual Similarity" OR "Vector Similarity" '
#     'OR "Embedding Similarity") '
#     'AND TS=("Traditional Methods" OR "TF-IDF" OR "Word2Vec" '
#     'OR "Machine Learning" OR "Deep Learning" '
#     'OR "Similarity-Based Scoring") '
#     'AND TS=("Pearson Correlation" OR "Spearman Correlation" '
#     'OR "Mean Absolute Error" OR MAE '
#     'OR "Root Mean Square Error" OR RMSE '
#     'OR "Quadratic Weighted Kappa" OR "Scoring Accuracy" '
#     'OR "Evaluation Performance") '
#     'AND TS=("Reference Answer" OR "Answer Key" OR "Model Answer" '
#     'OR "Student Answer" OR "Student Response" '
#     'OR "Indonesian Language" OR "Bahasa Indonesia")'
# )


# --- ScienceDirect ---
#     Menggunakan field "title" dan "qs".
#     Karena keterbatasan panjang kueri, pencarian dibagi menjadi
#     dua kueri pelengkap. Hasil keduanya digabung dan dideduplikasi.
SCIENCEDIRECT = {
    "title": (
        '"automatic essay scoring" '
        'OR "automated essay scoring" '
        'OR "automatic short answer scoring" '
        'OR "automated short answer scoring" '
        'OR "essay assessment" '
        'OR "automated writing evaluation"'
    ),

    "qs": (
        '("semantic similarity" '
        'OR "cosine similarity" '
        'OR "sentence embedding" '
        'OR "text embedding" '
        'OR Transformer '
        'OR BERT '
        'OR "machine learning" '
        'OR "deep learning") '
        'AND '
        '("student answer" '
        'OR "student response" '
        'OR "reference answer" '
        'OR "model answer" '
        'OR "answer key" '
        'OR Indonesian '
        'OR "Bahasa Indonesia")'
    ),
}


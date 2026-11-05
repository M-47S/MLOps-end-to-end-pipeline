#ML/model.py

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import Ridge

def make_pipeline() -> Pipeline:
    CV = CountVectorizer(
        analyzer="char",        # разбиваем по символам, не по словам
        ngram_range=(1, 3),     # символы, биграммы, триграммы
        lowercase=True,
    )
    
    TFIDFT = TfidfTransformer(
        norm="l2",
        smooth_idf=True, # idf(t) = ln((1 + n_docs) / (1 + df(t))) + 1 вместо idf(t) = ln(n_docs / df(t)) + 1
        sublinear_tf=False,
        use_idf=True
    )
    
    RIDGE = Ridge(
        alpha=1.0,
            fit_intercept=True,
            copy_X=True,
            max_iter=None,
            positive=False,
            random_state=None,
            solver="auto",
            tol=1e-4,
    )
    
    pipeline = Pipeline([
        ("vect", CV),
        ("tfidf", TFIDFT),
        ("clf", RIDGE)
    ])
    
    return pipeline

model = make_pipeline()

if __name__ == "__main__":
    print("=======Запущен model.py=======")
    X = ["password", "pr@ga", "m1lky", "w@ye4"]
    y = [0.3, 0.6, 0.5, 0.8]
    model.fit(X, y)

    hold_out = ["w@ye", "w@ye4"]
    result = model.predict(hold_out)

    for (pswd, res) in zip(hold_out, result):
        print(f"{pswd} - {res}")
from pathlib import Path
p = Path("src/ids_lib.py"); s = p.read_text(encoding="utf-8")
if "LinearSVC(" not in s:
    def rep(a, b):
        global s
        assert a in s, "patch target not found: " + a[:50]
        s = s.replace(a, b, 1)
    rep("from sklearn.tree import DecisionTreeClassifier\n",
        "from sklearn.tree import DecisionTreeClassifier\nfrom sklearn.naive_bayes import GaussianNB\nfrom sklearn.svm import LinearSVC\nfrom sklearn.ensemble import AdaBoostClassifier, BaggingClassifier\nfrom sklearn.neighbors import KNeighborsClassifier\n")
    rep('    raise ValueError(f"classifier not yet added: {name}")',
        '    if name == "GaussianNB": return GaussianNB()\n'
        '    if name == "LinearSVM": return LinearSVC(dual=False, random_state=seed, max_iter=2000)\n'
        '    if name == "AdaBoost": return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), n_estimators=50, random_state=seed, algorithm="SAMME")\n'
        '    if name == "BaggingTrees": return BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=50, random_state=seed, n_jobs=2)\n'
        '    if name == "KNN": return KNeighborsClassifier(n_neighbors=5, metric="euclidean", n_jobs=2)\n'
        '    raise ValueError(f"classifier not yet added: {name}")')
    rep('proba = clf.predict_proba(Zte)[:, 1] if binary else None',
        'proba = ((clf.predict_proba(Zte)[:, 1] if hasattr(clf, "predict_proba") else clf.decision_function(Zte)) if binary else None)')
    rep('            pipe = Pipeline(', '            if hasattr(clf, "n_jobs"): clf.set_params(n_jobs=1)\n            pipe = Pipeline(')
    p.write_text(s, encoding="utf-8"); print("ids_lib.py patched")
else:
    print("ids_lib.py already patched")

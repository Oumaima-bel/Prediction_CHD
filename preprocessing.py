import pandas as pd

def normalize_famhist(X):
    # Cas 1 : X est une Series
    if isinstance(X, pd.Series):
        return (
            X.astype(str)
             .str.lower()
             .str.strip()
             .replace({
                "yes": "present",
                "no": "absent"
             })
        )

    # Cas 2 : X est un DataFrame → transformer seulement la colonne famhist
    if isinstance(X, pd.DataFrame):
        X = X.copy()

        if "famhist" in X.columns:
            X["famhist"] = (
                X["famhist"].astype(str)
                    .str.lower()
                    .str.strip()
                    .replace({
                        "yes": "present",
                        "no": "absent"
                    })
            )
        return X

    # Cas 3 : autre type → on renvoie tel quel
    return X

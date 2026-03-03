# =============================================================
# Atividade — KNN + Árvore de Decisão | Notas de Alunos
# Base de dados: Google Sheets (própria)
# =============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)

# ─────────────────────────────────────────────
# 1. LEITURA DA PLANILHA
# ─────────────────────────────────────────────
SHEET_ID = "1Kff0vxa2iDkCV3U_QZpW9wvl_-6MsgdRhZ5AjC-RF7c"
GID      = "0"   # primeira aba

url_tsv = (
    f"https://docs.google.com/spreadsheets/d/{SHEET_ID}"
    f"/export?format=tsv&gid={GID}"
)

# sep="\t"  → colunas separadas por TAB
# decimal="," → interpreta vírgula como separador decimal
df = pd.read_csv(url_tsv, sep="\t", decimal=",")

print("Colunas lidas:", list(df.columns))
display(df.head())

# ─────────────────────────────────────────────
# 2. FEATURES E TARGET
# ─────────────────────────────────────────────
FEATURE_SETS = {
    "AB":   ["nota_matematica", "nota_portugues"],
    "AC":   ["nota_matematica", "nota_ciencias"],
    "AD":   ["nota_matematica", "frequencia_pct"],
    "BCD":  ["nota_portugues",  "nota_ciencias", "frequencia_pct"],
    "ABCD": ["nota_matematica", "nota_portugues", "nota_ciencias", "frequencia_pct"],
}

FEATURES = FEATURE_SETS["AD"]   # ← troque: "AB", "AC", "AD", "BCD", "ABCD"
TARGET   = "situacao"

for col in ["nota_matematica", "nota_portugues", "nota_ciencias", "frequencia_pct"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df[TARGET] = df[TARGET].astype(str).str.strip().str.lower()
df = df.dropna(subset=FEATURES + [TARGET]).copy()

print("\nDistribuição do target:")
print(df[TARGET].value_counts())

# ─────────────────────────────────────────────
# 3. GRÁFICO DE FRONTEIRA KNN — só com 2 features
# ─────────────────────────────────────────────
if len(FEATURES) != 2:
    print("Esse gráfico requer 2 features exatamente — pulando.")
else:
    le = LabelEncoder()
    y  = le.fit_transform(df[TARGET])
    X  = df[FEATURES].values
    n_classes = len(le.classes_)

    K     = 5
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn",    KNeighborsClassifier(n_neighbors=K, weights="distance")),
    ])
    model.fit(X, y)

    x0_min, x0_max = X[:, 0].min(), X[:, 0].max()
    x1_min, x1_max = X[:, 1].min(), X[:, 1].max()
    pad0 = (x0_max - x0_min) * 0.10
    pad1 = (x1_max - x1_min) * 0.10
    xx, yy = np.meshgrid(
        np.linspace(x0_min - pad0, x0_max + pad0, 300),
        np.linspace(x1_min - pad1, x1_max + pad1, 300),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    plt.figure(figsize=(10, 7))
    levels = np.arange(-0.5, n_classes + 0.5, 1)
    cf = plt.contourf(xx, yy, Z, levels=levels, alpha=0.25)
    sc = plt.scatter(X[:, 0], X[:, 1], c=y, s=90, edgecolors="k",
                     cmap=cf.cmap, vmin=0, vmax=n_classes - 1)
    plt.xlabel(FEATURES[0])
    plt.ylabel(FEATURES[1])
    plt.title(f"KNN (k={K}) — Fronteira de decisão + alunos")
    plt.grid(True, linestyle="--", alpha=0.3)

    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="",
                   markerfacecolor=sc.cmap(sc.norm(i)),
                   markeredgecolor="k", label=le.classes_[i])
        for i in range(n_classes)
    ]
    plt.legend(handles=handles, title="Situação", loc="best")

    dx = (x0_max - x0_min) * 0.01
    dy = (x1_max - x1_min) * 0.01
    for _, row in df.reset_index(drop=True).iterrows():
        plt.text(row[FEATURES[0]] + dx, row[FEATURES[1]] + dy,
                 str(row["aluno"]), fontsize=8)
    plt.show()

# ─────────────────────────────────────────────
# 4. SPLIT TREINO / TESTE + KNN
# ─────────────────────────────────────────────
RANDOM_STATE = 42

le_all    = LabelEncoder()
y_all     = le_all.fit_transform(df[TARGET])

df_shuffled = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
test_df     = df_shuffled.iloc[:5].copy()
train_df    = df_shuffled.iloc[5:].copy()

X_train = train_df[FEATURES].values
y_train = le_all.transform(train_df[TARGET])
X_test  = test_df[FEATURES].values
y_test  = le_all.transform(test_df[TARGET])

print(f"\nTreino: {len(train_df)} | Teste: {len(test_df)}")
print("\nAlunos no TESTE:")
display(test_df[["aluno"] + FEATURES + [TARGET]])


def dist_classes(frame, target_col, titulo):
    vc  = frame[target_col].value_counts(dropna=False)
    pct = (vc / len(frame) * 100).round(1)
    print(f"\n=== {titulo} (n={len(frame)}) ===")
    display(pd.DataFrame({"qtd": vc, "%": pct}))


dist_classes(df,       TARGET, "Dataset completo")
dist_classes(train_df, TARGET, "Treino")
dist_classes(test_df,  TARGET, "Teste")

# Modelo KNN
K     = 5
model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn",    KNeighborsClassifier(n_neighbors=K, weights="distance")),
])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\n=== KNN ===")
print("Features usadas:", FEATURES)
print("Acurácia:", accuracy_score(y_test, y_pred))
print("\nRelatório:")
print(classification_report(y_test, y_pred, target_names=le_all.classes_))
print("Matriz de confusão (real × previsto):")
print(confusion_matrix(y_test, y_pred))

test_df["classe_prevista_knn"] = le_all.inverse_transform(y_pred)
display(test_df[["aluno"] + FEATURES + [TARGET, "classe_prevista_knn"]])

# ─────────────────────────────────────────────
# 5. ÁRVORE DE DECISÃO
# ─────────────────────────────────────────────
tree = DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE)
tree.fit(X_train, y_train)
y_pred_tree = tree.predict(X_test)

print("\n=== Árvore de Decisão ===")
print("Features usadas:", FEATURES)
print("Acurácia:", accuracy_score(y_test, y_pred_tree))
print("\nRelatório:")
print(classification_report(y_test, y_pred_tree, target_names=le_all.classes_))
print("Matriz de confusão (real × previsto):")
print(confusion_matrix(y_test, y_pred_tree))

test_df["classe_prevista_arvore"] = le_all.inverse_transform(y_pred_tree)
display(test_df[["aluno"] + FEATURES + [TARGET, "classe_prevista_arvore"]])

plt.figure(figsize=(18, 10))
plot_tree(
    tree,
    feature_names=FEATURES,
    class_names=list(le_all.classes_),
    filled=True,
    rounded=True,
    impurity=True,
)
plt.title("Árvore de Decisão (max_depth=3) — Situação do Aluno")
plt.show()

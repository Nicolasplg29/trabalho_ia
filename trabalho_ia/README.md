# 📚 KNN + Árvore de Decisão — Notas de Alunos

Atividade prática de Machine Learning utilizando os algoritmos **KNN** e **Árvore de Decisão** para classificar a situação escolar de alunos com base em notas e frequência.

## 📊 Base de Dados

A base está hospedada no Google Sheets (acesso público) e é lida diretamente no código via URL de exportação TSV.

| Coluna | Tipo | Descrição |
|---|---|---|
| `aluno` | texto | Nome do aluno |
| `nota_matematica` | numérico | Nota de 0 a 10 |
| `nota_portugues` | numérico | Nota de 0 a 10 |
| `nota_ciencias` | numérico | Nota de 0 a 10 |
| `frequencia_pct` | numérico | % de presença |
| `situacao` | classe | `aprovado` / `recuperacao` / `reprovado` |

## 🧠 Algoritmos Utilizados

- **KNN (K-Nearest Neighbors)** — k=5, pesos por distância
- **Árvore de Decisão** — profundidade máxima 3

## 🗂️ Estrutura do Projeto

```
📁 repositorio/
├── atividade_knn_arvore.py   # Código principal
└── README.md
```

## ▶️ Como executar

1. Abra o arquivo no **Google Colab**
2. Execute os blocos em ordem
3. Para testar diferentes combinações de features, altere a linha:

```python
FEATURES = FEATURE_SETS["AD"]   # "AB", "AC", "AD", "BCD" ou "ABCD"
```

## 📦 Dependências

```
pandas
numpy
matplotlib
scikit-learn
```

Todas já disponíveis no Google Colab — nenhuma instalação necessária.

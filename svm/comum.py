import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geral"))

from agregacao import INDICADORES_DESCONHECIDO, NOMINAIS_AGRUPADOS  # noqa: E402
from divisao_treino_teste import (CV, RANDOM_STATE, SCORING,  # noqa: E402
                                  carregar_treino_teste)
from tipagens import BINARIOS  # noqa: E402

UNIDADES = [f"Curricular units {sem} sem ({tipo})"
            for sem in ("1st", "2nd")
            for tipo in ("credited", "enrolled", "evaluations", "approved",
                         "grade", "without evaluations")]

NUMERICOS = [
    "Application order",
    "Age at enrollment",
    "Previous qualification (grade)",
    "Admission grade",
    *UNIDADES,
    "Unemployment rate",
    "Inflation rate",
    "GDP",
    "Mother's qualification",   # ordinal 0 a 3 (NaN = desconhecido)
    "Father's qualification",
]

BINARIOS_SVM = BINARIOS + INDICADORES_DESCONHECIDO

NOMINAIS = NOMINAIS_AGRUPADOS

__all__ = ["CV", "RANDOM_STATE", "SCORING", "carregar_treino_teste",
           "NUMERICOS", "BINARIOS_SVM", "NOMINAIS", "UNIDADES"]

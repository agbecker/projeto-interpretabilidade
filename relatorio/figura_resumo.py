"""Gera a figura do resumo de 1 página a partir das saídas do lote ctrl3c (arquivo/cross-run-experiments2-completo.ipynb)."""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AQUI = Path(__file__).parent
nb = json.load(open(AQUI.parent / "arquivo" / "cross-run-experiments2-completo.ipynb"))
txt = "".join("".join(o.get("text", "")) for o in nb["cells"][64]["outputs"])
flat = txt.split("CKA debiased flatten — só 'apple'")[1].split("CKA debiased GAP")[0]
linhas = {}
for l in flat.splitlines()[2:]:
    nums = re.findall(r"-?\d+\.\d+", l[40:])
    if len(nums) == 13:
        linhas[l[:40].strip()] = np.array([float(v) for v in nums])
piso = np.array([v for k, v in linhas.items() if k.startswith("piso")])
entre = {k.split(" [")[0]: v for k, v in linhas.items()
         if " × " in k and "(mesma" not in k and "aleatória" not in k and "própria" not in k}
aleat = np.array([v for k, v in linhas.items() if "aleatória" in k])
assert len(piso) == 6 and len(entre) == 15 and len(aleat) == 6, (len(piso), len(entre), len(aleat))
E = np.array(list(entre.values()))
camadas = ["1_1", "1_2", "2_1", "2_2", "3_1", "3_2", "3_3", "4_1", "4_2", "4_3", "5_1", "5_2", "5_3"]
x = np.arange(13)

plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.25), gridspec_kw={"width_ratios": [1, 1.05]})
for V, cor, rot in ((piso, "#2a78d6", "mesmo parceiro, seeds diferentes (piso)"),
                    (E, "#e34948", "parceiros diferentes (15 pares)"),
                    (aleat, "#6b6a66", "rede treinada × rede aleatória")):
    a1.fill_between(x, V.min(0), V.max(0), color=cor, alpha=0.18, lw=0)
    a1.plot(x, V.mean(0), "-o", ms=2.5, lw=1.2, color=cor, label=rot)
a1.set_xticks(x)
a1.set_xticklabels(camadas, fontsize=6)
a1.set_xlabel("camada conv (bloco_índice)")
a1.set_ylabel("CKA de 'apple'")
a1.set_ylim(0, 1.02)
a1.grid(alpha=0.3)
a1.legend(frameon=False, fontsize=6, loc="lower left")
a1.set_title("(a) similaridade da representação por camada", fontsize=8)

j = camadas.index("4_3")
piso_cfg = {k.replace("piso ", "").split(" (")[0]: v for k, v in linhas.items() if k.startswith("piso")}
delta = {}
for k, v in entre.items():
    a, b = k.split(" × ")
    delta[k] = (piso_cfg[a][j] + piso_cfg[b][j]) / 2 - v[j]
ordem = sorted(delta, key=delta.get)
rot = lambda k: k.replace("orange+hue_gray", "orange s/ cor")
cores = ["#e34948" if "hue_gray" in k else "#8f5a2a" if "otter" in k else "#9a9994" for k in ordem]
a2.barh(range(len(ordem)), [delta[k] for k in ordem], color=cores)
a2.set_yticks(range(len(ordem)))
a2.set_yticklabels([rot(k) for k in ordem], fontsize=5.8)
a2.set_xlabel("Δ = piso − CKA entre parceiros (conv4_3)")
a2.set_title("(b) quanto 'apple' muda em cada par\n(vermelho: com orange sem cor; marrom: com otter)", fontsize=7.5)
a2.grid(axis="x", alpha=0.3)
plt.tight_layout(pad=0.3)
fig.savefig(AQUI / "figura_resumo.pdf")
print({k: round(v, 2) for k, v in sorted(delta.items(), key=lambda kv: -kv[1])})

"""Análises do experimento das frutas no Fruits-360 (os modelos vêm de frutas.py), na ordem do PROTOCOLO.md.

É o cifar100/analises.py adaptado ao Fruits-360 (96 × 96 px, fundo branco); as funções têm os mesmos nomes e as
mesmas saídas, para que os dois notebooks possam ser comparados lado a lado. Diferenças:
- as transformações de pistas (4.3) são as mesmas do CIFAR-100, escaladas para 96 px (blocos de 24 px = a mesma
  grade 4 × 4; desfoque σ = 4,5 px = 1,5 px × 3);
- 4.3 tem duas medidas a mais, possíveis só com o fundo branco: pistas_objeto (as transformações aplicadas só à
  fruta) e conflito (silhueta de uma fruta com a casca de outra, o "conflito de pistas" do protocolo);
- a especificidade (4.5) usa as sondas do Fruits-360 (cereja e romã; neutras = fr.sondas_neutras()).

Desenho por adição: base = maçã + noz (âncora) + outros; nulo = base + abacaxi; cada rival somado sozinho à
base ('com_<rival>'), em ranking de semelhança definido a priori (fr.RIVAIS); os extremos também sem 'outros'.

Núcleo (seção 4 do protocolo):
- 4.1 desempenho: desenho, acuracia, matriz_confusao
- 4.2 CKA: cka_camadas, piso_por_condicao, efeito_rivais (efeito líquido e dose–resposta contra o ranking)
- 4.3 dependência de pistas: dependencia_pistas (usa transformacoes), pistas_objeto, conflito
- 4.4 complexidade: dimensionalidade (o CRAFT fica em conceitos/)
- 4.5 especificidade: especificidade, destino
Fora do núcleo (seção 7): estímulos sintéticos, feature visualization, canais e tipicidade.

Regras do protocolo: o efeito do rival X é sempre base × com_X, e o efeito líquido é esse efeito menos o do nulo
(base × nulo). Duas condições com rivais diferentes nunca são comparadas entre si (seria uma troca). O efeito de
'outros' é com_X × com_X_sem_outros, só nos extremos.

Cada função calcula, desenha (e salva em figuras/) e devolve tabelas. As figuras usam a média sobre as sementes
válidas de cada condição (frutas.sementes_validas); os pontos individuais mostram a variação entre sementes.
"""
import json
from itertools import combinations, permutations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import frutas as fr
import f360
from common import conv_layers

import sys  # noqa: E402
sys.path.insert(0, str(fr.REPO / "cka"))
import cka as ckalib  # noqa: E402  (biblioteca de CKA compartilhada do repositório)

FIG = fr.AQUI / "figuras"
RES = fr.AQUI / "resultados"
# cores: rivais pelo ranking (1 = escuro, 8 = claro); base cinza; nulo preto. Sem 'outros': linha tracejada e
# marcador vazado.
_CORES_RANK = plt.get_cmap("viridis")(np.linspace(0.0, 0.88, len(fr.RIVAIS)))
COR_RIVAL = {r: _CORES_RANK[k] for k, r in enumerate(fr.RIVAIS)}
COR = {c: ("#8a8984" if fr.TIPO[c] == "base" else "#111111" if fr.TIPO[c] == "nulo" else COR_RIVAL[fr.RIVAL[c]])
       for c in fr.CONDICOES}
MARCA = {c: {"base": "s", "nulo": "X", "rival": "o"}[fr.TIPO[c]] for c in fr.CONDICOES}
LINHA = {c: "-" if fr.MUNDO[c] == "com" else "--" for c in fr.CONDICOES}
TINTA, TINTA2, GRADE = "#222222", "#666666", "#e6e6e3"
NOME_PT = fr.NOME_PT
SONDAS_PARECIDAS = fr.SONDAS_PARECIDAS                     # cereja e romã, nunca treinadas (PROTOCOLO.md, 4.5)
CAMADAS_PRINCIPAIS = ["conv5_3", "fc1"]                     # camadas do teste principal (PROTOCOLO.md, seção 5)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TINTA2, "xtick.color": TINTA2,
                     "ytick.color": TINTA2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9.5, "axes.titlecolor": TINTA, "axes.titlelocation": "left"})
_MEM = {}


def _salvar(fig, nome):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{nome}.png", dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def condicoes():
    """Condições com pelo menos 2 sementes válidas (treinadas e acima do limiar de exclusão), na ordem: base, nulo,
    rivais pelo ranking, extremos sem 'outros'."""
    return [c for c in fr.CONDICOES if len(fr.sementes_validas(c)) >= 2]


def _ms(v):
    v = np.asarray(v, float)
    return f"{np.nanmean(v):.2f} ± {np.nanstd(v):.2f}"


def _pt(c):
    return NOME_PT.get(c, c)


def _mfc(c):
    """Cor de preenchimento do marcador: cheio no mundo com 'outros', vazado no mundo sem."""
    return COR[c] if fr.MUNDO[c] == "com" else "white"


def _rivais_com(cs):
    """Rivais cuja condição com 'outros' está disponível, na ordem do ranking."""
    return [r for r in fr.RIVAIS if f"com_{r}" in cs]


def _contrastes(cs):
    """Os únicos pares de condições que medem efeitos (PROTOCOLO.md, 1.5): base × nulo, base × com_X e, nos
    extremos, com_X × com_X_sem_outros. Devolve [(a, b, efeito, tipo)], tipo ∈ {'nulo', 'rival', 'outros'}."""
    pares = []
    if "base" in cs and "nulo" in cs:
        pares.append(("base", "nulo", "nulo", "nulo"))
    if "base" in cs:
        pares += [("base", f"com_{r}", r, "rival") for r in _rivais_com(cs)]
    pares += [(fr.PAR_OUTROS[c], c, fr.RIVAL[c], "outros") for c in cs
              if fr.MUNDO[c] == "sem" and fr.PAR_OUTROS[c] in cs]
    return pares


def _spearman_perm(x, y):
    """Spearman entre x e y, com p bilateral por permutação de y (exata até 8 pontos; 20 000 sorteios acima)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3:
        return np.nan, np.nan, n
    rx, ry = rankdata(x), rankdata(y)
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:                    # efeito constante: ρ indefinido
        return np.nan, np.nan, n
    rho = np.corrcoef(rx, ry)[0, 1]
    if n <= 8:
        perms = np.array(list(permutations(ry)))
    else:
        rng = np.random.default_rng(0)
        perms = np.array([rng.permutation(ry) for _ in range(20000)])
    rp = (perms - perms.mean(1, keepdims=True)) @ (rx - rx.mean())
    rp /= np.linalg.norm(perms - perms.mean(1, keepdims=True), axis=1) * np.linalg.norm(rx - rx.mean())
    return float(rho), float(np.mean(np.abs(rp) >= abs(rho) - 1e-12)), n


def _dose(valores, rotulo):
    """valores: {rival: efeito líquido}. Devolve uma linha com ρ de Spearman (ranking × efeito), p e n."""
    rs = [r for r in fr.RIVAIS if r in valores]
    rho, p, n = _spearman_perm([fr.RANKING[r] for r in rs], [valores[r] for r in rs])
    return {"medida": rotulo, "ρ (ranking × efeito líquido)": rho, "p (permutação)": p, "rivais": n}


def _espalhadas(N, n):
    """n índices espalhados entre 0 e N − 1 (as imagens de teste estão em ordem de variedade)."""
    return np.linspace(0, N - 1, n).round().astype(int)


def amostras(n=8):
    """Exemplos de teste de cada classe usada no experimento (e das sondas parecidas)."""
    classes = [fr.REFERENCIA, fr.ANCORA, fr.ANCORA_NULO, *fr.RIVAIS, "outros", *SONDAS_PARECIDAS]
    fig, axs = plt.subplots(len(classes), n, figsize=(1.0 * n, 1.05 * len(classes)))
    for i, c in enumerate(classes):
        X = fr.imagens_teste(c)
        X = X[_espalhadas(len(X), n)]
        for j in range(n):
            axs[i, j].imshow(X[j].permute(1, 2, 0).numpy()); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        rot = _pt(c) + (f" ({fr.RANKING[c]})" if c in fr.RANKING else "")
        axs[i, 0].set_ylabel(rot, fontsize=8)
    fig.tight_layout(pad=0.2)
    _salvar(fig, "amostras")


def desenho():
    """Tabela das condições do protocolo: classes, tipo, ranking do rival, épocas e sementes treinadas/válidas."""
    linhas = []
    for c, cl in fr.CONDICOES.items():
        treinadas = [s for s in fr.SEMENTES if (fr.run_dir(c, s) / "model_final.pt").is_file()]
        r = fr.RIVAL[c]
        papel = {"base": "controle", "nulo": "efeito de mais uma classe"}.get(fr.TIPO[c], f"efeito de {_pt(r)}")
        if fr.MUNDO[c] == "sem":
            papel = f"efeito de 'outros' dado {_pt(r)}"
        linhas.append({"condição": c, "papel na análise": papel, "ranking": fr.RANKING.get(r, "–"),
                       "mundo": fr.MUNDOS[fr.MUNDO[c]], "classes": " · ".join(_pt(k) for k in cl), "K": len(cl),
                       "épocas": fr.epocas_da(c), "treinadas": len(treinadas), "válidas": len(fr.sementes_validas(c))})
    return pd.DataFrame(linhas).set_index("condição")


# ======================================================================================
# 4.1 desempenho
# ======================================================================================
def acuracia():
    """Acurácia de teste (última época) global e por classe, média ± dp das sementes válidas. A coluna 'rival' é a
    acurácia do rival de cada condição. As redes abaixo de LIMIAR_EXCLUSAO aparecem em _MEM['acuracia'] (coluna
    'excluída'), mas não entram no resumo."""
    linhas = []
    for c in fr.CONDICOES:
        validas = fr.sementes_validas(c)
        for s in fr.SEMENTES:
            arq = fr.run_dir(c, s) / "test_metrics.json"
            if not arq.is_file():
                continue
            m = json.loads(arq.read_text(encoding="utf-8"))
            f = m["final"]
            pc = f["per_class"]
            linhas.append({"condição": fr.TITULO[c], "semente": s, "excluída": s not in validas, "teste": f["test_acc"],
                           "maçã": pc[fr.REFERENCIA], f"{NOME_PT[fr.ANCORA]} (âncora)": pc.get(fr.ANCORA, np.nan),
                           "rival": pc.get(fr.RIVAL[c], np.nan) if fr.RIVAL[c] else np.nan,
                           f"{NOME_PT[fr.ANCORA_NULO]} (nulo)": pc.get(fr.ANCORA_NULO, np.nan), "outros": pc.get("outros", np.nan),
                           "época da melhor validação": m["melhor_val"]["epoch"]})
    df = pd.DataFrame(linhas)
    _MEM["acuracia"] = df
    if df.empty:
        return df
    resumo = (df[~df["excluída"]].drop(columns=["semente", "excluída"])
              .groupby("condição", sort=False).agg(_ms))
    resumo["excluídas"] = df.groupby("condição", sort=False)["excluída"].sum()
    # curvas de validação (convergência); o eixo x é a fração do treino, porque K = 3 treina por mais épocas
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for c in condicoes():
        H = np.array([json.load(open(fr.run_dir(c, s) / "history.json"))["val_acc"] for s in fr.sementes_validas(c)])
        x = np.arange(1, H.shape[1] + 1) / H.shape[1]
        ax.plot(x, H.mean(0), color=COR[c], lw=1.4, ls=LINHA[c], label=fr.TITULO[c])
    ax.set_xlabel("fração do treino (mesmo número de passos em todas as condições)"); ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("acurácia de validação")
    ax.yaxis.grid(True, color=GRADE); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_title("Validação ao longo do treino (média das sementes válidas)")
    _salvar(fig, "curvas_validacao")
    return resumo


def matriz_confusao():
    """Matriz de confusão no teste de cada condição (linhas = classe verdadeira, normalizadas; média das sementes
    válidas). Devolve, por condição, para onde vão as maçãs (linha da maçã) e o que vira maçã (coluna da maçã)."""
    cs = condicoes()
    linhas, mats = [], {}
    for c in cs:
        classes = fr.CONDICOES[c]
        _, _, (Xte, yte) = fr.dados_tarefa(classes)
        yte = yte.numpy()
        Ms = []
        for s in fr.sementes_validas(c):
            pred = fr.logits(fr.carregar(c, s), Xte).argmax(1)
            M = np.zeros((len(classes), len(classes)))
            np.add.at(M, (yte, pred), 1)
            Ms.append(M / M.sum(1, keepdims=True))
        mats[c] = np.mean(Ms, 0)
        ia = classes.index(fr.REFERENCIA)
        for k, cl in enumerate(classes):
            if k == ia:
                continue
            linhas.append({"condição": fr.TITULO[c], "classe": _pt(cl),
                           "maçã → classe (%)": round(100 * mats[c][ia, k], 1),
                           "classe → maçã (%)": round(100 * mats[c][k, ia], 1)})
    ncol = 4
    nlin = max(1, -(-len(cs) // ncol))
    fig, axs = plt.subplots(nlin, ncol, figsize=(2.6 * ncol, 2.6 * nlin), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for k, c in enumerate(cs):
        ax = axs[k // ncol, k % ncol]; ax.axis("on")
        M = mats[c]; cl = [_pt(x) for x in fr.CONDICOES[c]]
        ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
        for a in range(len(cl)):
            for b in range(len(cl)):
                ax.text(b, a, f"{100 * M[a, b]:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if M[a, b] > 0.55 else TINTA)
        ax.set_xticks(range(len(cl)), cl, rotation=45, ha="right", fontsize=6.5)
        ax.set_yticks(range(len(cl)), cl, fontsize=6.5)
        ax.set_title(fr.TITULO[c], fontsize=7.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("Matriz de confusão no teste (% da classe verdadeira, linha; média das sementes válidas)",
                 fontsize=9, x=0.02, ha="left")
    fig.tight_layout(pad=0.4)
    _salvar(fig, "matriz_confusao")
    _MEM["matriz_confusao"] = mats
    return pd.DataFrame(linhas).set_index(["condição", "classe"])


# ======================================================================================
# para onde vão as imagens (apoio a 4.1 e 4.5)
# ======================================================================================
SONDAS = [fr.REFERENCIA, *fr.RIVAIS, *SONDAS_PARECIDAS, "outros"]


def destino():
    """Fração das imagens de teste de cada classe-sonda classificada como maçã e como 'outros'."""
    linhas = []
    for c in condicoes():
        for s in fr.sementes_validas(c):
            m = fr.carregar(c, s)
            for sonda in SONDAS:
                P = fr.probs(m, fr.imagens_teste(sonda))
                pred = P.argmax(1)
                linhas.append({"cond": c, "semente": s, "sonda": sonda,
                               "→ maçã": (pred == m.classes.index(fr.REFERENCIA)).mean(),
                               "→ outros": (pred == m.classes.index("outros")).mean() if "outros" in m.classes else np.nan,
                               "p(maçã) média": P[:, m.classes.index(fr.REFERENCIA)].mean()})
    df = pd.DataFrame(linhas)
    _MEM["destino"] = df
    conds = condicoes()
    fig, axs = plt.subplots(1, 2, figsize=(13, 0.42 * len(conds) + 1.3), gridspec_kw={"wspace": 0.08})
    for ax, col, cmap in zip(axs, ("→ maçã", "→ outros"), ("Reds", "Greys")):
        M = df.groupby(["cond", "sonda"])[col].mean().unstack().loc[conds, SONDAS].values
        ax.imshow(np.nan_to_num(M, nan=0), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i, c in enumerate(conds):
            for j, sonda in enumerate(SONDAS):
                treinada = sonda in fr.CONDICOES[c]
                txt = "–" if np.isnan(M[i, j]) else f"{100 * M[i, j]:.0f}" + ("*" if treinada else "")
                ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                        color="white" if (not np.isnan(M[i, j]) and M[i, j] > 0.55) else TINTA)
        ax.set_xticks(range(len(SONDAS)), [_pt(s) for s in SONDAS], rotation=35, ha="right")
        ax.set_yticks(range(len(conds)), [fr.TITULO[c] for c in conds] if ax is axs[0] else [])
        ax.set_title(f"% das imagens de teste classificadas {col[2:]}")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(0.1, -0.06, "* = classe presente no treino daquela condição · média das sementes válidas · cada coluna = "
                         f"{fr.N_TESTE} imagens de teste da classe", fontsize=7.5, color=TINTA2)
    _salvar(fig, "destino")
    tab = df.groupby(["cond", "sonda"])[["→ maçã", "p(maçã) média"]].agg(_ms).unstack(0)
    return tab


# ======================================================================================
# 4.2 CKA com piso de ruído entre sementes
# ======================================================================================
def _centrar_gram(g):
    """Centralização não enviesada (Kornblith et al., 2019; Song et al., 2012), de ../cka/cka.py."""
    return ckalib.centrar_gram(g, debiased=True)


def cka(gx, gy):
    """CKA linear debiased entre duas matrizes de Gram (N × N)."""
    a, b = _centrar_gram(gx), _centrar_gram(gy)
    return float(a.ravel() @ b.ravel() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _grams(classe):
    chave = f"grams_{classe}"
    if chave in _MEM:
        return _MEM[chave]
    X = fr.imagens_teste(classe)
    modelos = fr.todos(condicoes()) + [fr.aleatoria(i) for i in range(3)]
    G, nomes, conds = [], [], []
    for m in modelos:
        A = fr.ativacoes(m, X)
        G.append(np.stack([(A[c].double() @ A[c].double().T).cpu().numpy() for c in fr.CAMADAS]))
        nomes.append(m.nome); conds.append(m.cond)
    G = np.stack(G)                                                  # modelos × camadas × N × N
    n, L = len(modelos), len(fr.CAMADAS)
    M = np.ones((L, n, n))
    for li in range(L):
        Gc = [_centrar_gram(G[i, li]) for i in range(n)]
        Nn = [np.linalg.norm(g) for g in Gc]
        for i, j in combinations(range(n), 2):
            M[li, i, j] = M[li, j, i] = float(Gc[i].ravel() @ Gc[j].ravel() / (Nn[i] * Nn[j] + 1e-12))
    _MEM[chave] = (M, nomes, np.array(conds))
    return _MEM[chave]


def _pares(conds, a, b):
    ia, ib = np.flatnonzero(conds == a), np.flatnonzero(conds == b)
    if a == b:
        return [(i, j) for i, j in combinations(ia, 2)]
    return [(i, j) for i in ia for j in ib]


def cka_camadas(classe=fr.REFERENCIA):
    """CKA por camada: entre sementes da mesma condição (piso), nos contrastes do protocolo (base × nulo e base ×
    com_X) e contra redes sem treino."""
    M, nomes, conds = _grams(classe)
    cs = condicoes()
    dentro = [p for c in cs for p in _pares(conds, c, c)]
    entre = [p for a, b, _, t in _contrastes(cs) if t != "outros" for p in _pares(conds, a, b)]
    aleat = [(i, j) for i in np.flatnonzero(conds != "aleatoria") for j in np.flatnonzero(conds == "aleatoria")]
    x = np.arange(len(fr.CAMADAS))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for pares, cor, rot in ((dentro, "#2a78d6", "mesma condição, sementes diferentes (piso)"),
                            (entre, "#e34948", "base × (base + uma classe)"),
                            (aleat, "#52514e", "rede treinada × rede sem treino")):
        if not pares:
            continue
        V = np.array([[M[li, i, j] for i, j in pares] for li in range(len(fr.CAMADAS))])
        ax.plot(x, V.mean(1), "-o", ms=4, color=cor, lw=2, label=rot, markeredgecolor="white")
        ax.fill_between(x, V.min(1), V.max(1), color=cor, alpha=0.13, lw=0)
    ax.set_xticks(x, [c.replace("conv", "") for c in fr.CAMADAS])
    ax.set_xlabel("camada"); ax.set_ylabel(f"CKA debiased ({_pt(classe)})"); ax.set_ylim(-0.05, 1.02)
    ax.yaxis.grid(True, color=GRADE); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title(f"Representação de '{_pt(classe)}' ({len(fr.imagens_teste(classe))} imagens de teste): "
                 "linha = média, faixa = mín–máx")
    _salvar(fig, f"cka_camadas_{classe}")
    tab = pd.DataFrame({rot: [_ms([M[li, i, j] for i, j in pares]) if pares else "–" for li in range(len(fr.CAMADAS))]
                        for pares, rot in ((dentro, "piso (mesma condição)"), (entre, "base × (base + 1)"),
                                           (aleat, "× sem treino"))}, index=fr.CAMADAS)
    return tab


def _permutacao(Mli, ia, ib):
    """Teste de permutação exato (de ../cka/cka.py): embaralha os rótulos de condição entre as redes de duas
    condições. Estatística = média dos pares dentro das condições − média dos pares entre elas. Devolve (Δ, p)."""
    return ckalib.teste_permutacao(Mli, ia, ib)


def piso_por_condicao(classe=fr.REFERENCIA):
    """CKA médio entre as sementes de cada condição, por camada."""
    M, nomes, conds = _grams(classe)
    return pd.DataFrame({fr.TITULO[c]: [np.mean([M[li, i, j] for i, j in _pares(conds, c, c)])
                                        for li in range(len(fr.CAMADAS))] for c in condicoes()},
                        index=fr.CAMADAS).round(2)


def efeito_rivais(classe=fr.REFERENCIA):
    """Efeito de cada rival na representação da referência (PROTOCOLO.md, 4.2).

    Δ(X) = CKA médio dentro das condições − CKA médio entre 'base' e 'com_X', camada a camada, com p do teste de
    permutação exato e o critério conservador (todos os pares entre < todos os pares dentro). O efeito líquido é
    Δ(X) − Δ(nulo). A dose–resposta é o Spearman entre o ranking do rival e o efeito líquido, nas camadas
    principais (conv5_3 e fc1), com permutação sobre os rivais. O efeito de 'outros' é com_X × com_X_sem_outros.

    Devolve um dicionário com 'longa' (uma linha por contraste × camada), 'resumo' (Δ por camada, * = critério
    conservador, † = p < 0,05), 'líquido' (Δ − Δ nulo, camada × rival), 'dose_resposta' e 'outros'."""
    M, nomes, conds = _grams(classe)
    cs = condicoes()
    linhas = []
    for a, b, efeito, tipo in _contrastes(cs):
        ia, ib = np.flatnonzero(conds == a), np.flatnonzero(conds == b)
        for li, cam in enumerate(fr.CAMADAS):
            dentro = [M[li, i, j] for c in (a, b) for i, j in _pares(conds, c, c)]
            entre = [M[li, i, j] for i, j in _pares(conds, a, b)]
            d, p = _permutacao(M[li], ia, ib)
            linhas.append({"contraste": f"{fr.TITULO[a]} × {fr.TITULO[b]}", "tipo": tipo, "efeito": efeito,
                           "ranking": fr.RANKING.get(efeito, np.nan), "camada": cam, "Δ": d, "p": p,
                           "critério conservador": bool(dentro) and max(entre) < min(dentro),
                           "piso (média)": np.mean(dentro), "entre (média)": np.mean(entre)})
    longa = pd.DataFrame(linhas)
    if longa.empty:
        return {"longa": longa}
    marca = np.where(longa["critério conservador"], "*", np.where(longa.p < 0.05, "†", ""))
    longa["Δ (marcado)"] = [f"{d:.2f}{m}" for d, m in zip(longa["Δ"], marca)]
    base = longa[longa.tipo.isin(["nulo", "rival"])]
    resumo = base.pivot_table(index="camada", columns="efeito", values="Δ (marcado)", aggfunc="first")
    resumo = resumo.reindex(index=fr.CAMADAS, columns=[e for e in ["nulo", *fr.RIVAIS] if e in resumo.columns])
    delta = base.pivot_table(index="camada", columns="efeito", values="Δ", aggfunc="first").reindex(fr.CAMADAS)
    rivais = [r for r in fr.RIVAIS if r in delta.columns]
    nulo = delta["nulo"] if "nulo" in delta.columns else pd.Series(0.0, index=delta.index)
    liquido = pd.DataFrame({r: delta[r] - nulo for r in rivais}, index=fr.CAMADAS)
    dose = pd.DataFrame([dict(_dose(liquido.loc[cam].to_dict(), f"Δ CKA líquido, {cam}"), camada=cam)
                         for cam in CAMADAS_PRINCIPAIS])
    outros = longa[longa.tipo == "outros"].pivot_table(index="camada", columns="efeito", values="Δ (marcado)",
                                                        aggfunc="first").reindex(fr.CAMADAS)
    # figura (a): Δ por camada (com o nulo) e Δ líquido por camada, uma linha por rival
    x = np.arange(len(fr.CAMADAS))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"wspace": 0.18})
    for r in rivais:
        d = base[base.efeito == r].set_index("camada").loc[fr.CAMADAS]
        sig = d.p.values < 0.05
        rot = f"{fr.RANKING[r]}. {_pt(r)}"
        axs[0].plot(x, d["Δ"].values, "-", color=COR_RIVAL[r], lw=1.6, label=rot)
        axs[0].scatter(x[sig], d["Δ"].values[sig], color=COR_RIVAL[r], s=18, zorder=3)
        axs[1].plot(x, liquido[r].values, "-", color=COR_RIVAL[r], lw=1.6, label=rot)
    if "nulo" in delta.columns:
        axs[0].plot(x, delta["nulo"].values, "--", color="#111111", lw=1.6, label=fr.TITULO["nulo"])
    for ax, tit in zip(axs, ("Δ = piso − CKA base × (base + classe)", "Δ líquido = Δ(rival) − Δ(nulo)")):
        ax.axhline(0, color="#999999", lw=1)
        ax.set_xticks(x, [c.replace("conv", "") for c in fr.CAMADAS], fontsize=7.5); ax.set_xlabel("camada")
        ax.yaxis.grid(True, color=GRADE); ax.set_axisbelow(True)
        ax.set_title(tit)
    axs[1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5), title="ranking")
    fig.suptitle(f"'{_pt(classe)}': quanto a representação muda com cada rival (ponto = permutação p < 0,05)",
                 fontsize=9, x=0.02, ha="left", y=1.03)
    _salvar(fig, f"efeito_rivais_{classe}")
    # figura (b): dose–resposta nas camadas principais
    fig, axs = plt.subplots(1, len(CAMADAS_PRINCIPAIS), figsize=(4.2 * len(CAMADAS_PRINCIPAIS), 3.2),
                            squeeze=False)
    for ax, (_, lin) in zip(axs[0], dose.iterrows()):
        cam = lin["camada"]
        for r in rivais:
            ax.scatter(fr.RANKING[r], liquido.loc[cam, r], color=COR_RIVAL[r], s=40, zorder=3)
            ax.annotate(_pt(r), (fr.RANKING[r], liquido.loc[cam, r]), fontsize=7, color=TINTA2,
                        xytext=(3, 3), textcoords="offset points")
        ax.axhline(0, color="#999999", lw=1)
        ax.set_xticks(range(1, len(fr.RIVAIS) + 1)); ax.set_xlabel("ranking de semelhança (1 = mais parecido)")
        ax.yaxis.grid(True, color=GRADE); ax.set_axisbelow(True)
        ax.set_title(f"{cam}: ρ = {lin['ρ (ranking × efeito líquido)']:.2f}, p = {lin['p (permutação)']:.3f}")
    axs[0, 0].set_ylabel("Δ líquido")
    _salvar(fig, f"dose_resposta_cka_{classe}")
    _MEM[f"efeito_rivais_{classe}"] = longa
    return {"longa": longa, "resumo": resumo, "líquido": liquido.round(3), "dose_resposta": dose, "outros": outros}


# ======================================================================================
# 4.3 dependência de pistas
# ======================================================================================
PISTAS = {"cor": ["tons de cinza", "matiz +120°", "matiz +180°"],
          "forma": ["blocos 4×4 embaralhados"],
          "textura": ["desfoque (σ = 4,5)"]}


def dependencia_pistas(classe=fr.REFERENCIA, fonte="transformacoes", pistas=None, figura="dependencia_pistas"):
    """Quanto o acerto nas maçãs cai quando cada pista é tirada (PROTOCOLO.md, 4.3), por condição.

    fonte='transformacoes' usa as transformações da imagem inteira (as mesmas do CIFAR-100, PISTAS); fonte='objeto'
    usa as transformações só da fruta (pistas_objeto, PISTAS_OBJETO), possíveis graças ao fundo branco.

    queda(pista) = acerto original − acerto com a pista removida (média das transformações da pista). O efeito
    líquido do rival X é (queda em com_X − queda na base) − (queda no nulo − queda na base) = queda em com_X −
    queda no nulo. Devolve {'queda': condição × pista (média ± dp), 'líquido': rival × pista,
    'dose_resposta': Spearman do ranking com o efeito líquido de cada pista, 'outros': efeito de 'outros'}."""
    pistas = pistas or (PISTAS if fonte == "transformacoes" else PISTAS_OBJETO)
    PISTAS_ = pistas
    if fonte == "objeto":
        if "objeto" not in _MEM:
            pistas_objeto()
        df = _MEM["objeto"]
    else:
        if "transformacoes" not in _MEM or classe not in set(_MEM["transformacoes"].classe):
            transformacoes((classe,))
        df = _MEM["transformacoes"]
    df = df[df.classe == classe]
    orig = df[df["transformação"] == "original"].set_index(["cond", "semente"])["acerto"]
    linhas = []
    for (c, s), a0 in orig.items():
        d = df[(df.cond == c) & (df.semente == s)].set_index("transformação")["acerto"]
        lin = {"cond": c, "semente": s}
        for pista, ts in PISTAS_.items():
            lin[pista] = a0 - d.loc[ts].mean()
        linhas.append(lin)
    q = pd.DataFrame(linhas)
    _MEM[f"pistas_{fonte}"] = q
    cs = [c for c in condicoes() if c in set(q.cond)]
    media = q.groupby("cond")[list(PISTAS_)].mean().reindex(cs)
    liquido = pd.DataFrame({p: {r: media.loc[f"com_{r}", p] - media.loc["nulo", p] for r in _rivais_com(cs)}
                            for p in PISTAS_}) if "nulo" in media.index else pd.DataFrame()
    dose = pd.DataFrame([_dose(liquido[p].to_dict(), f"queda de acerto sem {p}") for p in PISTAS_]) \
        if not liquido.empty else pd.DataFrame()
    outros = pd.DataFrame({fr.RIVAL[c]: media.loc[c] - media.loc[fr.PAR_OUTROS[c]] for c in cs
                           if fr.MUNDO[c] == "sem" and fr.PAR_OUTROS[c] in media.index}).T
    # figura: queda por pista, rivais no eixo x pelo ranking; base e nulo como linhas de referência
    fig, axs = plt.subplots(1, len(PISTAS_), figsize=(4.2 * len(PISTAS_), 3.3), sharey=True,
                            gridspec_kw={"wspace": 0.06})
    for ax, p in zip(axs, PISTAS_):
        for ref, ls in (("base", ":"), ("nulo", "--")):
            if ref in media.index:
                ax.axhline(media.loc[ref, p], color=COR[ref], ls=ls, lw=1.2, label=fr.TITULO[ref])
        for c in cs:
            if fr.TIPO[c] != "rival":
                continue
            v = q[q.cond == c][p].values
            xr = fr.RANKING[fr.RIVAL[c]] + (0.18 if fr.MUNDO[c] == "sem" else 0)
            ax.errorbar(xr, v.mean(), yerr=v.std(), fmt=MARCA[c], color=COR[c], mfc=_mfc(c), ms=6, lw=1,
                        label=fr.TITULO[c] if p == list(PISTAS_)[-1] else None)
        ax.set_xticks(range(1, len(fr.RIVAIS) + 1), [f"{k}\n{_pt(r)}" for k, r in enumerate(fr.RIVAIS, 1)],
                      fontsize=6.5)
        ax.yaxis.grid(True, color=GRADE); ax.set_axisbelow(True)
        rho = dose.set_index("medida").loc[f"queda de acerto sem {p}"] if not dose.empty else None
        extra = f" (ρ = {rho.iloc[0]:.2f}, p = {rho.iloc[1]:.3f})" if rho is not None else ""
        ax.set_title(f"sem {p}{extra}")
    axs[0].set_ylabel("queda de acerto nas maçãs")
    axs[-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle("Dependência de pistas: quanto o acerto cai ao tirar cada pista (média ± dp das sementes; "
                 "marcador vazado = sem 'outros')", fontsize=9, x=0.02, ha="left", y=1.04)
    _salvar(fig, figura)
    tab = q.groupby("cond", sort=False)[list(PISTAS_)].agg(_ms).reindex(cs).rename(index=fr.TITULO)
    return {"queda": tab, "líquido": liquido.round(3), "dose_resposta": dose, "outros": outros.round(3)}


# --------------------------------------------------------------------------------------
# 4.3 no Fruits-360: transformações só da fruta (o fundo branco permite isolar o objeto)
# --------------------------------------------------------------------------------------
# Mesma lógica das transformações da imagem inteira, mas o fundo fica intacto; isso separa melhor as pistas:
# - cor: a fruta em tons de cinza e com o matiz girado;
# - forma: a casca da fruta (cor, textura e sombreamento) esticada num disco, que tira o contorno;
# - textura: a silhueta da fruta pintada com a sua cor média, que tira textura e sombreamento.
PISTAS_OBJETO = {"cor": ["fruta em cinza", "matiz +120° (fruta)", "matiz +180° (fruta)"],
                 "forma": ["casca num disco"],
                 "textura": ["silhueta na cor média"]}


def _mascaras(X):
    return np.stack([f360.mascara(x) for x in X])


def _matiz_objeto(X, M, graus):
    H = rgb_to_hsv(X / 255.0)
    H[..., 0] = np.where(M, (H[..., 0] + graus / 360) % 1, H[..., 0])
    return (hsv_to_rgb(H) * 255).round().astype(np.uint8)


def _cinza_objeto(X, M):
    g = (X @ np.array([0.299, 0.587, 0.114]))[..., None].repeat(3, -1)
    return np.where(M[..., None], g, X).round().astype(np.uint8)


def _silhueta(X, M, cinza=False):
    out = np.full_like(X, 255)
    for i in range(len(X)):
        out[i][M[i]] = np.array([128, 128, 128]) if cinza else X[i][M[i]].mean(0)
    return out


def _vestir(xB, mB, mA):
    """A aparência da fruta B (casca, cor, sombreamento) deformada até a caixa da silhueta A e recortada por ela.
    Pixels de A não cobertos pela fruta B recebem o pixel de B mais próximo. (De ../an360.py.)"""
    from PIL import Image
    from scipy import ndimage
    ys, xs = np.nonzero(mA)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    yb, xb = np.nonzero(mB)
    crop = xB[yb.min():yb.max() + 1, xb.min():xb.max() + 1]
    cm = mB[yb.min():yb.max() + 1, xb.min():xb.max() + 1]
    tam = (x1 - x0, y1 - y0)
    img = np.array(Image.fromarray(crop).resize(tam, Image.BILINEAR)).astype(float)
    msk = np.array(Image.fromarray(cm.astype(np.uint8) * 255).resize(tam, Image.NEAREST)) > 127
    er = ndimage.binary_erosion(msk, iterations=2)
    msk = er if er.any() else msk
    if (~msk).any() and msk.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~msk, return_indices=True)
        img = img[iy, ix]
    out = np.full((100, 100, 3), 255, np.uint8)
    reg = out[y0:y1, x0:x1]
    reg[mA[y0:y1, x0:x1]] = img[mA[y0:y1, x0:x1]].round().astype(np.uint8)
    return out


def _casca_no_disco(X, M, raio=36):
    yy, xx = np.mgrid[:100, :100]
    disco = (yy - 50) ** 2 + (xx - 50) ** 2 <= raio ** 2
    return np.stack([_vestir(X[i], M[i], disco) for i in range(len(X))])


def _uint8(classe):
    """Imagens de teste uint8 100 × 100 de uma classe e as máscaras da fruta."""
    chave = ("uint8", classe)
    if chave not in _MEM:
        X = fr._classe_dados(classe)[2]
        _MEM[chave] = (X, _mascaras(X))
    return _MEM[chave]


def sondas_objeto(classe=fr.REFERENCIA):
    """{nome: imagens uint8} com as transformações só da fruta."""
    chave = ("sondas_objeto", classe)
    if chave not in _MEM:
        X, M = _uint8(classe)
        S = {"original": X}
        for g in (60, 120, 180, 240):
            S[f"matiz +{g}° (fruta)"] = _matiz_objeto(X, M, g)
        S["fruta em cinza"] = _cinza_objeto(X, M)
        S["silhueta na cor média"] = _silhueta(X, M)
        S["silhueta cinza"] = _silhueta(X, M, cinza=True)
        S["casca num disco"] = _casca_no_disco(X, M)
        _MEM[chave] = S
    return _MEM[chave]


def exemplos_objeto(classe=fr.REFERENCIA, n=6):
    S = sondas_objeto(classe)
    sel = _espalhadas(len(S["original"]), n)
    fig, axs = plt.subplots(n, len(S), figsize=(1.05 * len(S), 1.1 * n))
    for j, (t, X) in enumerate(S.items()):
        for i, k in enumerate(sel):
            axs[i, j].imshow(X[k]); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        axs[0, j].set_title(t, fontsize=6.5, loc="center")
    fig.tight_layout(pad=0.2)
    _salvar(fig, f"exemplos_objeto_{classe}")


def pistas_objeto(classe=fr.REFERENCIA):
    """% das maçãs ainda classificadas como maçã depois de cada transformação só da fruta, por condição. Também
    mede o acerto 'sem outros' (ignorando a classe 'outros': entre as classes treinadas, a rede ainda escolheria
    maçã?). A dependência de pistas correspondente é dependencia_pistas(fonte='objeto')."""
    S = sondas_objeto(classe)
    Xs = {t: f360.reduzir(X, fr.TAM) for t, X in S.items()}
    linhas = []
    for c in condicoes():
        for s in fr.sementes_validas(c):
            m = fr.carregar(c, s)
            k = m.classes.index(classe)
            for t, X in Xs.items():
                P = fr.probs(m, X)
                pred = P.argmax(1)
                lin = {"classe": classe, "cond": c, "semente": s, "transformação": t, "acerto": (pred == k).mean()}
                if "outros" in m.classes:
                    Pf = P.copy(); Pf[:, m.classes.index("outros")] = -1
                    lin["acerto sem 'outros'"] = (Pf.argmax(1) == k).mean()
                else:
                    lin["acerto sem 'outros'"] = lin["acerto"]
                for j, cl in enumerate(m.classes):
                    lin[f"→ {cl}"] = (pred == j).mean()
                linhas.append(lin)
    df = pd.DataFrame(linhas)
    _MEM["objeto"] = df
    cs = condicoes()
    ts = list(S)
    fig, axs = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True, gridspec_kw={"hspace": 0.12})
    for ax, col, tit in zip(axs, ("acerto", "acerto sem 'outros'"),
                            ("% ainda classificada como maçã", "% maçã entre as classes treinadas (ignorando 'outros')")):
        for k, c in enumerate(cs):
            g = df[df.cond == c].groupby("transformação")[col]
            mu, sd = g.mean().loc[ts].values, g.std().loc[ts].values
            x = np.arange(len(ts)) + (k - (len(cs) - 1) / 2) * 0.065
            ax.errorbar(x, mu, yerr=sd, fmt=MARCA[c], color=COR[c], ms=4.5, lw=1, capsize=0, label=fr.TITULO[c],
                        markerfacecolor=_mfc(c), markeredgecolor=COR[c], markeredgewidth=0.8)
        ax.set_ylim(-0.03, 1.03); ax.yaxis.grid(True, color=GRADE); ax.set_axisbelow(True)
        ax.set_title(f"'{_pt(classe)}', transformações só da fruta: {tit}")
        ax.set_ylabel("média ± dp das sementes")
    axs[-1].set_xticks(range(len(ts)), ts, rotation=35, ha="right", fontsize=7.5)
    axs[0].legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _salvar(fig, "pistas_objeto")
    tab = df.groupby(["transformação", "cond"], sort=False)[["acerto", "acerto sem 'outros'"]].mean().unstack()
    return tab.loc[ts].rename(columns=fr.TITULO, level=1).round(2)


def conflito(n=150, semente=0):
    """Conflito de pistas (PROTOCOLO.md, 4.3): a silhueta de uma fruta com a aparência (casca, cor, sombreamento) de
    outra. Se a rede responde a fruta da silhueta, seguiu a forma; se responde a da casca, seguiu a casca.
    Viés de forma = forma / (forma + casca) (Geirhos et al., 2019), descartando as respostas 'outra classe'.

    - maçã × âncora (noz), nos dois sentidos: existe em todas as condições, então tem efeito de cada rival
      (com_X − nulo) e dose–resposta, como as outras medidas;
    - maçã × rival, nos dois sentidos: só existe nas condições com aquele rival (descritivo, sem contraste com a
      base).
    Devolve {'tabela', 'viés' (por condição e par), 'líquido' (par maçã × âncora), 'dose_resposta', 'outros'}."""
    rng = np.random.default_rng(semente)
    cs = condicoes()
    exemplos = {}

    def imagens(forma, casca):
        if (forma, casca) not in exemplos:
            XA, MA = _uint8(forma)
            XB, MB = _uint8(casca)
            ia, ib = rng.permutation(len(XA))[:n], rng.integers(0, len(XB), n)
            exemplos[(forma, casca)] = np.stack([_vestir(XB[b], MB[b], MA[a]) for a, b in zip(ia, ib)])
        return exemplos[(forma, casca)]

    linhas = []
    for c in cs:
        pares = [(fr.REFERENCIA, fr.ANCORA), (fr.ANCORA, fr.REFERENCIA)]
        if fr.RIVAL[c]:
            pares += [(fr.REFERENCIA, fr.RIVAL[c]), (fr.RIVAL[c], fr.REFERENCIA)]
        for s in fr.sementes_validas(c):
            m = fr.carregar(c, s)
            for forma, casca in pares:
                pred = fr.probs(m, f360.reduzir(imagens(forma, casca), fr.TAM)).argmax(1)
                pf, pc = (pred == m.classes.index(forma)).mean(), (pred == m.classes.index(casca)).mean()
                par = "âncora" if fr.ANCORA in (forma, casca) else "rival"
                linhas.append({"cond": c, "semente": s, "par": par, "forma": forma, "casca": casca,
                               "segue a forma": pf, "segue a casca": pc, "outra": 1 - pf - pc,
                               "viés de forma": pf / (pf + pc) if pf + pc > 0 else np.nan})
    df = pd.DataFrame(linhas)
    _MEM["conflito"] = (df, exemplos)
    # viés de forma por rede: média dos dois sentidos de cada par
    vies = df.groupby(["cond", "semente", "par"])["viés de forma"].mean().unstack("par")
    media = vies.groupby("cond").mean().reindex(cs)
    liquido = {r: media.loc[f"com_{r}", "âncora"] - media.loc["nulo", "âncora"] for r in _rivais_com(cs)} \
        if "nulo" in media.index else {}
    dose = pd.DataFrame([_dose(liquido, "viés de forma (maçã × âncora)")]) if liquido else pd.DataFrame()
    outros = pd.Series({fr.RIVAL[c]: media.loc[c, "âncora"] - media.loc[fr.PAR_OUTROS[c], "âncora"] for c in cs
                        if fr.MUNDO[c] == "sem" and fr.PAR_OUTROS[c] in media.index},
                       name="Δ viés, maçã × âncora (sem − com 'outros')", dtype=float)
    # figura (a): exemplos
    mostrar = [(fr.REFERENCIA, fr.ANCORA), (fr.ANCORA, fr.REFERENCIA)]
    mostrar += [p for r in ("pera", "tomate", "morango", "milho") for p in ((fr.REFERENCIA, r), (r, fr.REFERENCIA))]
    mostrar = [p for p in mostrar if p in exemplos]
    if mostrar:
        fig, axs = plt.subplots(2, len(mostrar), figsize=(1.2 * len(mostrar), 2.9), squeeze=False)
        for j, p in enumerate(mostrar):
            for i in range(2):
                axs[i, j].imshow(exemplos[p][i]); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
            axs[0, j].set_title(f"forma: {_pt(p[0])}\ncasca: {_pt(p[1])}", fontsize=6.3, loc="center")
        fig.tight_layout(pad=0.2)
        _salvar(fig, "conflito_exemplos")
    # figura (b): viés de forma por condição, nos dois pares
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"wspace": 0.2})
    for ax, par, tit in ((axs[0], "âncora", f"maçã × {_pt(fr.ANCORA)} (todas as condições)"),
                         (axs[1], "rival", "maçã × o rival da condição")):
        if par not in vies.columns:
            continue
        d = vies[par].reset_index().rename(columns={par: "v"})
        csp = [c for c in cs if d[d.cond == c].v.notna().any()]
        _barras(ax, d, "v", csp)
        ax.axhline(0.5, color="#999999", lw=1, ls="--")
        ax.set_ylim(0, 1); ax.set_title(f"viés de forma: {tit}")
    axs[0].set_ylabel("forma / (forma + casca)")
    fig.text(0.1, -0.42, "1 = sempre segue a silhueta · 0 = sempre segue a casca · média dos dois sentidos (forma de A "
                         "com casca de B e vice-versa) · barra = média, pontos = sementes", fontsize=7.5, color=TINTA2)
    _salvar(fig, "conflito_vies")
    tabela = df.groupby(["cond", "par", "forma", "casca"], sort=False)[["segue a forma", "segue a casca", "outra"]]
    tabela = (100 * tabela.mean()).round(0)
    return {"tabela": tabela, "viés": media.rename(index=fr.TITULO).round(2),
            "líquido": pd.Series(liquido, name="viés líquido (com_X − nulo)", dtype=float).round(3),
            "dose_resposta": dose, "outros": outros.round(3)}


# ======================================================================================
# 4.4 complexidade: dimensionalidade efetiva
# ======================================================================================
def _participation_ratio(A):
    """(Σλ)² / Σλ² dos autovalores da covariância das ativações (N × D), via a matriz de Gram centrada."""
    A = A.double()
    A = A - A.mean(0, keepdim=True)
    lam = torch.linalg.eigvalsh(A @ A.T).clamp(min=0)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def dimensionalidade(classe=fr.REFERENCIA):
    """Dimensionalidade efetiva (participation ratio) das ativações das imagens de teste da referência, por camada e
    por rede (PROTOCOLO.md, 4.4). Uma representação mais detalhada deve ocupar mais dimensões.

    O efeito líquido do rival X é PR(com_X) − PR(nulo). Devolve {'pr': condição × camada (média), 'líquido':
    camada × rival, 'dose_resposta' (camadas principais), 'longa' (uma linha por rede × camada)}."""
    chave = f"pr_{classe}"
    if chave not in _MEM:
        X = fr.imagens_teste(classe)
        linhas = []
        for c in condicoes():
            for s in fr.sementes_validas(c):
                A = fr.ativacoes(fr.carregar(c, s), X)
                linhas += [{"cond": c, "semente": s, "camada": cam, "PR": _participation_ratio(A[cam])}
                           for cam in fr.CAMADAS]
        _MEM[chave] = pd.DataFrame(linhas)
    longa = _MEM[chave]
    cs = condicoes()
    media = longa.groupby(["cond", "camada"])["PR"].mean().unstack().reindex(index=cs, columns=fr.CAMADAS)
    rivais = _rivais_com(cs)
    liquido = pd.DataFrame({r: media.loc[f"com_{r}"] - media.loc["nulo"] for r in rivais}) \
        if "nulo" in media.index else pd.DataFrame()
    dose = pd.DataFrame([dict(_dose(liquido.loc[cam].to_dict(), f"PR líquido, {cam}"), camada=cam)
                         for cam in CAMADAS_PRINCIPAIS]) if not liquido.empty else pd.DataFrame()
    x = np.arange(len(fr.CAMADAS))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"wspace": 0.2, "width_ratios": [1.6, 1]})
    for c in cs:
        axs[0].plot(x, media.loc[c].values, LINHA[c], color=COR[c], lw=1.4 if fr.TIPO[c] == "rival" else 2,
                    label=fr.TITULO[c])
    axs[0].set_xticks(x, [c.replace("conv", "") for c in fr.CAMADAS], fontsize=7.5); axs[0].set_xlabel("camada")
    axs[0].set_ylabel("dimensionalidade efetiva (PR)")
    axs[0].set_title(f"Dimensionalidade efetiva das ativações de '{_pt(classe)}'")
    axs[0].yaxis.grid(True, color=GRADE); axs[0].set_axisbelow(True)
    axs[0].legend(frameon=False, fontsize=6.5, ncol=2)
    if not liquido.empty:
        for cam, mk in zip(CAMADAS_PRINCIPAIS, ("o", "s")):
            for r in rivais:
                axs[1].scatter(fr.RANKING[r], liquido.loc[cam, r], color=COR_RIVAL[r], marker=mk, s=36, zorder=3)
            lin = dose.set_index("camada").loc[cam]
            axs[1].plot([], [], mk, color=TINTA2, label=f"{cam}: ρ = {lin.iloc[1]:.2f}, p = {lin.iloc[2]:.3f}")
        axs[1].axhline(0, color="#999999", lw=1)
        axs[1].set_xticks(range(1, len(fr.RIVAIS) + 1)); axs[1].set_xlabel("ranking (1 = mais parecido)")
        axs[1].set_ylabel("PR(com rival) − PR(nulo)")
        axs[1].legend(frameon=False, fontsize=7)
        axs[1].yaxis.grid(True, color=GRADE); axs[1].set_axisbelow(True)
        axs[1].set_title("Efeito líquido × ranking")
    _salvar(fig, f"dimensionalidade_{classe}")
    return {"pr": media.rename(index=fr.TITULO).round(1), "líquido": liquido.round(2), "dose_resposta": dose,
            "longa": longa}


# ======================================================================================
# 4.5 especificidade
# ======================================================================================
def _ativ_media(model, X, camadas, lote=250):
    mods = model.camadas()
    out = {c: [] for c in camadas}
    gs = [mods[c].register_forward_hook(
        lambda _m, _i, o, c=c: out[c].append((o.mean((2, 3)) if o.dim() == 4 else o).detach().float().cpu()))
        for c in camadas]
    try:
        with torch.no_grad():
            for i in range(0, len(X), lote):
                model(X[i:i + lote].to(fr.DEV))
    finally:
        for g in gs:
            g.remove()
    return {c: torch.cat(v).numpy() for c, v in out.items()}


def _sonda(A, B):
    X = np.concatenate([A, B]); y = np.r_[np.ones(len(A)), np.zeros(len(B))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=4000))
    return cross_val_score(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()


def sondas_neutras():
    """Variedades do Fruits-360 que nunca entram em nenhum treino (nem como rival, âncora ou em 'outros') e não são
    parecidas com a maçã nem com um rival (fr.sondas_neutras)."""
    return fr.sondas_neutras()


def _posicoes(cs):
    """Posições no eixo x: base, nulo | rivais pelo ranking | extremos sem 'outros' (com espaços entre os grupos)."""
    pos, k = {}, 0
    for grupo in (["base", "nulo"], [c for c in cs if fr.TIPO[c] == "rival" and fr.MUNDO[c] == "com"],
                  [c for c in cs if fr.MUNDO[c] == "sem"]):
        g = [c for c in grupo if c in cs]
        for c in g:
            pos[c] = k; k += 1
        if g:
            k += 0.6
    return pos


def _barras(ax, df, col, cs):
    """Barra = média; pontos = sementes. Sem 'outros' com hachura e marcadores vazados."""
    pos = _posicoes(cs)
    for c in cs:
        v = df[df.cond == c][col].values
        ax.bar(pos[c], np.nanmean(v), color=COR[c], width=0.62, alpha=0.35,
               hatch="///" if fr.MUNDO[c] == "sem" else None, edgecolor=COR[c], linewidth=0)
        ax.scatter(np.full(len(v), pos[c]) + np.linspace(-0.15, 0.15, len(v)), v, facecolor=_mfc(c), edgecolor=COR[c],
                   s=14, marker=MARCA[c], zorder=3, linewidth=0.8)
    ax.set_xticks([pos[c] for c in cs], [fr.TITULO[c] for c in cs], rotation=50, ha="right", fontsize=6.5)
    ax.yaxis.grid(True, color=GRADE); ax.set_axisbelow(True)
    return pos


def especificidade(sonda_linear=False):
    """Força (margem nas maçãs) e especificidade (PROTOCOLO.md, 4.5): a fração das sondas parecidas (flores
    vermelhas) e das neutras (nunca treinadas) classificada como maçã, com a linha de base de acaso 1/K.

    Devolve {'tabela': medidas por condição (média ± dp), 'dose_resposta': Spearman do ranking com o efeito
    líquido (com_X − nulo) de cada medida}. sonda_linear=True acrescenta sondas lineares maçã × pera / pimentão
    em conv4_3 e fc1 (fora do núcleo; lento)."""
    neutras = sondas_neutras()
    blocos = [(fr.REFERENCIA, fr.imagens_teste(fr.REFERENCIA))]
    blocos += [(sd, fr.imagens_teste(sd)) for sd in SONDAS_PARECIDAS]
    blocos += [("neutra", fr.imagens_variedade(v, n=fr.N_TESTE)) for v in neutras]
    X = torch.cat([b for _, b in blocos])
    yte = np.concatenate([[k] * len(b) for k, b in blocos])
    m_apple = yte == fr.REFERENCIA
    m_par = np.isin(yte, SONDAS_PARECIDAS)
    m_neu = yte == "neutra"
    linhas = []
    for c in condicoes():
        for s in fr.sementes_validas(c):
            m = fr.carregar(c, s)
            ia = m.classes.index(fr.REFERENCIA)
            L = fr.logits(m, X)
            margem = L[:, ia] - np.delete(L, ia, axis=1).max(1)
            pred = L.argmax(1)
            lin = {"cond": c, "semente": s, "acerto maçã": (pred[m_apple] == ia).mean(),
                   "margem nas maçãs": np.median(margem[m_apple]),
                   "parecidas → maçã (%)": 100 * (pred[m_par] == ia).mean(),
                   "neutras → maçã (%)": 100 * (pred[m_neu] == ia).mean(),
                   "acaso (%)": 100 / len(m.classes),
                   "AUC maçã × neutras": roc_auc_score(np.r_[np.ones(m_apple.sum()), np.zeros(m_neu.sum())],
                                                       np.r_[margem[m_apple], margem[m_neu]])}
            for sd in SONDAS_PARECIDAS:
                lin[f"{_pt(sd)} → maçã (%)"] = 100 * (pred[yte == sd] == ia).mean()
            if sonda_linear:
                Xa = X[m_apple]
                for viz in ("pera", "pimentao"):
                    Xv = fr.imagens_teste(viz)
                    Aa, Av = _ativ_media(m, Xa, ["conv4_3", "fc1"]), _ativ_media(m, Xv, ["conv4_3", "fc1"])
                    for cam in ("conv4_3", "fc1"):
                        lin[f"sonda maçã×{_pt(viz)} {cam}"] = _sonda(Aa[cam], Av[cam])
            linhas.append(lin)
    df = pd.DataFrame(linhas)
    _MEM["especificidade"] = df
    cs = condicoes()
    paineis = [("margem nas maçãs", "margem mediana nas maçãs\n(logit maçã − maior rival)"),
               ("parecidas → maçã (%)", "% das sondas parecidas (cereja,\nromã) classificadas como maçã"),
               ("neutras → maçã (%)", f"% das {len(neutras)} variedades neutras\nclassificadas como maçã"),
               ("AUC maçã × neutras", "AUC: maçãs × classes neutras\n(pela margem)")]
    fig, axs = plt.subplots(1, len(paineis), figsize=(4.3 * len(paineis), 3.6), gridspec_kw={"wspace": 0.35})
    for ax, (col, tit) in zip(axs, paineis):
        pos = _barras(ax, df, col, cs)
        if col.endswith("(%)"):
            for c in cs:                                             # linha de base: acaso = 1/K
                ax.hlines(100 / len(fr.CONDICOES[c]), pos[c] - 0.35, pos[c] + 0.35, color=TINTA2, lw=1, ls=":")
        if "AUC" in col:
            ax.set_ylim(min(0.5, df[col].min() - 0.02), 1.0)
        ax.set_title(tit, fontsize=8.5)
    fig.text(0.1, -0.36, "barra = média das sementes válidas; pontos = sementes; cor dos rivais = ranking (escuro = mais "
                         "parecido); hachura e marcador vazado = sem 'outros'; pontilhado = acaso (1/K).",
             fontsize=7.5, color=TINTA2)
    _salvar(fig, "especificidade")
    medidas = ["margem nas maçãs", "parecidas → maçã (%)", "neutras → maçã (%)", "AUC maçã × neutras"]
    media = df.groupby("cond")[medidas].mean()
    dose = pd.DataFrame([_dose({r: media.loc[f"com_{r}", col] - media.loc["nulo", col] for r in _rivais_com(cs)},
                               col) for col in medidas]) if "nulo" in media.index else pd.DataFrame()
    cols = [c for c in df.columns if c not in ("cond", "semente")]
    tabela = df.groupby("cond", sort=False)[cols].agg(_ms).rename(index=fr.TITULO).T
    return {"tabela": tabela, "dose_resposta": dose}


# ======================================================================================
# 7. FORA DO NÚCLEO (PROTOCOLO.md, seção 7): só depois de 4.1–4.5 nos três datasets
# ======================================================================================
# (as transformações abaixo também são usadas pela dependência de pistas, 4.3)


# ======================================================================================
# 7.1 dados sintéticos I: transformações de imagens reais
# ======================================================================================
def _hsv(X):
    return rgb_to_hsv(X.permute(0, 2, 3, 1).numpy().clip(0, 1))


def _de_hsv(H):
    return torch.tensor(hsv_to_rgb(H)).permute(0, 3, 1, 2).float()


def _matiz(X, graus):
    H = _hsv(X)
    H[..., 0] = (H[..., 0] + graus / 360) % 1
    return _de_hsv(H)


def _cinza(X):
    g = (X * torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    return g.repeat(1, 3, 1, 1)


def _embaralhar(X, n=4, semente=0):
    """Divide a imagem numa grade n × n (no CIFAR-100, blocos de 8 px em 32 px; aqui, de 24 px em 96 px) e embaralha
    os blocos."""
    g = torch.Generator().manual_seed(semente)
    S = X.shape[-1]
    bloco = S // n
    B = X.unfold(2, bloco, bloco).unfold(3, bloco, bloco)                 # N,3,n,n,b,b
    B = B.reshape(len(X), 3, n * n, bloco, bloco)
    out = torch.stack([B[i][:, torch.randperm(n * n, generator=g)] for i in range(len(X))])
    out = out.reshape(len(X), 3, n, n, bloco, bloco).permute(0, 1, 2, 4, 3, 5).reshape(len(X), 3, S, S)
    return out


def _desfocar(X, sigma=4.5):
    """Desfoque gaussiano. σ = 4,5 px em 96 px equivale ao σ = 1,5 px em 32 px do CIFAR-100."""
    r = int(3 * sigma)
    t = torch.arange(-r, r + 1).float()
    k = torch.exp(-t ** 2 / (2 * sigma ** 2)); k /= k.sum()
    X = F.conv2d(F.pad(X, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    return F.conv2d(F.pad(X, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)


TRANSFORMACOES = {
    "original": lambda X: X,
    "tons de cinza": _cinza,
    "matiz +60°": lambda X: _matiz(X, 60),
    "matiz +120°": lambda X: _matiz(X, 120),
    "matiz +180°": lambda X: _matiz(X, 180),
    "matiz +240°": lambda X: _matiz(X, 240),
    "blocos 4×4 embaralhados": _embaralhar,
    "desfoque (σ = 4,5)": _desfocar,
    "só a cor média": lambda X: X.mean((2, 3), keepdim=True).expand_as(X).clone(),
}


def transformacoes(classes=(fr.REFERENCIA,)):
    """% das imagens de teste ainda classificadas corretamente depois de cada transformação. Uma classe que não
    está no treino de uma condição (por exemplo, a pera fora de 'com_pear') é pulada nessa condição. A dependência de
    pistas do núcleo (4.3, dependencia_pistas) é calculada a partir desta tabela."""
    linhas = []
    for classe in classes:
        X0 = fr.imagens_teste(classe)
        Xs = {t: f(X0) for t, f in TRANSFORMACOES.items()}
        for c in condicoes():
            if classe not in fr.CONDICOES[c]:
                continue
            for s in fr.sementes_validas(c):
                m = fr.carregar(c, s)
                k = m.classes.index(classe)
                for t, X in Xs.items():
                    pred = fr.probs(m, X).argmax(1)
                    lin = {"classe": classe, "cond": c, "semente": s, "transformação": t, "acerto": (pred == k).mean()}
                    for j, cl in enumerate(m.classes):
                        lin[f"→ {cl}"] = (pred == j).mean()
                    linhas.append(lin)
    df = pd.DataFrame(linhas)
    _MEM["transformacoes"] = df
    cs = condicoes()
    ts = list(TRANSFORMACOES)
    fig, axs = plt.subplots(1, len(classes), figsize=(6.2 * len(classes), 3.6), sharey=True, gridspec_kw={"wspace": 0.05})
    for ax, classe in zip(np.atleast_1d(axs), classes):
        cs_cl = [c for c in cs if classe in fr.CONDICOES[c]]
        for k, c in enumerate(cs_cl):
            g = df[(df.classe == classe) & (df.cond == c)].groupby("transformação")["acerto"]
            mu, sd = g.mean().loc[ts].values, g.std().loc[ts].values
            x = np.arange(len(ts)) + (k - (len(cs_cl) - 1) / 2) * 0.08
            ax.errorbar(x, mu, yerr=sd, fmt=MARCA[c], color=COR[c], ms=4.5, lw=1, capsize=0, label=fr.TITULO[c],
                        markerfacecolor=_mfc(c), markeredgecolor=COR[c], markeredgewidth=0.8)
        ax.set_xticks(range(len(ts)), ts, rotation=40, ha="right", fontsize=7.5)
        ax.set_ylim(-0.03, 1.03); ax.yaxis.grid(True, color=GRADE); ax.set_axisbelow(True)
        ax.set_title(f"'{_pt(classe)}': % ainda classificada como {_pt(classe)}")
    np.atleast_1d(axs)[0].set_ylabel("acerto (média ± dp das sementes)")
    np.atleast_1d(axs)[-1].legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _salvar(fig, "transformacoes")
    return df.groupby(["classe", "transformação", "cond"], sort=False)["acerto"].mean().unstack().rename(
        columns=fr.TITULO).loc[[(c, t) for c in classes for t in ts]].round(2)


def destino_transformacoes(transformacao="matiz +120°", classe=fr.REFERENCIA):
    """Para onde vão as imagens da classe depois de uma transformação (média das sementes)."""
    df = _MEM["transformacoes"]
    d = df[(df.classe == classe) & (df.transformação == transformacao)]
    cols = [c for c in d.columns if c.startswith("→ ")]
    return d.groupby("cond", sort=False)[cols].mean().rename(index=fr.TITULO).round(2).dropna(axis=1, how="all")


def exemplos_transformacoes(classe=fr.REFERENCIA, n=6):
    X0 = fr.imagens_teste(classe)
    X0 = X0[_espalhadas(len(X0), n)]
    fig, axs = plt.subplots(n, len(TRANSFORMACOES), figsize=(1.05 * len(TRANSFORMACOES), 1.1 * n))
    for j, (t, f) in enumerate(TRANSFORMACOES.items()):
        X = f(X0)
        for i in range(n):
            axs[i, j].imshow(X[i].permute(1, 2, 0).clamp(0, 1).numpy(), interpolation="nearest")
            axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        axs[0, j].set_title(t, fontsize=6.5, loc="center")
    fig.tight_layout(pad=0.2)
    _salvar(fig, f"exemplos_transformacoes_{classe}")


# ======================================================================================
# 7.2 dados sintéticos II: estímulos paramétricos
# ======================================================================================
FORMAS = ["redonda", "pera", "alongada", "quadrada"]
CORES_SINT = {"vermelho": (0.78, 0.10, 0.08), "verde": (0.45, 0.72, 0.16), "amarelo": (0.93, 0.80, 0.18),
              "laranja": (0.96, 0.55, 0.08)}
TEXTURAS = ["lisa com brilho", "porosa"]
CABINHO = ["com cabinho", "sem cabinho"]


def _mascara(forma, xx, yy, cx, cy, R):
    if forma == "redonda":
        d = np.hypot(xx - cx, yy - cy) / R
        return d <= 1, d, cy - R
    if forma == "alongada":
        d = np.hypot((xx - cx) / (0.72 * R), (yy - cy) / (1.18 * R))
        return d <= 1, d, cy - 1.18 * R
    if forma == "quadrada":
        h, rc = 0.88 * R, 0.22 * R
        qx, qy = np.abs(xx - cx) - (h - rc), np.abs(yy - cy) - (h - rc)
        dist = np.hypot(np.clip(qx, 0, None), np.clip(qy, 0, None)) + np.minimum(np.maximum(qx, qy), 0) - rc
        d = np.clip(np.maximum(np.abs(xx - cx), np.abs(yy - cy)) / h, 0, 1.5)
        return dist <= 0, d, cy - h
    # pera: cápsula afunilada entre um círculo pequeno (topo) e um grande (base)
    c1, r1 = np.array([cx, cy - 0.62 * R]), 0.5 * R
    c2, r2 = np.array([cx, cy + 0.28 * R]), 0.86 * R
    v = c2 - c1
    t = np.clip(((xx - c1[0]) * v[0] + (yy - c1[1]) * v[1]) / (v @ v), 0, 1)
    px, py = c1[0] + t * v[0], c1[1] + t * v[1]
    r = r1 + t * (r2 - r1)
    dist = np.hypot(xx - px, yy - py)
    return dist <= r, np.clip(dist / r, 0, 1.5), c1[1] - r1


def estimulos(n_por=12, semente=0, S=128):
    """Fatorial forma × cor × textura × cabinho, com posição, tamanho e fundo aleatórios. Devolve (X, tabela)."""
    rng = np.random.default_rng(semente)
    yy, xx = np.mgrid[0:S, 0:S].astype(float) + 0.5
    imgs, linhas = [], []
    for forma in FORMAS:
        for cor, rgb in CORES_SINT.items():
            for tex in TEXTURAS:
                for cab in CABINHO:
                    for _ in range(n_por):
                        cx, cy = S / 2 + rng.uniform(-6, 6), S / 2 + rng.uniform(-2, 8)
                        R = rng.uniform(34, 42)
                        fundo = np.full((S, S, 3), rng.uniform(0.78, 0.96)) * (1 + rng.uniform(-0.04, 0.04, 3))
                        fundo *= (1 - 0.06 * (yy / S))[..., None]
                        dentro, d, topo = _mascara(forma, xx, yy, cx, cy, R)
                        sombra = 0.55 + 0.45 * np.sqrt(np.clip(1 - np.clip(d, 0, 1) ** 2, 0, 1))
                        base = np.array(rgb) * (1 + rng.uniform(-0.06, 0.06, 3))
                        obj = base[None, None] * sombra[..., None]
                        if tex == "lisa com brilho":
                            hx, hy = cx - 0.35 * R, cy - 0.35 * R
                            brilho = 0.65 * np.exp(-((xx - hx) ** 2 + (yy - hy) ** 2) / (2 * (0.16 * R) ** 2))
                            obj = obj * (1 - brilho[..., None]) + brilho[..., None]
                        else:
                            ruido = rng.normal(0, 1, (S // 4, S // 4))
                            ruido = np.kron(ruido, np.ones((4, 4)))
                            obj = obj * (1 + 0.16 * ruido[..., None]) * 0.92
                        img = np.where(dentro[..., None], obj, fundo)
                        if cab == "com cabinho":
                            haste = (np.abs(xx - cx - 0.15 * (topo - yy)) < 0.06 * R) & (yy > topo - 0.32 * R) & (yy < topo + 0.1 * R)
                            img = np.where(haste[..., None], np.array([0.33, 0.22, 0.10]), img)
                        img = torch.tensor(np.clip(img, 0, 1)).permute(2, 0, 1).float()
                        imgs.append(F.interpolate(img[None], size=fr.TAM, mode="area")[0])
                        linhas.append({"forma": forma, "cor": cor, "textura": tex, "cabinho": cab})
    return torch.stack(imgs), pd.DataFrame(linhas)


def mostrar_estimulos():
    X, T = estimulos(n_por=1)
    fig, axs = plt.subplots(len(FORMAS) * 2, len(CORES_SINT) * 2, figsize=(8, 8))
    for i, forma in enumerate(FORMAS):
        for j, cor in enumerate(CORES_SINT):
            for a, tex in enumerate(TEXTURAS):
                for b, cab in enumerate(CABINHO):
                    k = T.index[(T.forma == forma) & (T.cor == cor) & (T.textura == tex) & (T.cabinho == cab)][0]
                    ax = axs[2 * i + a, 2 * j + b]
                    ax.imshow(X[k].permute(1, 2, 0).numpy(), interpolation="nearest")
                    ax.set_xticks([]); ax.set_yticks([])
    for i, forma in enumerate(FORMAS):
        axs[2 * i, 0].set_ylabel(f"{forma}\nlisa", fontsize=7); axs[2 * i + 1, 0].set_ylabel("porosa", fontsize=7)
    for j, cor in enumerate(CORES_SINT):
        axs[0, 2 * j].set_title(f"{cor}\ncom cabinho", fontsize=7, loc="center")
        axs[0, 2 * j + 1].set_title("sem", fontsize=7, loc="center")
    fig.tight_layout(pad=0.2)
    _salvar(fig, "estimulos_exemplos")


def sinteticos(n_por=12):
    """p(maçã) e classe vencedora para cada combinação de forma, cor, textura e cabinho."""
    X, T = estimulos(n_por=n_por)
    linhas = []
    for c in condicoes():
        for s in fr.sementes_validas(c):
            m = fr.carregar(c, s)
            P = fr.probs(m, X)
            d = T.copy()
            d["cond"], d["semente"] = c, s
            d["p(maçã)"] = P[:, m.classes.index(fr.REFERENCIA)]
            d["vencedora"] = [m.classes[k] for k in P.argmax(1)]
            linhas.append(d)
    df = pd.concat(linhas, ignore_index=True)
    _MEM["sinteticos"] = df
    cs = condicoes()
    ncol = 4
    nlin = -(-len(cs) // ncol)
    fig, axs = plt.subplots(nlin, ncol, figsize=(2.6 * ncol, 2.9 * nlin), gridspec_kw={"wspace": 0.08, "hspace": 0.45},
                            squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for k, c in enumerate(cs):
        linha, coluna = divmod(k, ncol)
        ax = axs[linha, coluna]; ax.axis("on")
        M = df[df.cond == c].groupby(["forma", "cor"])["p(maçã)"].mean().unstack().loc[FORMAS, list(CORES_SINT)]
        ax.imshow(M.values, cmap="Reds", vmin=0, vmax=1)
        for i in range(len(FORMAS)):
            for j in range(len(CORES_SINT)):
                v = M.values[i, j]
                ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 else TINTA)
        ax.set_xticks(range(len(CORES_SINT)), list(CORES_SINT), rotation=40, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(FORMAS)), FORMAS if coluna == 0 else [], fontsize=7.5)
        ax.set_title(fr.TITULO[c], loc="center", fontsize=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("p(maçã) média (%) nos estímulos sintéticos, por forma e cor (média sobre textura, cabinho e sementes)",
                 fontsize=9, x=0.07, ha="left", y=1.0)
    _salvar(fig, "sinteticos_forma_cor")
    return efeitos_sinteticos()


def efeitos_sinteticos():
    """Efeito de cada fator em p(maçã): diferença entre níveis, média ± dp entre sementes (tabela 'efeitos'), e o
    efeito líquido de cada rival, (contraste em com_X) − (contraste no nulo), com médias das sementes ('líquido')."""
    df = _MEM["sinteticos"]
    contrastes = [("cor", "vermelho", "verde"), ("cor", "vermelho", "laranja"), ("forma", "redonda", "pera"),
                  ("forma", "redonda", "quadrada"), ("textura", "lisa com brilho", "porosa"),
                  ("cabinho", "com cabinho", "sem cabinho")]
    linhas, medias = [], {}
    for c in condicoes():
        d = df[df.cond == c]
        lin = {"condição": fr.TITULO[c]}
        medias[c] = {}
        for f, a, b in contrastes:
            v = [d[(d.semente == s) & (d[f] == a)]["p(maçã)"].mean() - d[(d.semente == s) & (d[f] == b)]["p(maçã)"].mean()
                 for s in sorted(d.semente.unique())]
            lin[f"{a} − {b}"] = _ms(v)
            medias[c][f"{a} − {b}"] = np.mean(v)
        linhas.append(lin)
    efeitos = pd.DataFrame(linhas).set_index("condição").T
    liquido = pd.DataFrame({f"{fr.RANKING[r]}. {_pt(r)}": {k: medias[f"com_{r}"][k] - medias["nulo"][k]
                                                            for k in medias["nulo"]}
                            for r in _rivais_com(list(medias))}).round(3) if "nulo" in medias else pd.DataFrame()
    return {"efeitos": efeitos, "líquido": liquido}


def vencedoras_sinteticos(combos=None):
    """Classe vencedora (%) em combinações-chave, que mostram se os estímulos exercitam as features esperadas."""
    df = _MEM["sinteticos"]
    combos = combos or [("redonda", "vermelho"), ("redonda", "verde"), ("pera", "verde"), ("pera", "amarelo"),
                        ("alongada", "vermelho"), ("redonda", "laranja"), ("quadrada", "vermelho")]
    linhas = []
    for forma, cor in combos:
        for c in condicoes():
            d = df[(df.cond == c) & (df.forma == forma) & (df.cor == cor)]
            frac = d["vencedora"].value_counts(normalize=True)
            lin = {"estímulo": f"{forma}, {cor}", "condição": fr.TITULO[c]}
            lin.update({_pt(k): round(100 * v) for k, v in frac.items()})
            linhas.append(lin)
    return pd.DataFrame(linhas).fillna(0).set_index(["estímulo", "condição"])


# ======================================================================================
# 7.3 feature visualization
# ======================================================================================
_COLOR = torch.tensor([[0.26, 0.09, 0.02], [0.27, 0.00, -0.05], [0.27, -0.09, 0.03]])


def _otimizar(model, objetivo, n, passos=256, lr=0.02, semente=0, camada=None):
    """Mesmo procedimento do cross-run-experiments.ipynb (Fourier + cor descorrelacionada + transformações)."""
    rng = np.random.default_rng(semente)
    cor = (_COLOR / _COLOR.norm(dim=0).max()).to(fr.DEV)
    up, size = 2, 2 * fr.TAM                       # 64 → 32 px no CIFAR-100; aqui 192 → 96 px
    g = torch.Generator().manual_seed(semente)
    fy, fx = torch.fft.fftfreq(size)[:, None], torch.fft.rfftfreq(size)[None, :]
    escala = (1.0 / torch.clamp(torch.sqrt(fx ** 2 + fy ** 2), min=1.0 / size) ** 1.5).to(fr.DEV)
    spec = (torch.randn(n, 3, size, size // 2 + 1, 2, generator=g) * 0.01).to(fr.DEV).requires_grad_(True)
    render = lambda: torch.sigmoid(torch.einsum("nchw,dc->ndhw", torch.fft.irfftn(  # noqa: E731
        torch.view_as_complex(spec) * escala, s=(size, size), norm="ortho"), cor))
    opt = torch.optim.Adam([spec], lr=lr)
    bn = conv_layers(model.net)[camada][1] if camada and camada != "fc1" else None
    for _ in range(passos):
        x = F.pad(render(), (4 * up,) * 4, mode="reflect")
        sc = float(rng.choice([0.9, 0.95, 1.0, 1.05, 1.1])) / up
        x = F.interpolate(x, scale_factor=sc, mode="bilinear", align_corners=False, antialias=True)
        dx, dy = rng.integers(-2, 3, 2).tolist()
        x = torch.roll(x, (dx, dy), (2, 3))
        cap = {}
        h = bn.register_forward_hook(lambda _m, _i, o: cap.__setitem__("a", o)) if bn is not None else None
        lg = model(x)
        if h is not None:
            h.remove()
        perda = -objetivo(lg, cap.get("a")).mean()
        opt.zero_grad(); perda.backward(); opt.step()
    with torch.no_grad():
        img = F.interpolate(render(), size=fr.TAM, mode="bilinear", align_corners=False, antialias=True)
    return img.cpu()


def _vis_classes(m, semente=0):
    chave = ("vis", m.nome, semente)
    if chave not in _MEM:
        K = len(m.classes)
        ar = torch.arange(K, device=fr.DEV)
        _MEM[chave] = _otimizar(m, lambda lg, a: lg[ar, ar], K, semente=semente)
    return _MEM[chave]


def visualizar_classes(sementes=(0, 1)):
    """Imagem que maximiza o logit de cada classe, para cada condição e semente."""
    cs = condicoes()
    colunas = [fr.REFERENCIA, fr.ANCORA, "rival", fr.ANCORA_NULO, "outros"]   # 'rival' = o rival de cada condição
    linhas = [(c, s) for c in cs for s in sementes]
    fig, axs = plt.subplots(len(linhas), len(colunas), figsize=(1.45 * len(colunas) + 1.2, 1.35 * len(linhas)), squeeze=False)
    for i, (c, s) in enumerate(linhas):
        m = fr.carregar(c, s)
        V = _vis_classes(m)
        for j, col in enumerate(colunas):
            ax = axs[i, j]; ax.set_xticks([]); ax.set_yticks([])
            if col == "rival":
                col = fr.RIVAL[c]
                if col:
                    ax.set_xlabel(_pt(col), fontsize=7)
            if col not in m.classes:
                ax.axis("off"); continue
            ax.imshow(V[m.classes.index(col)].permute(1, 2, 0).numpy())
            for sp in ax.spines.values():
                sp.set_color(COR[c]); sp.set_linewidth(1.5)
        axs[i, 0].set_ylabel(f"{fr.TITULO[c]}\nsemente {s}", fontsize=7.5)
    for j, col in enumerate(colunas):
        axs[0, j].set_title(_pt(col), fontsize=8, loc="center")
    fig.tight_layout(pad=0.3)
    _salvar(fig, "visualizacao_classes")


def _fracoes_cor(img):
    H = rgb_to_hsv(img.permute(1, 2, 0).numpy().clip(0, 1))
    vivo = (H[..., 1] > 0.35) & (H[..., 2] > 0.25)
    h = H[..., 0]
    faixas = {"vermelho": (h < 0.045) | (h > 0.94), "laranja/amarelo": (h >= 0.045) & (h < 0.18),
              "verde": (h >= 0.18) & (h < 0.45), "azul/roxo": (h >= 0.45) & (h <= 0.94)}
    return {k: float((v & vivo).sum() / max(vivo.sum(), 1)) for k, v in faixas.items()}


def cor_das_visualizacoes(classes=(fr.REFERENCIA,)):
    """Que cores aparecem na imagem que maximiza cada classe (todas as sementes válidas)."""
    linhas = []
    for c in condicoes():
        for s in fr.sementes_validas(c):
            m = fr.carregar(c, s)
            V = _vis_classes(m)
            for cl in [k for k in classes if k in m.classes]:
                linhas.append({"cond": c, "semente": s, "classe": cl, **_fracoes_cor(V[m.classes.index(cl)])})
    df = pd.DataFrame(linhas)
    cs = condicoes()
    faixas = ["vermelho", "laranja/amarelo", "verde", "azul/roxo"]
    cores_f = ["#c62828", "#ef8f00", "#43a047", "#5c6bc0"]
    fig, axs = plt.subplots(1, len(classes), figsize=(5.5 * len(classes), 3), gridspec_kw={"wspace": 0.12})
    for ax, cl in zip(np.atleast_1d(axs), classes):
        d = df[df.classe == cl].groupby("cond", sort=False)[faixas].mean().reindex(cs).fillna(0)
        base = np.zeros(len(cs))
        for f, cf in zip(faixas, cores_f):
            ax.bar(range(len(cs)), d[f].values, bottom=base, color=cf, width=0.65, label=f, edgecolor="white", linewidth=1)
            base += d[f].values
        ax.set_xticks(range(len(cs)), [fr.TITULO[c] for c in cs], rotation=30, ha="right", fontsize=7.5)
        ax.set_title(f"Cores na imagem que maximiza '{_pt(cl)}' (média das sementes)")
        ax.set_ylim(0, 1)
    np.atleast_1d(axs)[-1].legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1, 0.5))
    np.atleast_1d(axs)[0].set_ylabel("fração dos pixels saturados")
    _salvar(fig, "cor_visualizacoes")
    return df.groupby(["classe", "cond"], sort=False)[faixas].agg(_ms).rename(index=fr.TITULO, level=1)


def canais_da_maca(conds=("base", "com_pera", "com_pimentao", "com_milho"), semente=0, camada="conv5_3", n=5, k=5):
    """Os canais mais seletivos para maçã (entre as imagens de teste das sondas) e a imagem gerada para cada um."""
    sondas = [fr.REFERENCIA, fr.ANCORA, *fr.RIVAIS, "outros"]
    X = torch.cat([fr.imagens_teste(s) for s in sondas])
    lbl = np.concatenate([[s] * len(fr.imagens_teste(s)) for s in sondas])
    fig, axs = plt.subplots(len(conds) * n, k + 2, figsize=(1.05 * (k + 2) + 1.4, 1.05 * len(conds) * n),
                            gridspec_kw={"width_ratios": [1] + [1] * k + [1.6]})
    linhas = []
    for bi, c in enumerate(conds):
        m = fr.carregar(c, semente)
        mods = m.camadas()
        cap = {}
        h = mods[camada].register_forward_hook(lambda _m, _i, o: cap.__setitem__("a", o.detach()))
        A = []
        with torch.no_grad():
            for i in range(0, len(X), 150):
                m(X[i:i + 150].to(fr.DEV)); A.append(cap["a"].amax((2, 3)).cpu())
        h.remove()
        A = torch.cat(A).numpy()
        top = np.argsort(-A, 0)[:50]
        pureza = (lbl[top] == fr.REFERENCIA).mean(0)
        escolhidos = np.argsort(-(pureza + 1e-3 * A.mean(0)))[:n]
        ar = torch.arange(n, device=fr.DEV)
        chs = torch.tensor(escolhidos, device=fr.DEV)
        V = _otimizar(m, lambda lg, a: a[ar, chs].mean((1, 2)), n, camada=camada)
        for r, ch in enumerate(escolhidos):
            row = bi * n + r
            axs[row, 0].imshow(V[r].permute(1, 2, 0).numpy())
            axs[row, 0].set_ylabel(f"{fr.TITULO[c]}\n#{ch}", fontsize=7)
            for j, i in enumerate(np.argsort(-A[:, ch])[:k]):
                axs[row, 1 + j].imshow(X[i].permute(1, 2, 0).numpy())
                axs[row, 1 + j].set_title(_pt(lbl[i]), fontsize=6, loc="center", color=TINTA2, pad=1)
            cont = pd.Series(lbl[top[:, ch]]).value_counts(normalize=True).reindex(sondas).fillna(0)
            axs[row, k + 1].barh(range(len(sondas)), cont.values, color=COR[c], height=0.7)
            axs[row, k + 1].set_xlim(0, 1); axs[row, k + 1].invert_yaxis()
            axs[row, k + 1].set_yticks(range(len(sondas)), [_pt(s) for s in sondas] if r == 0 else [], fontsize=6)
            axs[row, k + 1].tick_params(axis="x", labelsize=6)
            linhas.append({"condição": fr.TITULO[c], "canal": int(ch), "pureza maçã": round(float(pureza[ch]), 2)})
            for ax in axs[row, :k + 1]:
                ax.set_xticks([]); ax.set_yticks([])
    axs[0, 0].set_title("imagem\ngerada", fontsize=7, loc="center")
    axs[0, k + 1].set_title("classes no top-50", fontsize=7, loc="center")
    fig.tight_layout(pad=0.3)
    _salvar(fig, f"canais_maca_{camada}")
    return pd.DataFrame(linhas)


# ======================================================================================
# 7.4 tipicidade: quais maçãs cada modelo acha mais "maçã"
# ======================================================================================
def tipicidade():
    X = fr.imagens_teste(fr.REFERENCIA)
    modelos = fr.todos(condicoes())
    Mg = []
    for m in modelos:
        L = fr.logits(m, X)
        ia = m.classes.index(fr.REFERENCIA)
        Mg.append(L[:, ia] - np.delete(L, ia, 1).max(1))
    Mg = np.array(Mg)
    conds = np.array([m.cond for m in modelos])
    R = spearmanr(Mg.T)[0]
    cs = condicoes()
    linhas = []
    for a in cs:
        for b in cs:
            pares = _pares(conds, a, b)
            linhas.append({"A": fr.TITULO[a], "B": fr.TITULO[b], "ρ": np.mean([R[i, j] for i, j in pares])})
    tab = pd.DataFrame(linhas).pivot(index="A", columns="B", values="ρ").loc[[fr.TITULO[c] for c in cs],
                                                                            [fr.TITULO[c] for c in cs]].round(2)
    # quais maçãs mudam: correlação da mudança de margem com atributos simples de cor
    img = X.numpy()
    S = img.shape[-1]
    centro = img[:, :, S // 4:3 * S // 4, S // 4:3 * S // 4]
    verde = centro[:, 1].mean((1, 2)) - centro[:, 0].mean((1, 2))
    brilho = centro.mean((1, 2, 3))
    fundo_claro = np.concatenate([img[:, :, :S // 8].mean((1, 2, 3))[:, None], img[:, :, -S // 8:].mean((1, 2, 3))[:, None]], 1).mean(1)
    media = {c: Mg[conds == c].mean(0) for c in cs}
    attr = []
    for c in cs:
        ref = "base" if fr.MUNDO[c] == "com" else fr.PAR_OUTROS[c]   # rival: vs. base; sem 'outros': vs. com_X
        if fr.TIPO[c] == "base" or ref not in cs:
            continue
        delta = media[c] - media[ref]
        attr.append({"condição (vs. referência)": f"{fr.TITULO[c]} (vs. {fr.TITULO[ref]})",
                     "ρ(Δmargem, verde − vermelho)": round(spearmanr(delta, verde)[0], 2),
                     "ρ(Δmargem, brilho)": round(spearmanr(delta, brilho)[0], 2),
                     "ρ(Δmargem, fundo claro)": round(spearmanr(delta, fundo_claro)[0], 2)})
    # figura: matriz de Spearman entre todos os modelos
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(R, cmap="viridis", vmin=0, vmax=1)
    pos = [np.flatnonzero(conds == c).mean() for c in cs]
    ax.set_xticks(pos, [fr.TITULO[c] for c in cs], rotation=40, ha="right", fontsize=7.5)
    ax.set_yticks(pos, [fr.TITULO[c] for c in cs], fontsize=7.5)
    for b in np.cumsum([np.sum(conds == c) for c in cs])[:-1]:
        ax.axhline(b - 0.5, color="white", lw=1); ax.axvline(b - 0.5, color="white", lw=1)
    ax.set_title(f"Concordância sobre quais maçãs são típicas\n(Spearman das margens entre os {len(modelos)} modelos)")
    _salvar(fig, "tipicidade")
    _MEM["tipicidade"] = (Mg, conds, verde)
    return tab, pd.DataFrame(attr).set_index("condição (vs. referência)")


def macas_que_mudam(cond="com_pera", ref=None, n=8):
    """As maçãs que mais perdem e mais ganham confiança em `cond` em relação a `ref` (padrão: a base; para uma
    condição sem 'outros', a mesma condição com 'outros'), como pede o protocolo."""
    ref = ref or ("base" if fr.MUNDO[cond] == "com" else fr.PAR_OUTROS[cond])
    Mg, conds, _ = _MEM["tipicidade"]
    X = fr.imagens_teste(fr.REFERENCIA)
    delta = Mg[conds == cond].mean(0) - Mg[conds == ref].mean(0)
    ordem = np.argsort(delta)
    fig, axs = plt.subplots(2, n, figsize=(1.1 * n, 3.0))
    for r, (idx, rot) in enumerate(((ordem[:n], "perdem"), (ordem[::-1][:n], "ganham"))):
        for j, i in enumerate(idx):
            axs[r, j].imshow(X[i].permute(1, 2, 0).numpy()); axs[r, j].set_xticks([]); axs[r, j].set_yticks([])
            axs[r, j].set_title(f"{delta[i]:+.1f}", fontsize=7, loc="center")
        axs[r, 0].set_ylabel(rot, fontsize=8)
    fig.suptitle(f"Maçãs que mais perdem/ganham margem em '{fr.TITULO[cond]}' em relação a '{fr.TITULO[ref]}'",
                 fontsize=9, x=0.02, ha="left", y=1.04)
    fig.tight_layout(pad=0.3, h_pad=1.4)
    _salvar(fig, f"macas_que_mudam_{cond}")

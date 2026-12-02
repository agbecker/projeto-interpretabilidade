"""Análises do experimento das frutas (os modelos vêm de frutas.py).

Cada função calcula, desenha (e salva em figuras/) e devolve uma tabela. As figuras usam a média sobre as
5 sementes de cada condição; as barras de erro e os pontos individuais mostram a variação entre sementes.
"""
import json
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import frutas as fr
from common import conv_layers

import sys  # noqa: E402
sys.path.insert(0, str(fr.REPO / "cka"))
import cka as ckalib  # noqa: E402  (biblioteca de CKA compartilhada do repositório)

FIG = fr.AQUI / "figuras"
RES = fr.AQUI / "resultados"
COR = {"pera": "#2a78d6", "pimentao": "#eb6834", "nuvem": "#1baf7a", "sem_vizinho": "#eda100",
       "pera_sem_outros": "#e87ba4"}
MARCA = {"pera": "o", "pimentao": "s", "nuvem": "^", "sem_vizinho": "D", "pera_sem_outros": "v"}
TINTA, TINTA2, GRADE = "#222222", "#666666", "#e6e6e3"
NOME_PT = {"apple": "maçã", "orange": "laranja", "pear": "pera", "sweet_pepper": "pimentão", "cloud": "nuvem",
           "mushroom": "cogumelo", "poppy": "papoula", "rose": "rosa", "tulip": "tulipa", "outros": "outros"}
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
    return [c for c in fr.CONDICOES if all((fr.run_dir(c, s) / "model_final.pt").is_file() for s in fr.SEMENTES)]


def _ms(v):
    v = np.asarray(v, float)
    return f"{np.nanmean(v):.2f} ± {np.nanstd(v):.2f}"


def _vizinho(cond):
    cl = fr.CONDICOES[cond]
    return cl[2] if len(cl) > 2 and cl[2] != "outros" else None


def _pt(c):
    return NOME_PT.get(c, c)


def amostras(n=8):
    """Exemplos de teste de cada classe usada no experimento."""
    classes = ["apple", "orange", "pear", "sweet_pepper", "cloud", "outros"]
    fig, axs = plt.subplots(len(classes), n, figsize=(1.0 * n, 1.05 * len(classes)))
    for i, c in enumerate(classes):
        X = fr.imagens_teste(c)[:n]
        for j in range(n):
            axs[i, j].imshow(X[j].permute(1, 2, 0).numpy()); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        axs[i, 0].set_ylabel(_pt(c), fontsize=8)
    fig.tight_layout(pad=0.2)
    _salvar(fig, "amostras")


# ======================================================================================
# 1. desempenho
# ======================================================================================
def acuracia():
    linhas = []
    for c in condicoes():
        for s in fr.SEMENTES:
            m = json.load(open(fr.run_dir(c, s) / "test_metrics.json"))
            f, b = m["final"], m["melhor_val"]
            viz = _vizinho(c)
            linhas.append({"condição": fr.TITULO[c], "semente": s, "teste (última época)": f["test_acc"],
                           "maçã": f["per_class"]["apple"], "laranja": f["per_class"]["orange"],
                           "vizinho": f["per_class"].get(viz, np.nan) if viz else np.nan,
                           "outros": f["per_class"].get("outros", np.nan),
                           "teste (melhor validação)": b["test_acc"], "época da melhor validação": b["epoch"]})
    df = pd.DataFrame(linhas)
    resumo = df.drop(columns="semente").groupby("condição", sort=False).agg(_ms)
    # curvas de validação (convergência)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for c in condicoes():
        H = np.array([json.load(open(fr.run_dir(c, s) / "history.json"))["val_acc"] for s in fr.SEMENTES])
        ep = np.arange(1, H.shape[1] + 1)
        ax.plot(ep, H.mean(0), color=COR[c], lw=1.6, label=fr.TITULO[c])
        ax.fill_between(ep, H.min(0), H.max(0), color=COR[c], alpha=0.12, lw=0)
    ax.set_xlabel("época"); ax.set_ylabel("acurácia de validação"); ax.set_ylim(0.3, 1.0)
    ax.yaxis.grid(True, color=GRADE); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Validação ao longo do treino (linha = média de 5 sementes; faixa = mín–máx)")
    _salvar(fig, "curvas_validacao")
    return resumo


# ======================================================================================
# 2. para onde vão as imagens
# ======================================================================================
SONDAS = ["apple", "orange", "pear", "sweet_pepper", "cloud", "mushroom", "poppy", "rose", "tulip", "outros"]


def destino():
    """Fração das imagens de teste de cada classe-sonda classificada como maçã e como 'outros'."""
    linhas = []
    for c in condicoes():
        for s in fr.SEMENTES:
            m = fr.carregar(c, s)
            for sonda in SONDAS:
                P = fr.probs(m, fr.imagens_teste(sonda))
                pred = P.argmax(1)
                linhas.append({"cond": c, "semente": s, "sonda": sonda,
                               "→ maçã": (pred == m.classes.index("apple")).mean(),
                               "→ outros": (pred == m.classes.index("outros")).mean() if "outros" in m.classes else np.nan,
                               "p(maçã) média": P[:, m.classes.index("apple")].mean()})
    df = pd.DataFrame(linhas)
    _MEM["destino"] = df
    conds = condicoes()
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.2), gridspec_kw={"wspace": 0.08})
    for ax, col, cmap in zip(axs, ("→ maçã", "→ outros"), ("Reds", "Greys")):
        M = df.groupby(["cond", "sonda"])[col].mean().unstack().loc[conds, SONDAS].values
        ax.imshow(np.nan_to_num(M, nan=0), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i, c in enumerate(conds):
            for j, sonda in enumerate(SONDAS):
                treinada = sonda in fr.CONDICOES[c]
                txt = "–" if np.isnan(M[i, j]) else f"{100 * M[i, j]:.0f}" + ("*" if treinada else "")
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                        color="white" if (not np.isnan(M[i, j]) and M[i, j] > 0.55) else TINTA)
        ax.set_xticks(range(len(SONDAS)), [_pt(s) for s in SONDAS], rotation=35, ha="right")
        ax.set_yticks(range(len(conds)), [fr.TITULO[c] for c in conds] if ax is axs[0] else [])
        ax.set_title(f"% das imagens de teste classificadas {col[2:]}")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(0.1, -0.12, "* = classe presente no treino daquela condição · média de 5 sementes · cada coluna = 100 "
                         "imagens de teste da classe", fontsize=7.5, color=TINTA2)
    _salvar(fig, "destino")
    tab = df.groupby(["cond", "sonda"])[["→ maçã", "p(maçã) média"]].agg(_ms).unstack(0)
    return tab


# ======================================================================================
# 3. CKA com piso de ruído entre sementes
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


def cka_camadas(classe="apple"):
    """CKA por camada: entre sementes da mesma condição (piso), entre condições e contra redes sem treino."""
    M, nomes, conds = _grams(classe)
    cs = condicoes()
    dentro = [p for c in cs for p in _pares(conds, c, c)]
    entre = [p for a, b in combinations(cs, 2) for p in _pares(conds, a, b)]
    aleat = [(i, j) for i in np.flatnonzero(conds != "aleatoria") for j in np.flatnonzero(conds == "aleatoria")]
    x = np.arange(len(fr.CAMADAS))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for pares, cor, rot in ((dentro, "#2a78d6", "mesma condição, sementes diferentes (piso)"),
                            (entre, "#e34948", "condições diferentes"),
                            (aleat, "#52514e", "rede treinada × rede sem treino")):
        V = np.array([[M[li, i, j] for i, j in pares] for li in range(len(fr.CAMADAS))])
        ax.plot(x, V.mean(1), "-o", ms=4, color=cor, lw=2, label=rot, markeredgecolor="white")
        ax.fill_between(x, V.min(1), V.max(1), color=cor, alpha=0.13, lw=0)
    ax.set_xticks(x, [c.replace("conv", "") for c in fr.CAMADAS])
    ax.set_xlabel("camada"); ax.set_ylabel(f"CKA debiased ({_pt(classe)})"); ax.set_ylim(-0.05, 1.02)
    ax.yaxis.grid(True, color=GRADE); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title(f"Representação de '{_pt(classe)}' (100 imagens de teste): linha = média, faixa = mín–máx")
    _salvar(fig, f"cka_camadas_{classe}")
    tab = pd.DataFrame({rot: [_ms([M[li, i, j] for i, j in pares]) for li in range(len(fr.CAMADAS))]
                        for pares, rot in ((dentro, "piso (mesma condição)"), (entre, "entre condições"),
                                           (aleat, "× sem treino"))}, index=fr.CAMADAS)
    return tab


def _permutacao(Mli, ia, ib):
    """Teste de permutação exato (de ../cka/cka.py): embaralha os rótulos de condição entre as 10 redes de duas
    condições. Estatística = média dos pares dentro das condições − média dos pares entre elas. Devolve (Δ, p)."""
    return ckalib.teste_permutacao(Mli, ia, ib)


def piso_por_condicao(classe="apple"):
    """CKA médio entre as sementes de cada condição, por camada."""
    M, nomes, conds = _grams(classe)
    return pd.DataFrame({fr.TITULO[c]: [np.mean([M[li, i, j] for i, j in _pares(conds, c, c)])
                                        for li in range(len(fr.CAMADAS))] for c in condicoes()},
                        index=fr.CAMADAS).round(2)


def efeito_condicao(classe="apple", camadas=("conv3_3", "conv4_3", "conv5_3", "fc1")):
    """Δ = média do piso das duas condições − média do CKA entre elas. '*' = critério conservador: todos os 25
    pares entre condições abaixo de todos os 20 pares do piso das duas."""
    M, nomes, conds = _grams(classe)
    cs = condicoes()
    linhas = []
    fig, axs = plt.subplots(1, len(camadas), figsize=(3.3 * len(camadas), 3.3), gridspec_kw={"wspace": 0.12}, squeeze=False)
    axs = axs[0]
    for ax, cam in zip(axs, camadas):
        li = fr.CAMADAS.index(cam)
        D = np.full((len(cs), len(cs)), np.nan)
        for a, b in combinations(range(len(cs)), 2):
            piso = [M[li, i, j] for c in (cs[a], cs[b]) for i, j in _pares(conds, c, c)]
            ent = [M[li, i, j] for i, j in _pares(conds, cs[a], cs[b])]
            d = np.mean(piso) - np.mean(ent)
            ok = max(ent) < min(piso)
            _, pval = _permutacao(M[li], np.flatnonzero(conds == cs[a]), np.flatnonzero(conds == cs[b]))
            D[a, b] = D[b, a] = d
            linhas.append({"camada": cam, "par": f"{fr.TITULO[cs[a]]} × {fr.TITULO[cs[b]]}", "Δ": round(d, 3),
                           "piso (média)": round(np.mean(piso), 3), "entre (média)": round(np.mean(ent), 3),
                           "p (permutação)": round(pval, 3), "critério conservador": ok})
            marca = "*" if ok else ("†" if pval < 0.05 else "")
            for (i, j) in ((a, b), (b, a)):
                ax.text(j, i, f"{d:.2f}{marca}", ha="center", va="center", fontsize=7.5,
                        color="white" if d > 0.3 else TINTA)
        ax.imshow(np.nan_to_num(D, nan=0), cmap="Reds", vmin=0, vmax=0.6)
        ax.set_xticks(range(len(cs)), [fr.TITULO[c] for c in cs], rotation=40, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(cs)), [fr.TITULO[c] for c in cs] if ax is axs[0] else [], fontsize=7.5)
        ax.set_title(cam)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle(f"Quanto '{_pt(classe)}' muda entre condições além do ruído de semente (Δ = piso − CKA entre; "
                 f"* = todos os pares entre < todos os pares do piso; † = permutação p < 0,05)", fontsize=9, x=0.07, ha="left", y=1.04)
    _salvar(fig, f"efeito_condicao_{classe}")
    return pd.DataFrame(linhas)


def efeito_por_camada(classe="apple", base="pera"):
    """Δ(base, X) camada a camada, para cada condição X."""
    M, nomes, conds = _grams(classe)
    x = np.arange(len(fr.CAMADAS))
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    out = {}
    for c in condicoes():
        if c == base:
            continue
        d, sig = [], []
        for li in range(len(fr.CAMADAS)):
            piso = [M[li, i, j] for cc in (base, c) for i, j in _pares(conds, cc, cc)]
            ent = [M[li, i, j] for i, j in _pares(conds, base, c)]
            d.append(np.mean(piso) - np.mean(ent))
            sig.append(_permutacao(M[li], np.flatnonzero(conds == base), np.flatnonzero(conds == c))[1] < 0.05)
        d, sig = np.array(d), np.array(sig)
        ax.plot(x, d, "-", color=COR[c], lw=2, label=f"{fr.TITULO[base]} → {fr.TITULO[c]}")
        ax.scatter(x[sig], d[sig], color=COR[c], marker=MARCA[c], s=34, zorder=3, edgecolor="white")
        ax.scatter(x[~sig], d[~sig], facecolor="white", edgecolor=COR[c], marker=MARCA[c], s=26, zorder=3)
        out[fr.TITULO[c]] = np.round(d, 3)
    ax.axhline(0, color="#999999", lw=1)
    ax.set_xticks(x, [c.replace("conv", "") for c in fr.CAMADAS]); ax.set_xlabel("camada")
    ax.set_ylabel("Δ (piso − CKA entre)")
    ax.yaxis.grid(True, color=GRADE); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title(f"'{_pt(classe)}': quanto muda em relação à condição '{fr.TITULO[base]}' (marcador cheio = "
                 f"permutação p < 0,05)")
    _salvar(fig, f"efeito_por_camada_{classe}")
    return pd.DataFrame(out, index=fr.CAMADAS)


# ======================================================================================
# 4. força e especificidade da representação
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


def especificidade():
    """Força (margem nas maçãs) e especificidade (o quanto outras coisas viram 'maçã')."""
    _, _, Xte, yte, nomes = fr.cifar()
    X = torch.tensor(Xte).permute(0, 3, 1, 2).float() / 255
    _, fora = fr.pool_outros()
    nunca = [c for c in fora if c not in ("pear", "sweet_pepper", "cloud")]   # nunca treinadas em nenhuma condição
    m_apple = yte == nomes.index("apple")
    m_nunca = np.isin(yte, [nomes.index(c) for c in nunca])
    linhas = []
    for c in condicoes():
        for s in fr.SEMENTES:
            m = fr.carregar(c, s)
            ia = m.classes.index("apple")
            L = fr.logits(m, X)
            P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
            outros_l = np.delete(L, ia, axis=1).max(1)
            margem = L[:, ia] - outros_l
            pred = L.argmax(1)
            lin = {"cond": c, "semente": s, "acerto maçã": (pred[m_apple] == ia).mean(),
                   "margem nas maçãs": np.median(margem[m_apple]),
                   "nunca treinadas → maçã (%)": 100 * (pred[m_nunca] == ia).mean(),
                   "AUC maçã × nunca treinadas": roc_auc_score(np.r_[np.ones(m_apple.sum()), np.zeros(m_nunca.sum())],
                                                              np.r_[margem[m_apple], margem[m_nunca]])}
            for viz in ("pear", "sweet_pepper", "cloud", "mushroom", "poppy", "rose", "tulip"):
                mm = yte == nomes.index(viz)
                lin[f"{_pt(viz)} → maçã (%)"] = np.nan if viz in m.classes else 100 * (pred[mm] == ia).mean()
            # o que a representação ainda guarda: sondas lineares maçã × vizinho (mesmo quando ele não foi treinado)
            Xa = X[m_apple]
            for viz in ("pear", "sweet_pepper"):
                Xv = X[yte == nomes.index(viz)]
                Aa, Av = _ativ_media(m, Xa, ["conv4_3", "fc1"]), _ativ_media(m, Xv, ["conv4_3", "fc1"])
                for cam in ("conv4_3", "fc1"):
                    lin[f"sonda maçã×{_pt(viz)} {cam}"] = _sonda(Aa[cam], Av[cam])
            linhas.append(lin)
    df = pd.DataFrame(linhas)
    _MEM["especificidade"] = df
    cs = condicoes()
    paineis = [("margem nas maçãs", "margem mediana nas maçãs\n(logit maçã − maior rival)"),
               ("nunca treinadas → maçã (%)", "% das imagens de classes nunca\ntreinadas classificadas como maçã"),
               ("AUC maçã × nunca treinadas", "AUC: maçãs × classes nunca\ntreinadas (pela margem)"),
               ("sonda maçã×pera fc1", "sonda linear maçã × pera\nna fc1 (validação cruzada)")]
    fig, axs = plt.subplots(1, len(paineis), figsize=(3.1 * len(paineis), 3.2), gridspec_kw={"wspace": 0.45})
    for ax, (col, tit) in zip(axs, paineis):
        for k, c in enumerate(cs):
            v = df[df.cond == c][col].values
            ax.bar(k, v.mean(), color=COR[c], width=0.62, alpha=0.35)
            ax.scatter(np.full(len(v), k) + np.linspace(-0.15, 0.15, len(v)), v, color=COR[c], s=16,
                       marker=MARCA[c], zorder=3, edgecolor="white", linewidth=0.5)
        ax.set_xticks(range(len(cs)), [fr.TITULO[c] for c in cs], rotation=40, ha="right", fontsize=7.5)
        ax.set_title(tit, fontsize=8.5)
        ax.yaxis.grid(True, color=GRADE); ax.set_axisbelow(True)
        if "AUC" in col or "sonda" in col:
            lo = min(0.5, df[col].min() - 0.02)
            ax.set_ylim(lo, 1.0)
    fig.text(0.1, -0.2, f"barra = média de 5 sementes; pontos = sementes. 'Nunca treinadas' = {len(nunca)} classes do "
                        "CIFAR-100 que não aparecem em nenhuma condição (nem em 'outros').", fontsize=7.5, color=TINTA2)
    _salvar(fig, "especificidade")
    cols = [c for c in df.columns if c not in ("cond", "semente")]
    return df.groupby("cond", sort=False)[cols].agg(_ms).rename(index=fr.TITULO).T


# ======================================================================================
# 5. dados sintéticos I: transformações de imagens reais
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


def _embaralhar(X, bloco=8, semente=0):
    g = torch.Generator().manual_seed(semente)
    n = 32 // bloco
    B = X.unfold(2, bloco, bloco).unfold(3, bloco, bloco)                 # N,3,n,n,b,b
    B = B.reshape(len(X), 3, n * n, bloco, bloco)
    out = torch.stack([B[i][:, torch.randperm(n * n, generator=g)] for i in range(len(X))])
    out = out.reshape(len(X), 3, n, n, bloco, bloco).permute(0, 1, 2, 4, 3, 5).reshape(len(X), 3, 32, 32)
    return out


def _desfocar(X, sigma=1.5):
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
    "blocos 8×8 embaralhados": _embaralhar,
    "desfoque (σ = 1,5)": _desfocar,
    "só a cor média": lambda X: X.mean((2, 3), keepdim=True).expand_as(X).clone(),
}


def transformacoes(classes=("apple", "orange")):
    """% das imagens de teste ainda classificadas corretamente depois de cada transformação."""
    linhas = []
    for classe in classes:
        X0 = fr.imagens_teste(classe)
        Xs = {t: f(X0) for t, f in TRANSFORMACOES.items()}
        for c in condicoes():
            for s in fr.SEMENTES:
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
        for k, c in enumerate(cs):
            g = df[(df.classe == classe) & (df.cond == c)].groupby("transformação")["acerto"]
            mu, sd = g.mean().loc[ts].values, g.std().loc[ts].values
            x = np.arange(len(ts)) + (k - (len(cs) - 1) / 2) * 0.14
            ax.errorbar(x, mu, yerr=sd, fmt=MARCA[c], color=COR[c], ms=5, lw=1, capsize=0, label=fr.TITULO[c],
                        markeredgecolor="white", markeredgewidth=0.5)
        ax.set_xticks(range(len(ts)), ts, rotation=40, ha="right", fontsize=7.5)
        ax.set_ylim(-0.03, 1.03); ax.yaxis.grid(True, color=GRADE); ax.set_axisbelow(True)
        ax.set_title(f"'{_pt(classe)}': % ainda classificada como {_pt(classe)}")
    np.atleast_1d(axs)[0].set_ylabel("acerto (média ± dp de 5 sementes)")
    np.atleast_1d(axs)[-1].legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _salvar(fig, "transformacoes")
    return df.groupby(["classe", "transformação", "cond"], sort=False)["acerto"].mean().unstack().rename(
        columns=fr.TITULO).loc[[(c, t) for c in classes for t in ts]].round(2)


def destino_transformacoes(transformacao="matiz +120°", classe="apple"):
    """Para onde vão as imagens da classe depois de uma transformação (média das sementes)."""
    df = _MEM["transformacoes"]
    d = df[(df.classe == classe) & (df.transformação == transformacao)]
    cols = [c for c in d.columns if c.startswith("→ ")]
    return d.groupby("cond", sort=False)[cols].mean().rename(index=fr.TITULO).round(2).dropna(axis=1, how="all")


def exemplos_transformacoes(classe="apple", n=6):
    X0 = fr.imagens_teste(classe)[:n]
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
# 6. dados sintéticos II: estímulos paramétricos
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
                        imgs.append(F.interpolate(img[None], size=32, mode="area")[0])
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
        for s in fr.SEMENTES:
            m = fr.carregar(c, s)
            P = fr.probs(m, X)
            d = T.copy()
            d["cond"], d["semente"] = c, s
            d["p(maçã)"] = P[:, m.classes.index("apple")]
            d["vencedora"] = [m.classes[k] for k in P.argmax(1)]
            linhas.append(d)
    df = pd.concat(linhas, ignore_index=True)
    _MEM["sinteticos"] = df
    cs = condicoes()
    fig, axs = plt.subplots(1, len(cs), figsize=(2.6 * len(cs), 2.9), gridspec_kw={"wspace": 0.08}, squeeze=False)
    axs = axs[0]
    for ax, c in zip(axs, cs):
        M = df[df.cond == c].groupby(["forma", "cor"])["p(maçã)"].mean().unstack().loc[FORMAS, list(CORES_SINT)]
        ax.imshow(M.values, cmap="Reds", vmin=0, vmax=1)
        for i in range(len(FORMAS)):
            for j in range(len(CORES_SINT)):
                v = M.values[i, j]
                ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 else TINTA)
        ax.set_xticks(range(len(CORES_SINT)), list(CORES_SINT), rotation=40, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(FORMAS)), FORMAS if ax is axs[0] else [], fontsize=7.5)
        ax.set_title(fr.TITULO[c], loc="center")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("p(maçã) média (%) nos estímulos sintéticos, por forma e cor (média sobre textura, cabinho e 5 sementes)",
                 fontsize=9, x=0.07, ha="left", y=1.06)
    _salvar(fig, "sinteticos_forma_cor")
    return efeitos_sinteticos()


def efeitos_sinteticos():
    """Efeito de cada fator em p(maçã): diferença entre níveis, média ± dp entre sementes."""
    df = _MEM["sinteticos"]
    contrastes = [("cor", "vermelho", "verde"), ("cor", "vermelho", "laranja"), ("forma", "redonda", "pera"),
                  ("forma", "redonda", "quadrada"), ("textura", "lisa com brilho", "porosa"),
                  ("cabinho", "com cabinho", "sem cabinho")]
    linhas = []
    for c in condicoes():
        d = df[df.cond == c]
        lin = {"condição": fr.TITULO[c]}
        for f, a, b in contrastes:
            v = [d[(d.semente == s) & (d[f] == a)]["p(maçã)"].mean() - d[(d.semente == s) & (d[f] == b)]["p(maçã)"].mean()
                 for s in fr.SEMENTES]
            lin[f"{a} − {b}"] = _ms(v)
        linhas.append(lin)
    return pd.DataFrame(linhas).set_index("condição").T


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
# 7. feature visualization
# ======================================================================================
_COLOR = torch.tensor([[0.26, 0.09, 0.02], [0.27, 0.00, -0.05], [0.27, -0.09, 0.03]])


def _otimizar(model, objetivo, n, passos=256, lr=0.02, semente=0, camada=None):
    """Mesmo procedimento do cross-run-experiments.ipynb (Fourier + cor descorrelacionada + transformações)."""
    rng = np.random.default_rng(semente)
    cor = (_COLOR / _COLOR.norm(dim=0).max()).to(fr.DEV)
    up, size = 2, 64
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
        img = F.interpolate(render(), size=32, mode="bilinear", align_corners=False, antialias=True)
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
    colunas = ["apple", "orange", "vizinho", "outros"]
    linhas = [(c, s) for c in cs for s in sementes]
    fig, axs = plt.subplots(len(linhas), len(colunas), figsize=(1.45 * len(colunas) + 1.2, 1.35 * len(linhas)), squeeze=False)
    for i, (c, s) in enumerate(linhas):
        m = fr.carregar(c, s)
        V = _vis_classes(m)
        for j, col in enumerate(colunas):
            ax = axs[i, j]; ax.set_xticks([]); ax.set_yticks([])
            nome = _vizinho(c) if col == "vizinho" else col
            if nome is None or nome not in m.classes:
                ax.axis("off"); continue
            ax.imshow(V[m.classes.index(nome)].permute(1, 2, 0).numpy())
            if col == "vizinho":
                ax.set_title(_pt(nome), fontsize=7, loc="center", color=TINTA2, pad=2)
            for sp in ax.spines.values():
                sp.set_color(COR[c]); sp.set_linewidth(1.5)
        axs[i, 0].set_ylabel(f"{fr.TITULO[c]}\nsemente {s}", fontsize=7.5)
    for j, col in enumerate(colunas):
        axs[0, j].set_title(_pt(col) if col != "vizinho" else "vizinho\n" + axs[0, j].get_title(), fontsize=8, loc="center")
    fig.tight_layout(pad=0.3)
    _salvar(fig, "visualizacao_classes")


def _fracoes_cor(img):
    H = rgb_to_hsv(img.permute(1, 2, 0).numpy().clip(0, 1))
    vivo = (H[..., 1] > 0.35) & (H[..., 2] > 0.25)
    h = H[..., 0]
    faixas = {"vermelho": (h < 0.045) | (h > 0.94), "laranja/amarelo": (h >= 0.045) & (h < 0.18),
              "verde": (h >= 0.18) & (h < 0.45), "azul/roxo": (h >= 0.45) & (h <= 0.94)}
    return {k: float((v & vivo).sum() / max(vivo.sum(), 1)) for k, v in faixas.items()}


def cor_das_visualizacoes(classes=("apple", "orange")):
    """Que cores aparecem na imagem que maximiza cada classe (todas as sementes)."""
    linhas = []
    for c in condicoes():
        for s in fr.SEMENTES:
            m = fr.carregar(c, s)
            V = _vis_classes(m)
            for cl in classes:
                linhas.append({"cond": c, "semente": s, "classe": cl, **_fracoes_cor(V[m.classes.index(cl)])})
    df = pd.DataFrame(linhas)
    cs = condicoes()
    faixas = ["vermelho", "laranja/amarelo", "verde", "azul/roxo"]
    cores_f = ["#c62828", "#ef8f00", "#43a047", "#5c6bc0"]
    fig, axs = plt.subplots(1, len(classes), figsize=(5.5 * len(classes), 3), gridspec_kw={"wspace": 0.12})
    for ax, cl in zip(np.atleast_1d(axs), classes):
        d = df[df.classe == cl].groupby("cond", sort=False)[faixas].mean().loc[cs]
        base = np.zeros(len(cs))
        for f, cf in zip(faixas, cores_f):
            ax.bar(range(len(cs)), d[f].values, bottom=base, color=cf, width=0.65, label=f, edgecolor="white", linewidth=1)
            base += d[f].values
        ax.set_xticks(range(len(cs)), [fr.TITULO[c] for c in cs], rotation=30, ha="right", fontsize=7.5)
        ax.set_title(f"Cores na imagem que maximiza '{_pt(cl)}' (média de 5 sementes)")
        ax.set_ylim(0, 1)
    np.atleast_1d(axs)[-1].legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1, 0.5))
    np.atleast_1d(axs)[0].set_ylabel("fração dos pixels saturados")
    _salvar(fig, "cor_visualizacoes")
    return df.groupby(["classe", "cond"], sort=False)[faixas].agg(_ms).rename(index=fr.TITULO, level=1)


def canais_da_maca(conds=("pera", "nuvem", "sem_vizinho"), semente=0, camada="conv5_3", n=5, k=5):
    """Os canais mais seletivos para maçã (entre 700 imagens de teste) e a imagem gerada para cada um."""
    sondas = ["apple", "orange", "pear", "sweet_pepper", "cloud", "mushroom", "outros"]
    X = torch.cat([fr.imagens_teste(s) for s in sondas])
    lbl = np.concatenate([[s] * 100 for s in sondas])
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
            for i in range(0, len(X), 350):
                m(X[i:i + 350].to(fr.DEV)); A.append(cap["a"].amax((2, 3)).cpu())
        h.remove()
        A = torch.cat(A).numpy()
        top = np.argsort(-A, 0)[:50]
        pureza = (lbl[top] == "apple").mean(0)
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
# 8. tipicidade: quais maçãs cada modelo acha mais "maçã"
# ======================================================================================
def tipicidade():
    X = fr.imagens_teste("apple")
    modelos = fr.todos(condicoes())
    Mg = []
    for m in modelos:
        L = fr.logits(m, X)
        ia = m.classes.index("apple")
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
    centro = img[:, :, 8:24, 8:24]
    verde = centro[:, 1].mean((1, 2)) - centro[:, 0].mean((1, 2))
    brilho = centro.mean((1, 2, 3))
    fundo_claro = np.concatenate([img[:, :, :4].mean((1, 2, 3))[:, None], img[:, :, -4:].mean((1, 2, 3))[:, None]], 1).mean(1)
    media = {c: Mg[conds == c].mean(0) for c in cs}
    ref = "nuvem" if "nuvem" in cs else cs[0]
    attr = []
    for c in cs:
        if c == ref:
            continue
        delta = media[c] - media[ref]
        attr.append({"condição (vs. nuvem)": fr.TITULO[c],
                     "ρ(Δmargem, verde − vermelho)": round(spearmanr(delta, verde)[0], 2),
                     "ρ(Δmargem, brilho)": round(spearmanr(delta, brilho)[0], 2),
                     "ρ(Δmargem, fundo claro)": round(spearmanr(delta, fundo_claro)[0], 2)})
    # figura: matriz de Spearman entre os 25 modelos
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(R, cmap="viridis", vmin=0, vmax=1)
    pos = [np.flatnonzero(conds == c).mean() for c in cs]
    ax.set_xticks(pos, [fr.TITULO[c] for c in cs], rotation=40, ha="right", fontsize=7.5)
    ax.set_yticks(pos, [fr.TITULO[c] for c in cs], fontsize=7.5)
    for b in np.cumsum([np.sum(conds == c) for c in cs])[:-1]:
        ax.axhline(b - 0.5, color="white", lw=1); ax.axvline(b - 0.5, color="white", lw=1)
    ax.set_title("Concordância sobre quais maçãs são típicas\n(Spearman das margens entre os 25 modelos)")
    _salvar(fig, "tipicidade")
    _MEM["tipicidade"] = (Mg, conds, verde)
    return tab, pd.DataFrame(attr).set_index("condição (vs. nuvem)")


def macas_que_mudam(cond="pera", ref="nuvem", n=8):
    """As maçãs que mais perdem e mais ganham confiança em `cond` em relação a `ref`."""
    Mg, conds, _ = _MEM["tipicidade"]
    X = fr.imagens_teste("apple")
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

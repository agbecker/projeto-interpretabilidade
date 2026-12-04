"""CKA linear (debiased) entre redes, camada a camada, com piso de sementes e teste de permutação.

Uso típico (ver analise_cka.ipynb):

    import cka
    redes = [cka.carregar_rede(p) for p in pastas]                 # pastas com model.pt
    G = [cka.grams(m, imagens) for m in redes]                     # imagens da classe de referência
    M = cka.matriz_cka(G)                                          # camadas × redes × redes
    cka.comparar_condicoes(M, condicoes)                           # piso, Δ, p e critério conservador

Convenções (as mesmas do cross-run-experiments.ipynb):
* as camadas são as saídas das ReLU da VGG16 (conv1_1 … conv5_3), mais as ReLU do classificador (fc1, fc2);
* cada mapa de ativação é achatado inteiro (C × H × W), sem média espacial;
* o CKA é calculado só sobre as imagens estudadas (por exemplo, o teste da classe de referência).

Referências: Kornblith et al., "Similarity of Neural Network Representations Revisited" (ICML 2019); o estimador
debiased usa o HSIC não enviesado de Song et al. (JMLR 2012), como no código oficial do CKA.
"""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

_RAIZ = Path(__file__).resolve().parents[1]          # raiz do repositório (onde está o common.py)
if str(_RAIZ) not in sys.path:
    sys.path.insert(0, str(_RAIZ))
from common import build_model, conv_layers  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ======================================================================================
# CKA
# ======================================================================================
def centrar_gram(K, debiased=True):
    """Centra uma matriz de Gram N × N.

    debiased=False: H K H (o CKA "clássico", enviesado para cima quando N é pequeno e a dimensão é grande).
    debiased=True : centragem do estimador não enviesado do HSIC (zera a diagonal e corrige as médias).
    """
    K = np.array(K, dtype=np.float64, copy=True)
    n = K.shape[0]
    if not debiased:
        H = np.eye(n) - 1.0 / n
        return H @ K @ H
    if n < 4:
        raise ValueError("o CKA debiased precisa de pelo menos 4 imagens")
    np.fill_diagonal(K, 0)
    medias = K.sum(0) / (n - 2)
    medias -= medias.sum() / (2 * (n - 1))
    K -= medias[:, None]
    K -= medias[None, :]
    np.fill_diagonal(K, 0)
    return K


def cka_gram(Kx, Ky, debiased=True):
    """CKA linear a partir das matrizes de Gram (X Xᵀ e Y Yᵀ) das mesmas N imagens."""
    a, b = centrar_gram(Kx, debiased), centrar_gram(Ky, debiased)
    return float(a.ravel() @ b.ravel() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def cka(X, Y, debiased=True):
    """CKA linear entre duas matrizes de features (N × D1 e N × D2), com as mesmas N imagens nas linhas."""
    X = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
    Y = np.asarray(Y, dtype=np.float64).reshape(len(Y), -1)
    return cka_gram(X @ X.T, Y @ Y.T, debiased)


# ======================================================================================
# redes e ativações
# ======================================================================================
def _vgg(model):
    """Acha a VGG dentro de um wrapper (por exemplo, um módulo com atributo .net)."""
    if hasattr(model, "features") and hasattr(model, "classifier"):
        return model
    for m in model.modules():
        if m is not model and hasattr(m, "features") and hasattr(m, "classifier"):
            return m
    raise ValueError("não encontrei uma VGG (atributos .features e .classifier) no modelo")


def camadas_vgg(model):
    """{nome: módulo ReLU}: conv1_1 … conv5_3 e fc1, fc2… (ReLU do classificador). Funciona com as duas
    variantes do common.py ('cifar' e 'imagenet')."""
    vgg = _vgg(model)
    out = {nome: relu for nome, (_conv, _bn, relu) in conv_layers(vgg).items()}
    k = 0
    for m in vgg.classifier:
        if isinstance(m, nn.ReLU):
            k += 1
            out[f"fc{k}"] = m
    for m in vgg.modules():                     # um hook em ReLU in-place pode ver o tensor já modificado
        if isinstance(m, nn.ReLU):
            m.inplace = False
    return out


def carregar_rede(caminho, arquivo="model.pt", device=DEV):
    """Carrega uma rede salva: um arquivo .pt (por exemplo, models/carlos_teste01_apple-pear.pt) ou uma pasta de run
    com model.pt. Aceita os checkpoints do cross-run-experiments (com 'selected') e os que só têm 'class_names'."""
    caminho = Path(caminho)
    ck = torch.load(caminho if caminho.is_file() else caminho / arquivo, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {})
    n = len(ck.get("selected") or ck.get("class_names"))
    m = build_model(cfg.get("model_variant", "cifar"), n, cfg.get("dropout", 0.5), pretrained=False)
    m.load_state_dict(ck["model_state"])
    m.ckpt = {k: v for k, v in ck.items() if k != "model_state"}
    return m.to(device).eval()


def redes_do_repositorio(raiz, dataset):
    """Lista (nome, condição, caminho) das redes treinadas no repositório, nos dois layouts:
    models/<usuario>_<teste>_<classes>.pt e <usuario>/<teste>/<classes>/model.pt. A condição é o conjunto de classes
    (redes com as mesmas classes contam como sementes diferentes)."""
    raiz = Path(raiz)
    out = {}
    for p in sorted(raiz.glob(f"models/{dataset}/*.pt")):
        partes = p.stem.split("_", 2)
        if len(partes) == 3:
            out[f"{partes[0]}/{partes[1]}/{partes[2]}"] = (partes[2], p)
    for p in sorted(raiz.glob("*/*/*/model.pt")):
        usuario, teste, classes = p.parts[-4:-1]
        out.setdefault(f"{usuario}/{teste}/{classes}", (classes, p))
    return [(nome, cond, p) for nome, (cond, p) in out.items()]


def rede_aleatoria(n_classes, variant="cifar", semente=0, device=DEV):
    """Mesma arquitetura, sem treino: referência de quanto CKA a arquitetura sozinha já produz."""
    torch.manual_seed(semente)
    return build_model(variant, n_classes, pretrained=False).to(device).eval()


@torch.no_grad()
def grams(model, imagens, camadas=None, bs=100, device=DEV):
    """Matrizes de Gram (N × N, float64) das ativações de cada camada para as N imagens.

    imagens: tensor N × 3 × H × W já no formato que o modelo espera (normalizado etc.).
    camadas: lista de nomes (padrão: todas de camadas_vgg) ou dict {nome: módulo}.
    """
    mods = camadas_vgg(model)
    if camadas is not None:
        mods = camadas if isinstance(camadas, dict) else {c: mods[c] for c in camadas}
    cap = {c: [] for c in mods}
    hs = [mod.register_forward_hook(lambda _m, _i, o, c=c: cap[c].append(o.detach().flatten(1).float().cpu()))
          for c, mod in mods.items()]
    try:
        model.eval()
        for i in range(0, len(imagens), bs):
            model(imagens[i:i + bs].to(device))
    finally:
        for h in hs:
            h.remove()
    out = {}
    for c in mods:
        X = torch.cat(cap[c]).double()
        cap[c] = None
        out[c] = (X @ X.T).numpy()
    return out


def matriz_cka(lista_grams, camadas=None, debiased=True):
    """CKA entre todas as redes, por camada. lista_grams: uma saída de grams() por rede.
    Devolve (M, camadas), com M de forma camadas × redes × redes."""
    camadas = list(camadas or lista_grams[0])
    n = len(lista_grams)
    M = np.ones((len(camadas), n, n))
    for li, c in enumerate(camadas):
        G = [centrar_gram(g[c], debiased) for g in lista_grams]
        nrm = [np.linalg.norm(g) for g in G]
        for i, j in combinations(range(n), 2):
            M[li, i, j] = M[li, j, i] = float(G[i].ravel() @ G[j].ravel() / (nrm[i] * nrm[j] + 1e-12))
    return M, camadas


# ======================================================================================
# piso de sementes, Δ e teste de permutação
# ======================================================================================
def pares(condicoes, a, b):
    """Pares de redes (i, j): da mesma condição a (se a == b) ou um de a e outro de b."""
    condicoes = np.asarray(condicoes)
    ia, ib = np.flatnonzero(condicoes == a), np.flatnonzero(condicoes == b)
    if a == b:
        return list(combinations(ia, 2))
    return [(i, j) for i in ia for j in ib]


def teste_permutacao(Mli, ia, ib):
    """Teste de permutação exato para duas condições (redes ia e ib, numa camada).

    Estatística Δ = média do CKA dentro das condições − média do CKA entre elas. Os rótulos de condição são
    embaralhados entre as redes de todas as formas possíveis; p = fração das divisões com Δ ≥ Δ observado.
    Com 5 + 5 redes há 126 divisões distintas, então o menor p possível é 1/126 ≈ 0,008.
    """
    ia, ib = list(ia), list(ib)
    idx = ia + ib

    def stat(grupo_a):
        a = [i for i in idx if i in grupo_a]
        b = [i for i in idx if i not in grupo_a]
        dentro = [Mli[i, j] for g in (a, b) for i, j in combinations(g, 2)]
        entre = [Mli[i, j] for i in a for j in b]
        return np.mean(dentro) - np.mean(entre)

    if len(ia) < 2 or len(ib) < 2:
        return np.nan, np.nan
    obs = stat(set(ia))
    divisoes = combinations(idx, len(ia))
    if len(ia) == len(ib):                       # grupos do mesmo tamanho: cada divisão aparece duas vezes
        divisoes = (c for c in divisoes if idx[0] in c)
    todas = np.array([stat(set(c)) for c in divisoes])
    return float(obs), float(np.mean(todas >= obs - 1e-12))


def piso(M, camadas, condicoes):
    """CKA médio entre as sementes de cada condição (o 'piso' de ruído), por camada."""
    conds = list(dict.fromkeys(condicoes))
    return pd.DataFrame({c: [np.mean([M[li, i, j] for i, j in pares(condicoes, c, c)] or [np.nan])
                             for li in range(len(camadas))] for c in conds}, index=list(camadas))


def comparar_condicoes(M, camadas, condicoes, somente=None):
    """Para cada camada e par de condições: pisos, CKA entre elas, Δ, p (permutação) e o critério conservador
    do grupo (todos os pares entre condições abaixo de todos os pares dentro delas).

    somente: lista de camadas a incluir (padrão: todas)."""
    conds = list(dict.fromkeys(condicoes))
    linhas = []
    for li, cam in enumerate(camadas):
        if somente and cam not in somente:
            continue
        for a, b in combinations(conds, 2):
            dentro = [M[li, i, j] for c in (a, b) for i, j in pares(condicoes, c, c)]
            entre = [M[li, i, j] for i, j in pares(condicoes, a, b)]
            d, p = teste_permutacao(M[li], np.flatnonzero(np.asarray(condicoes) == a),
                                    np.flatnonzero(np.asarray(condicoes) == b))
            linhas.append({"camada": cam, "par": f"{a} × {b}",
                           "piso (média)": np.mean(dentro) if dentro else np.nan,
                           "entre (média)": np.mean(entre), "Δ": d, "p": p,
                           "critério conservador": bool(dentro) and max(entre) < min(dentro)})
    return pd.DataFrame(linhas)


# ======================================================================================
# figuras
# ======================================================================================
def figura_camadas(M, camadas, condicoes, ax=None, titulo=None):
    """CKA por camada em três grupos de pares: mesma condição (piso), condições diferentes e rede treinada × rede
    sem treino (condição 'aleatória'). Linha = média; faixa = mínimo–máximo."""
    import matplotlib.pyplot as plt
    condicoes = np.asarray(condicoes)
    treinadas = [c for c in dict.fromkeys(condicoes) if c != "aleatória"]
    grupos = [
        ([p for c in treinadas for p in pares(condicoes, c, c)], "#2a78d6", "mesma condição, sementes diferentes (piso)"),
        ([p for a, b in combinations(treinadas, 2) for p in pares(condicoes, a, b)], "#e34948", "condições diferentes"),
        ([(i, j) for i in np.flatnonzero(condicoes != "aleatória") for j in np.flatnonzero(condicoes == "aleatória")],
         "#52514e", "rede treinada × rede sem treino"),
    ]
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 3.4))
    x = np.arange(len(camadas))
    for ps, cor, rot in grupos:
        if not ps:
            continue
        V = np.array([[M[li, i, j] for i, j in ps] for li in range(len(camadas))])
        ax.plot(x, V.mean(1), "-o", ms=4, lw=2, color=cor, label=f"{rot} ({len(ps)} pares)", markeredgecolor="white")
        ax.fill_between(x, V.min(1), V.max(1), color=cor, alpha=0.13, lw=0)
    ax.set_xticks(x, [c.replace("conv", "") for c in camadas])
    ax.set_xlabel("camada")
    ax.set_ylabel("CKA")
    ax.set_ylim(-0.05, 1.02)
    ax.yaxis.grid(True, color="#e6e6e3")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    if titulo:
        ax.set_title(titulo, loc="left", fontsize=9.5)
    return ax


def figura_matriz(M, camadas, nomes, camada, ax=None, vmin=0, vmax=1):
    """Mapa de calor do CKA entre todas as redes numa camada."""
    import matplotlib.pyplot as plt
    li = list(camadas).index(camada)
    if ax is None:
        _, ax = plt.subplots(figsize=(0.42 * len(nomes) + 2, 0.42 * len(nomes) + 1.2))
    im = ax.imshow(M[li], vmin=vmin, vmax=vmax, cmap="viridis")
    ax.set_xticks(range(len(nomes)), nomes, rotation=90, fontsize=7)
    ax.set_yticks(range(len(nomes)), nomes, fontsize=7)
    ax.set_title(camada, loc="left", fontsize=9.5)
    if len(nomes) <= 8:
        for i in range(len(nomes)):
            for j in range(len(nomes)):
                ax.text(j, i, f"{M[li, i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if M[li, i, j] < 0.6 * vmax else "black")
    plt.colorbar(im, ax=ax, shrink=0.8, label="CKA")
    return ax

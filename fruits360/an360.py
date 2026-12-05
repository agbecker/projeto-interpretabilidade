"""Análises do experimento Fruits-360 (modelos em f360.py). Foco em COMO a representação de 'maçã' muda.

Grupos de modelos: '32px', '96px' (6 condições × 5 sementes cada) e '96px cinza' (controle: condição tomate
treinada em tons de cinza). As imagens de sonda são geradas em 100 × 100 e cada modelo as reduz à própria
resolução, de modo que todos veem exatamente as mesmas sondas.
"""
import io
import sys
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv
from scipy import ndimage
from PIL import Image
from scipy.stats import rankdata, spearmanr

import f360

sys.path.insert(0, str(f360.REPO / "cka"))
import cka  # noqa: E402  (biblioteca de CKA compartilhada do repositório)

FIG = f360.AQUI / "figuras"
CONDS = list(f360.CONDICOES)
COR = dict(zip(CONDS, ["#e34948", "#e87ba4", "#eb6834", "#1baf7a", "#2a78d6", "#8a8984"]))
MARCA = dict(zip(CONDS, ["o", "v", "s", "^", "D", "X"]))
TINTA, TINTA2, GRADE = "#222222", "#666666", "#e6e6e3"
GRUPOS = [("32px", 32, False), ("96px", 96, False)]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TINTA2, "xtick.color": TINTA2,
                     "ytick.color": TINTA2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9.5, "axes.titlecolor": TINTA, "axes.titlelocation": "left"})
_MEM = {}


def _salvar(fig, nome):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{nome}.png", dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def _ms(v):
    v = np.asarray(v, float)
    return f"{np.nanmean(v):.2f} ± {np.nanstd(v):.2f}"


def _modelos(grupo):
    tam, cz = {"32px": (32, False), "96px": (96, False), "96px cinza": (96, True)}[grupo]
    conds = ["tomate"] if cz else CONDS
    return f360.modelos(tam, cz, conds)


def _t(x):
    """uint8 N×H×W×3 → tensor [0, 1]."""
    return torch.tensor(np.asarray(x)).permute(0, 3, 1, 2).float() / 255


def _rival(cond):
    cl = f360.CONDICOES[cond]
    return cl[2] if len(cl) > 3 else None


# ======================================================================================
# 0. amostras e desempenho
# ======================================================================================
def amostras(n=8):
    classes = ["maçã", "laranja", "tomate", "morango", "pimentão vermelho", "pera", "couve-flor", "outros"]
    fig, axs = plt.subplots(len(classes), n, figsize=(1.0 * n, 1.05 * len(classes)))
    for i, c in enumerate(classes):
        X, var = f360.imagens(c, com_variedade=True)
        sel = np.linspace(0, len(X) - 1, n).astype(int)
        for j, k in enumerate(sel):
            axs[i, j].imshow(X[k]); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        axs[i, 0].set_ylabel(c, fontsize=8)
    fig.tight_layout(pad=0.2)
    _salvar(fig, "amostras")


def resolucoes():
    """A mesma maçã, tomate e morango como as redes de 32 e de 96 px os veem."""
    fig, axs = plt.subplots(2, 6, figsize=(7.5, 2.7))
    exemplos = [("maçã", 3), ("maçã", 140), ("tomate", 10), ("morango", 5), ("pimentão vermelho", 3), ("pera", 30)]
    for j, (c, k) in enumerate(exemplos):
        x = f360.imagens(c)[k:k + 1]
        for i, tam in enumerate((32, 96)):
            axs[i, j].imshow(f360.reduzir(x, tam)[0].permute(1, 2, 0).numpy(), interpolation="nearest")
            axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        axs[0, j].set_title(c, fontsize=8, loc="center")
    axs[0, 0].set_ylabel("32 × 32"); axs[1, 0].set_ylabel("96 × 96")
    fig.tight_layout(pad=0.2)
    _salvar(fig, "resolucoes")


def acuracia():
    import json
    linhas = []
    for g, tam, cz in GRUPOS + [("96px cinza", 96, True)]:
        for c in (["tomate"] if cz else CONDS):
            for s in f360.SEMENTES:
                rd = f360.run_dir(c, tam, s, cz)
                if not (rd / "test_metrics.json").is_file():
                    continue
                bruto = (rd / "test_metrics.json").read_bytes()
                try:
                    texto = bruto.decode("utf-8")
                except UnicodeDecodeError:          # o treino gravou com a codificação padrão do Windows
                    texto = bruto.decode("cp1252")
                m = json.loads(texto)["final"]
                linhas.append({"grupo": g, "condição": c, "teste": m["test_acc"], "maçã": m["per_class"]["maçã"],
                               "rival": m["per_class"].get(_rival(c), np.nan) if _rival(c) else np.nan})
    df = pd.DataFrame(linhas)
    return df.groupby(["grupo", "condição"], sort=False)[["teste", "maçã", "rival"]].agg(_ms).unstack(0)


# ======================================================================================
# 1. sondas a partir de imagens reais (o fundo branco permite mexer só no objeto)
# ======================================================================================
def _mascaras(X):
    return np.stack([f360.mascara(x) for x in X])


def _cor_media(x, m):
    return x[m].mean(0)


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
        c = np.array([128, 128, 128]) if cinza else _cor_media(X[i], M[i])
        out[i][M[i]] = c
    return out


def _vestir(xB, mB, mA):
    """A aparência da fruta B (casca, cor, sombreamento) deformada até a caixa da silhueta A e recortada por ela.
    Pixels de A não cobertos pela fruta B recebem o pixel de B mais próximo."""
    ys, xs = np.nonzero(mA)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    yb, xb = np.nonzero(mB)
    crop = xB[yb.min():yb.max() + 1, xb.min():xb.max() + 1]
    cm = mB[yb.min():yb.max() + 1, xb.min():xb.max() + 1]
    tam = (x1 - x0, y1 - y0)
    img = np.array(Image.fromarray(crop).resize(tam, Image.BILINEAR)).astype(float)
    msk = np.array(Image.fromarray(cm.astype(np.uint8) * 255).resize(tam, Image.NEAREST)) > 127
    msk = ndimage.binary_erosion(msk, iterations=2) if ndimage.binary_erosion(msk, iterations=2).any() else msk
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


def _conflito(XA, MA, XB, MB, n=None, semente=0):
    """Forma (silhueta) de A com a aparência (casca, cor, sombreamento) de B."""
    rng = np.random.default_rng(semente)
    n = n or len(XA)
    ia, ib = rng.permutation(len(XA))[:n], rng.integers(0, len(XB), n)
    return np.stack([_vestir(XB[b], MB[b], MA[a]) for a, b in zip(ia, ib)])


def _sondas_maca():
    if "sondas" in _MEM:
        return _MEM["sondas"]
    X = f360.imagens("maçã")
    M = _mascaras(X)
    S = {"original": X}
    for g in (60, 120, 180, 240, 300):
        S[f"matiz +{g}°"] = _matiz_objeto(X, M, g)
    S["fruta em cinza"] = _cinza_objeto(X, M)
    S["silhueta na cor média"] = _silhueta(X, M)
    S["silhueta cinza"] = _silhueta(X, M, cinza=True)
    S["aparência num disco"] = _casca_no_disco(X, M)
    _MEM["sondas"] = S
    return S


def exemplos_sondas(n=5):
    S = _sondas_maca()
    sel = np.linspace(0, len(S["original"]) - 1, n).astype(int)
    fig, axs = plt.subplots(n, len(S), figsize=(1.0 * len(S), 1.05 * n))
    for j, (t, X) in enumerate(S.items()):
        for i, k in enumerate(sel):
            axs[i, j].imshow(X[k]); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        axs[0, j].set_title(t, fontsize=6.5, loc="center")
    fig.tight_layout(pad=0.2)
    _salvar(fig, "exemplos_sondas")


def pistas_maca():
    """% das maçãs ainda classificadas como maçã depois de cada manipulação, por condição e resolução."""
    S = _sondas_maca()
    linhas = []
    for g, _, _ in GRUPOS + [("96px cinza", 96, True)]:
        for m in _modelos(g):
            io_ = m.classes.index("outros")
            for t, X in S.items():
                P = f360.probs(m, _t(X))
                pred = P.argmax(1)
                Pf = P.copy(); Pf[:, io_] = -1
                lin = {"grupo": g, "cond": m.cond, "semente": m.semente, "sonda": t,
                       "acerto": float((pred == m.classes.index("maçã")).mean()),
                       "acerto entre frutas": float((Pf.argmax(1) == m.classes.index("maçã")).mean())}
                for j, c in enumerate(m.classes):
                    lin[f"→ {c}"] = float((pred == j).mean())
                linhas.append(lin)
    df = pd.DataFrame(linhas)
    _MEM["pistas"] = df
    sondas = list(S)
    fig, axs = plt.subplots(2, len(GRUPOS), figsize=(6.5 * len(GRUPOS), 7.2), sharey=True, squeeze=False,
                            gridspec_kw={"wspace": 0.04, "hspace": 0.55})
    for linha, (met, rot) in enumerate((("acerto", "classificadas como maçã"),
                                        ("acerto entre frutas", "maçã entre as frutas (ignorando 'outros')"))):
        for ax, (g, _, _) in zip(axs[linha], GRUPOS):
            for k, c in enumerate(CONDS):
                d = df[(df.grupo == g) & (df.cond == c)].groupby("sonda")[met]
                mu, sd = d.mean().loc[sondas].values, d.std().loc[sondas].values
                x = np.arange(len(sondas)) + (k - 2.5) * 0.12
                ax.errorbar(x, mu, yerr=sd, fmt=MARCA[c], color=COR[c], ms=5, lw=1, label=c, markeredgecolor="white",
                            markeredgewidth=0.5)
            if g == "96px":
                d = df[df.grupo == "96px cinza"].groupby("sonda")[met]
                if len(d.mean()):
                    ax.errorbar(np.arange(len(sondas)) + 0.42, d.mean().loc[sondas].values, yerr=d.std().loc[sondas].values,
                                fmt="*", color="#52514e", ms=7, lw=1, label="tomate, treino em cinza")
            ax.set_xticks(range(len(sondas)), sondas, rotation=35, ha="right", fontsize=7.5)
            ax.set_ylim(-0.03, 1.03); ax.yaxis.grid(True, color=GRADE); ax.set_axisbelow(True)
            ax.set_title(f"redes de {g}: % {rot}")
        axs[linha, 0].set_ylabel("média ± dp (5 sementes)")
    axs[0, -1].legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _salvar(fig, "pistas_maca")
    return df.groupby(["sonda", "grupo", "cond"], sort=False)[["acerto", "acerto entre frutas"]].mean().unstack([1, 2]).loc[
        sondas].round(2)


def destino_sonda(sonda, grupo="96px"):
    df = _MEM["pistas"]
    d = df[(df.sonda == sonda) & (df.grupo == grupo)]
    cols = [c for c in d.columns if c.startswith("→ ")]
    return (100 * d.groupby("cond", sort=False)[cols].mean()).round(0).dropna(axis=1, how="all")


# ======================================================================================
# 2. conflito de pistas: forma de uma classe, casca de outra
# ======================================================================================
def conflito():
    """Para cada condição: silhueta da maçã com a casca do rival (e o inverso), e maçã × laranja.
    Viés de forma = escolhas pela classe da forma / (escolhas pela forma + escolhas pela casca)."""
    base = {}
    for c in ["maçã", "laranja", "tomate", "morango", "pimentão vermelho", "pera", "couve-flor"]:
        X = f360.imagens(c)
        base[c] = (X, _mascaras(X))
    linhas, exemplos = [], {}
    for g, _, _ in GRUPOS + [("96px cinza", 96, True)]:
        for m in _modelos(g):
            pares = [("maçã", "laranja"), ("laranja", "maçã")]
            r = _rival(m.cond)
            if r:
                pares += [("maçã", r), (r, "maçã")]
            for forma, casca in pares:
                chave = (forma, casca)
                if chave not in exemplos:
                    exemplos[chave] = _conflito(*base[forma], *base[casca], n=120)
                pred = f360.probs(m, _t(exemplos[chave])).argmax(1)
                pf = (pred == m.classes.index(forma)).mean()
                pc = (pred == m.classes.index(casca)).mean()
                linhas.append({"grupo": g, "cond": m.cond, "semente": m.semente, "forma": forma, "casca": casca,
                               "segue a forma": pf, "segue a casca": pc, "outra": 1 - pf - pc,
                               "viés de forma": pf / max(pf + pc, 1e-9)})
    df = pd.DataFrame(linhas)
    _MEM["conflito"] = (df, exemplos)
    return df


def figura_conflito():
    df, ex = _MEM["conflito"]
    # exemplos
    pares = [("maçã", "tomate"), ("tomate", "maçã"), ("maçã", "morango"), ("morango", "maçã"),
             ("maçã", "pimentão vermelho"), ("maçã", "pera"), ("maçã", "laranja"), ("laranja", "maçã")]
    fig, axs = plt.subplots(2, len(pares), figsize=(1.25 * len(pares), 2.9))
    for j, p in enumerate(pares):
        for i in range(2):
            axs[i, j].imshow(ex[p][i]); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        axs[0, j].set_title(f"forma: {p[0]}\ncasca: {p[1]}", fontsize=6.5, loc="center")
    fig.tight_layout(pad=0.2)
    _salvar(fig, "conflito_exemplos")
    # viés de forma: maçã-forma × rival-casca e rival-forma × maçã-casca
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw={"wspace": 0.25})
    paineis = [("forma de maçã, casca do rival", lambda d: d[(d.forma == "maçã") & (d.casca != "laranja")]),
               ("forma do rival, casca de maçã", lambda d: d[(d.casca == "maçã") & (d.forma != "laranja")]),
               ("maçã × laranja (os dois sentidos)", lambda d: d[((d.forma == "laranja") | (d.casca == "laranja"))])]
    conds_r = [c for c in CONDS if _rival(c)]
    for ax, (tit, f) in zip(axs, paineis):
        for gi, (g, _, _) in enumerate(GRUPOS + [("96px cinza", 96, True)]):
            d = f(df[df.grupo == g])
            cs = conds_r if "rival" in tit else CONDS
            if g == "96px cinza":
                cs = ["tomate"]
            for k, c in enumerate(cs):
                v = d[d.cond == c].groupby("semente")["viés de forma"].mean().values
                if not len(v):
                    continue
                x = CONDS.index(c) + (gi - 1) * 0.27
                cor = COR[c] if g != "96px cinza" else "#52514e"
                ax.bar(x, v.mean(), width=0.25, color=cor, alpha=0.3 if g == "32px" else 0.85,
                       label=None)
                ax.scatter(np.full(len(v), x), v, s=9, color=cor, zorder=3, edgecolor="white", linewidth=0.4)
        ax.axhline(0.5, color="#999999", lw=1, ls="--")
        ax.set_xticks(range(len(CONDS)), CONDS, rotation=30, ha="right", fontsize=7.5)
        ax.set_ylim(0, 1); ax.yaxis.grid(True, color=GRADE); ax.set_axisbelow(True)
        ax.set_title(tit)
    axs[0].set_ylabel("viés de forma\n(forma / (forma + casca))")
    fig.text(0.1, -0.16, "barra clara = 32 px · barra escura = 96 px · barra cinza (só tomate) = 96 px treinado em tons "
                         "de cinza · pontos = sementes · 0,5 = forma e casca empatam", fontsize=7.5, color=TINTA2)
    _salvar(fig, "conflito_vies")
    tab = df.groupby(["forma", "casca", "grupo", "cond"], sort=False)[["segue a forma", "segue a casca"]].mean()
    return (100 * tab).round(0).unstack(2)


# ======================================================================================
# 3. estímulos sintéticos em alta resolução
# ======================================================================================
FORMAS = ["redonda", "achatada", "pera", "cone", "alongada"]
CORES_SINT = {"vermelho": (0.80, 0.08, 0.07), "verde": (0.42, 0.70, 0.18), "amarelo": (0.94, 0.80, 0.20),
              "laranja": (0.97, 0.55, 0.08)}
TEXTURAS = ["lisa com brilho", "porosa", "sementes"]
TOPOS = ["cabinho", "sépalas", "nada"]


def _mascara_forma(forma, xx, yy, cx, cy, R):
    if forma == "redonda":
        d = np.hypot(xx - cx, yy - cy) / R
        return d <= 1, d, cy - R
    if forma == "achatada":
        d = np.hypot((xx - cx) / (1.12 * R), (yy - cy) / (0.86 * R))
        return d <= 1, d, cy - 0.86 * R
    if forma == "alongada":
        d = np.hypot((xx - cx) / (0.72 * R), (yy - cy) / (1.18 * R))
        return d <= 1, d, cy - 1.18 * R
    if forma == "cone":   # morango: ombros arredondados em cima, ponta embaixo
        t = (yy - (cy - 0.9 * R)) / (2.0 * R)
        tc = np.clip(t, 0, 1)
        w = np.where(tc < 0.28, 0.98 * R * np.sqrt(np.clip(1 - ((0.28 - tc) / 0.28) ** 2, 0, 1)),
                     0.98 * R * np.clip(1 - (tc - 0.28) / 0.72, 0, 1) ** 0.75)
        dentro = (np.abs(xx - cx) <= w) & (t >= 0) & (t <= 1)
        d = np.clip(np.hypot((xx - cx) / R, (yy - cy) / (1.1 * R)), 0, 1.5)
        return dentro, d, cy - 0.9 * R
    c1, r1 = np.array([cx, cy - 0.62 * R]), 0.5 * R                  # pera
    c2, r2 = np.array([cx, cy + 0.28 * R]), 0.86 * R
    v = c2 - c1
    t = np.clip(((xx - c1[0]) * v[0] + (yy - c1[1]) * v[1]) / (v @ v), 0, 1)
    px, py = c1[0] + t * v[0], c1[1] + t * v[1]
    r = r1 + t * (r2 - r1)
    dist = np.hypot(xx - px, yy - py)
    return dist <= r, np.clip(dist / r, 0, 1.5), c1[1] - r1


def estimulos(n_por=6, semente=0, S=200, saida=100):
    rng = np.random.default_rng(semente)
    yy, xx = np.mgrid[0:S, 0:S].astype(float) + 0.5
    imgs, linhas = [], []
    for forma in FORMAS:
        for cor, rgb in CORES_SINT.items():
            for tex in TEXTURAS:
                for topo in TOPOS:
                    for _ in range(n_por):
                        cx, cy = S / 2 + rng.uniform(-6, 6), S / 2 + rng.uniform(-2, 8)
                        R = rng.uniform(0.29, 0.34) * S
                        img = np.ones((S, S, 3))                       # fundo branco, como no Fruits-360
                        dentro, d, topo_y = _mascara_forma(forma, xx, yy, cx, cy, R)
                        sombra = 0.55 + 0.45 * np.sqrt(np.clip(1 - np.clip(d, 0, 1) ** 2, 0, 1))
                        obj = (np.array(rgb) * (1 + rng.uniform(-0.06, 0.06, 3)))[None, None] * sombra[..., None]
                        if tex == "lisa com brilho":
                            hx, hy = cx - 0.35 * R, cy - 0.35 * R
                            b = 0.6 * np.exp(-((xx - hx) ** 2 + (yy - hy) ** 2) / (2 * (0.15 * R) ** 2))
                            obj = obj * (1 - b[..., None]) + b[..., None]
                        elif tex == "porosa":
                            ru = np.kron(rng.normal(0, 1, (S // 5, S // 5)), np.ones((5, 5)))
                            obj = obj * (1 + 0.15 * ru[..., None]) * 0.93
                        else:                                          # sementes amareladas em grade irregular
                            pts = rng.uniform(0, S, (int(S * S / 90), 2))
                            semente_m = np.zeros((S, S), bool)
                            for py, px in pts:
                                semente_m |= ((yy - py) ** 2 / 4.0 + (xx - px) ** 2 / 2.0) <= 1.0
                            obj = np.where(semente_m[..., None], np.array([0.93, 0.85, 0.35]), obj)
                        img = np.where(dentro[..., None], obj, img)
                        if topo == "cabinho":
                            haste = (np.abs(xx - cx - 0.15 * (topo_y - yy)) < 0.05 * R) & (yy > topo_y - 0.3 * R) & (yy < topo_y + 0.12 * R)
                            img = np.where(haste[..., None], np.array([0.35, 0.23, 0.10]), img)
                        elif topo == "sépalas":
                            ang = np.arctan2(yy - topo_y, xx - cx)
                            rr = np.hypot(yy - topo_y, xx - cx)
                            folha = (rr < 0.42 * R * (0.55 + 0.45 * np.abs(np.cos(2.5 * ang)))) & (yy < topo_y + 0.25 * R)
                            img = np.where(folha[..., None], np.array([0.20, 0.50, 0.15]), img)
                        x = torch.tensor(np.clip(img, 0, 1)).permute(2, 0, 1).float()[None]
                        imgs.append(F.interpolate(x, size=saida, mode="area")[0])
                        linhas.append({"forma": forma, "cor": cor, "textura": tex, "topo": topo})
    return torch.stack(imgs), pd.DataFrame(linhas)


def mostrar_estimulos():
    X, T = estimulos(n_por=1)
    linhas = [(f, t) for f in FORMAS for t in TEXTURAS]
    cols = [(c, tp) for c in CORES_SINT for tp in ("cabinho", "sépalas")]
    fig, axs = plt.subplots(len(linhas), len(cols), figsize=(0.95 * len(cols), 0.95 * len(linhas)))
    for i, (f, t) in enumerate(linhas):
        for j, (c, tp) in enumerate(cols):
            k = T.index[(T.forma == f) & (T.textura == t) & (T.cor == c) & (T.topo == tp)][0]
            axs[i, j].imshow(X[k].permute(1, 2, 0).numpy()); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        axs[i, 0].set_ylabel(f"{f}\n{t}", fontsize=6)
    for j, (c, tp) in enumerate(cols):
        axs[0, j].set_title(f"{c}\n{tp}", fontsize=6, loc="center")
    fig.tight_layout(pad=0.1)
    _salvar(fig, "estimulos_exemplos")


def sinteticos(n_por=6):
    X, T = estimulos(n_por=n_por)
    linhas = []
    for g, _, _ in GRUPOS + [("96px cinza", 96, True)]:
        for m in _modelos(g):
            P = f360.probs(m, X)
            d = T.copy()
            d["grupo"], d["cond"], d["semente"] = g, m.cond, m.semente
            io_ = m.classes.index("outros")
            Pf = P.copy(); Pf[:, io_] = 0
            Pf /= Pf.sum(1, keepdims=True)
            d["p(maçã)"] = Pf[:, m.classes.index("maçã")]           # entre as frutas (sem 'outros')
            d["p(outros)"] = P[:, io_]
            d["vencedora"] = [m.classes[k] for k in P.argmax(1)]
            d["vencedora entre frutas"] = [m.classes[k] for k in Pf.argmax(1)]
            linhas.append(d)
    df = pd.concat(linhas, ignore_index=True)
    _MEM["sinteticos"] = df
    for g, _, _ in GRUPOS:
        fig, axs = plt.subplots(1, len(CONDS), figsize=(2.55 * len(CONDS), 2.8), gridspec_kw={"wspace": 0.08})
        for ax, c in zip(axs, CONDS):
            M = df[(df.grupo == g) & (df.cond == c)].groupby(["forma", "cor"])["p(maçã)"].mean().unstack().loc[FORMAS, list(CORES_SINT)]
            ax.imshow(M.values, cmap="Reds", vmin=0, vmax=1)
            for i in range(len(FORMAS)):
                for j in range(len(CORES_SINT)):
                    v = M.values[i, j]
                    ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.55 else TINTA)
            ax.set_xticks(range(len(CORES_SINT)), list(CORES_SINT), rotation=40, ha="right", fontsize=7.5)
            ax.set_yticks(range(len(FORMAS)), FORMAS if ax is axs[0] else [], fontsize=7.5)
            ax.set_title(c, loc="center")
            for sp in ax.spines.values():
                sp.set_visible(False)
        fig.suptitle(f"redes de {g}: p(maçã | fruta) média (%) nos estímulos sintéticos, por forma e cor (probabilidade "
                     f"renormalizada sem 'outros')", fontsize=9, x=0.07,
                     ha="left", y=1.07)
        _salvar(fig, f"sinteticos_{g}")
    return efeitos_sinteticos()


def efeitos_sinteticos():
    df = _MEM["sinteticos"]
    contrastes = [("cor", "vermelho", "verde"), ("cor", "vermelho", "amarelo"), ("forma", "redonda", "achatada"),
                  ("forma", "redonda", "cone"), ("forma", "redonda", "pera"), ("textura", "lisa com brilho", "sementes"),
                  ("textura", "lisa com brilho", "porosa"), ("topo", "cabinho", "sépalas")]
    linhas = []
    for g, _, _ in GRUPOS + [("96px cinza", 96, True)]:
        for c in (["tomate"] if g == "96px cinza" else CONDS):
            d = df[(df.grupo == g) & (df.cond == c)]
            lin = {"grupo": g, "condição": c}
            for f, a, b in contrastes:
                v = [d[(d.semente == s) & (d[f] == a)]["p(maçã)"].mean() - d[(d.semente == s) & (d[f] == b)]["p(maçã)"].mean()
                     for s in f360.SEMENTES]
                lin[f"{a} − {b}"] = round(float(np.mean(v)), 2)
            linhas.append(lin)
    return pd.DataFrame(linhas).set_index(["grupo", "condição"]).T


def vencedoras(combos=None, grupo="96px", coluna="vencedora entre frutas"):
    df = _MEM["sinteticos"]
    combos = combos or [("redonda", "vermelho", "lisa com brilho", "cabinho"), ("redonda", "vermelho", "lisa com brilho", "sépalas"),
                        ("achatada", "vermelho", "lisa com brilho", "sépalas"), ("cone", "vermelho", "sementes", "sépalas"),
                        ("redonda", "vermelho", "sementes", "cabinho"), ("redonda", "verde", "lisa com brilho", "cabinho"),
                        ("pera", "verde", "lisa com brilho", "cabinho"), ("alongada", "vermelho", "lisa com brilho", "nada")]
    linhas = []
    for combo in combos:
        for c in CONDS:
            d = df[(df.grupo == grupo) & (df.cond == c) & (df.forma == combo[0]) & (df.cor == combo[1]) &
                   (df.textura == combo[2]) & (df.topo == combo[3])]
            frac = d[coluna].value_counts(normalize=True)
            lin = {"estímulo": ", ".join(combo), "condição": c, "→ outros (%)": round(100 * (d["vencedora"] == "outros").mean())}
            lin.update({k: round(100 * v) for k, v in frac.items()})
            linhas.append(lin)
    return pd.DataFrame(linhas).fillna(0).set_index(["estímulo", "condição"])


# ======================================================================================
# 4. quais maçãs (variedades) e quais frutas nunca vistas cada rival "rouba"
# ======================================================================================
def variedades():
    X, var = f360.imagens("maçã", com_variedade=True)
    Xt = _t(X)
    linhas = []
    for g, _, _ in GRUPOS:
        for m in _modelos(g):
            L = f360.logits(m, Xt)
            ia = m.classes.index("maçã")
            marg = L[:, ia] - np.delete(L, ia, 1).max(1)
            for v in np.unique(var):
                linhas.append({"grupo": g, "cond": m.cond, "semente": m.semente, "variedade": v.replace("Apple ", ""),
                               "margem": float(np.median(marg[var == v])), "acerto": float((L[var == v].argmax(1) == ia).mean())})
    df = pd.DataFrame(linhas)
    ordem = ["Granny Smith", "Golden", "Red Yellow", "Pink Lady", "Braeburn", "Red", "Crimson Snow", "Red Delicious"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.0), gridspec_kw={"wspace": 0.25})
    for ax, (g, _, _) in zip(axs, GRUPOS):
        M = df[df.grupo == g].groupby(["cond", "variedade"])["margem"].mean().unstack().loc[CONDS, ordem]
        M = M.sub(M.loc["couve-flor"], axis=1)           # relativo à condição distante
        ax.imshow(M.values, cmap="RdBu", vmin=-12, vmax=12, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M.values[i, j]:+.1f}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(ordem)), ordem, rotation=35, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(CONDS)), CONDS, fontsize=7.5)
        ax.set_title(f"redes de {g}: margem nas maçãs de cada variedade, menos a da condição couve-flor")
        for sp in ax.spines.values():
            sp.set_visible(False)
    _salvar(fig, "variedades")
    _MEM["variedades"] = df
    return df.groupby(["variedade", "grupo", "cond"])["margem"].mean().unstack([1, 2]).loc[ordem].round(1)


def frutas_nunca_vistas():
    """% das imagens de classes que nunca entram em treino (e dos rivais, quando ausentes) classificadas como maçã."""
    sondas = list(f360.SONDAS_FORA) + ["tomate", "morango", "pimentão vermelho", "pera", "couve-flor"]
    Xs = {s: _t(f360.imagens(s)) for s in sondas}
    linhas = []
    for g, _, _ in GRUPOS + [("96px cinza", 96, True)]:
        for m in _modelos(g):
            for s, X in Xs.items():
                if s in m.classes:
                    continue
                pred = f360.probs(m, X).argmax(1)
                lin = {"grupo": g, "cond": m.cond, "semente": m.semente, "sonda": s,
                       "→ maçã": float((pred == m.classes.index("maçã")).mean())}
                r = _rival(m.cond)
                lin["→ rival"] = float((pred == m.classes.index(r)).mean()) if r else np.nan
                linhas.append(lin)
    df = pd.DataFrame(linhas)
    _MEM["nunca_vistas"] = df
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"wspace": 0.04})
    for ax, (g, _, _) in zip(axs, GRUPOS):
        M = df[df.grupo == g].groupby(["cond", "sonda"])["→ maçã"].mean().unstack().reindex(index=CONDS, columns=sondas)
        ax.imshow(np.nan_to_num(M.values, nan=0), cmap="Reds", vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.values[i, j]
                ax.text(j, i, "–" if np.isnan(v) else f"{100 * v:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if (not np.isnan(v) and v > 0.55) else TINTA)
        ax.set_xticks(range(len(sondas)), sondas, rotation=50, ha="right", fontsize=7)
        ax.set_yticks(range(len(CONDS)), CONDS if ax is axs[0] else [], fontsize=7.5)
        ax.set_title(f"redes de {g}: % classificado como maçã (– = classe treinada)")
        for sp in ax.spines.values():
            sp.set_visible(False)
    _salvar(fig, "nunca_vistas")
    return (100 * df.groupby(["sonda", "grupo", "cond"])["→ maçã"].mean().unstack([1, 2])).round(0).reindex(sondas)


# ======================================================================================
# 5. COMO a geometria das maçãs é organizada: cor, forma ou textura? (RSA parcial por camada)
# ======================================================================================
def _lab(rgb):
    """RGB [0, 1] → CIELab (D65)."""
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _descritores(X, M):
    """Por imagem: cor (Lab médio do objeto), forma (máscara normalizada 32 × 32) e textura (energia de Gabor no
    objeto, 4 orientações × 2 escalas, em luminância normalizada)."""
    cor = np.stack([_lab(x[m] / 255.0).mean(0) for x, m in zip(X, M)])
    formas = []
    for m in M:
        ys, xs = np.nonzero(m)
        crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(float)
        formas.append(F.interpolate(torch.tensor(crop)[None, None], size=(32, 32), mode="bilinear")[0, 0].numpy() > 0.5)
    formas = np.stack(formas)
    lum = torch.tensor((X @ np.array([0.299, 0.587, 0.114])) / 255.0).float()[:, None]
    ks = []
    for lam in (4.0, 8.0):
        for th in np.arange(4) * np.pi / 4:
            r = int(lam)
            yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
            xr = xx * np.cos(th) + yy * np.sin(th)
            k = np.exp(-(xx ** 2 + yy ** 2) / (2 * (0.5 * lam) ** 2)) * np.cos(2 * np.pi * xr / lam)
            k -= k.mean()
            ks.append(torch.tensor(k / np.abs(k).sum()).float())
    tex = []
    for k in ks:
        resp = F.conv2d(lum, k[None, None], padding=k.shape[-1] // 2).abs()[:, 0].numpy()
        tex.append(np.array([resp[i][M[i]].mean() / (lum[i, 0].numpy()[M[i]].mean() + 1e-3) for i in range(len(X))]))
    tex = np.stack(tex, 1)
    return cor, formas, tex


def _rdm_atributos(X, M):
    cor, formas, tex = _descritores(X, M)
    R_cor = np.linalg.norm(cor[:, None] - cor[None], axis=-1)
    f = formas.reshape(len(formas), -1)
    inter = (f[:, None] & f[None]).sum(-1)
    uni = (f[:, None] | f[None]).sum(-1)
    R_forma = 1 - inter / np.maximum(uni, 1)
    tz = (tex - tex.mean(0)) / (tex.std(0) + 1e-9)
    R_tex = np.linalg.norm(tz[:, None] - tz[None], axis=-1)
    return {"cor": R_cor, "forma": R_forma, "textura": R_tex}


def _parcial(y, X):
    """Correlação parcial de Spearman entre y e cada coluna de X, controlando as demais."""
    ry = rankdata(y)
    RX = np.column_stack([rankdata(c) for c in X.T])
    out = []
    for j in range(RX.shape[1]):
        outros = np.column_stack([np.ones(len(ry)), np.delete(RX, j, 1)])
        res_y = ry - outros @ np.linalg.lstsq(outros, ry, rcond=None)[0]
        res_x = RX[:, j] - outros @ np.linalg.lstsq(outros, RX[:, j], rcond=None)[0]
        out.append(np.corrcoef(res_y, res_x)[0, 1])
    return out


def rsa_atributos(camadas=("conv2_2", "conv3_3", "conv4_3", "conv5_3", "fc1")):
    """Quanto da geometria das maçãs em cada camada é explicado por cor, forma e textura (parcial)."""
    X = f360.imagens("maçã")
    M = _mascaras(X)
    A = _rdm_atributos(X, M)
    tri = np.triu_indices(len(X), 1)
    Xa = np.column_stack([A[k][tri] for k in ("cor", "forma", "textura")])
    Xt = _t(X)
    linhas = []
    for g, _, _ in GRUPOS + [("96px cinza", 96, True)]:
        for m in _modelos(g):
            mods = m.camadas()
            cap = {}
            hs = [mods[c].register_forward_hook(lambda _m, _i, o, c=c: cap.__setitem__(c, o.detach().flatten(1).float().cpu()))
                  for c in camadas]
            with torch.no_grad():
                m(Xt.to(f360.DEV))
            for h in hs:
                h.remove()
            for c in camadas:
                Z = cap[c].numpy()
                Z = Z - Z.mean(1, keepdims=True)
                Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
                rdm = 1 - Z @ Z.T
                pc = _parcial(rdm[tri], Xa)
                linhas.append({"grupo": g, "cond": m.cond, "semente": m.semente, "camada": c,
                               "cor": pc[0], "forma": pc[1], "textura": pc[2]})
    df = pd.DataFrame(linhas)
    _MEM["rsa"] = df
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True, gridspec_kw={"wspace": 0.06})
    x = np.arange(len(camadas))
    for ax, at in zip(axs, ("cor", "forma", "textura")):
        for g, ls, alpha in (("32px", "--", 0.55), ("96px", "-", 1.0)):
            for c in CONDS:
                if not ((df.grupo == g) & (df.cond == c)).any():
                    continue
                d = df[(df.grupo == g) & (df.cond == c)].groupby("camada")[at].mean().loc[list(camadas)]
                ax.plot(x, d.values, ls=ls, color=COR[c], lw=1.6, alpha=alpha, marker=MARCA[c], ms=4,
                        label=f"{c}" if g == "96px" else None)
        if (df.grupo == "96px cinza").any():
            d = df[df.grupo == "96px cinza"].groupby("camada")[at].mean().loc[list(camadas)]
            ax.plot(x, d.values, ls="-", color="#52514e", lw=2.2, marker="*", ms=7, label="tomate, treino em cinza")
        ax.axhline(0, color="#999999", lw=1)
        ax.set_xticks(x, camadas, fontsize=7.5); ax.set_title(f"{at}")
        ax.yaxis.grid(True, color=GRADE); ax.set_axisbelow(True)
    axs[0].set_ylabel("Spearman parcial\n(RDM da camada × RDM do atributo)")
    axs[-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle("O que organiza as 150 maçãs de teste em cada camada (linha cheia = 96 px; tracejada = 32 px; "
                 "média de 5 sementes)", fontsize=9, x=0.07, ha="left", y=1.04)
    _salvar(fig, "rsa_atributos")
    return df.groupby(["camada", "grupo", "cond"], sort=False)[["cor", "forma", "textura"]].mean().round(2).loc[
        ["fc1", "conv4_3"]]


# ======================================================================================
# 6. a representação muda além do ruído de semente? (CKA debiased + permutação: ../cka/cka.py)
# ======================================================================================
def _cka_matriz(grupo, camadas):
    """CKA debiased entre todas as redes do grupo, nas 150 maçãs de teste (camadas × redes × redes)."""
    chave = ("cka", grupo, tuple(camadas))
    if chave in _MEM:
        return _MEM[chave]
    X = _t(f360.imagens("maçã"))
    ms = _modelos(grupo)
    G = [cka.grams(m, X, {c: m.camadas()[c] for c in camadas}, bs=len(X), device=f360.DEV) for m in ms]
    Mx, _ = cka.matriz_cka(G, camadas, debiased=True)
    _MEM[chave] = (Mx, np.array([m.cond for m in ms]))
    return _MEM[chave]


def cka_rivais(camadas=("conv3_3", "conv4_3", "conv5_3", "fc1")):
    """Linhas 'piso X' = CKA médio entre as sementes de X; linhas 'A × B' = Δ (piso − entre) e p (permutação)."""
    linhas = []
    for g, _, _ in GRUPOS:
        Mx, conds = _cka_matriz(g, list(camadas))
        pisos = cka.piso(Mx, camadas, conds)
        comp = cka.comparar_condicoes(Mx, camadas, conds)
        for cam in camadas:
            for c in CONDS:
                linhas.append({"grupo": g, "camada": cam, "par": f"piso {c}", "CKA": pisos.loc[cam, c], "p": np.nan})
            for _, r in comp[comp.camada == cam].iterrows():
                linhas.append({"grupo": g, "camada": cam, "par": r["par"], "CKA": r["Δ"], "p": r["p"]})
    df = pd.DataFrame(linhas)
    _MEM["cka"] = df
    return df


# ======================================================================================
# 7. imagens naturais (Fruit8, fotos da web): o que cada modelo faz com fotos reais
# ======================================================================================
F8 = ["apple - green", "apple - red", "banana", "bitter gourd", "cantaloupe", "carrot", "cherry", "cherry tomatoes",
      "coconut", "cucumber", "durian", "grapefruit", "kiwi fruit", "lemon", "litchi", "longan", "mango", "mangosteen",
      "navel orange", "pear", "pineapple", "pitaya", "pomegranate", "red grape", "strawberry", "sugar mandarin",
      "tomato", "watermelon", "waxberry", "white grape"]
F8_SONDAS = {"maçã vermelha": "apple - red", "maçã verde": "apple - green", "tomate": "tomato",
             "tomate-cereja": "cherry tomatoes", "morango": "strawberry", "pera": "pear", "laranja": "navel orange",
             "cereja": "cherry", "romã": "pomegranate"}


def _fruit8():
    if "f8" not in _MEM:
        df = pd.read_parquet(f360.DADOS / "fruit8_train.parquet")
        out = {}
        for k, nome in F8_SONDAS.items():
            idx = np.flatnonzero(df.label.values == F8.index(nome))
            ims = []
            for i in idx:
                im = Image.open(io.BytesIO(df.image.iloc[i]["bytes"])).convert("RGB")
                w, h = im.size; s = min(w, h)
                im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((100, 100), Image.LANCZOS)
                ims.append(np.array(im))
            out[k] = np.stack(ims)
        _MEM["f8"] = out
    return _MEM["f8"]


def fotos_naturais():
    D = _fruit8()
    linhas = []
    for g, _, _ in GRUPOS + [("96px cinza", 96, True)]:
        for m in _modelos(g):
            for k, X in D.items():
                pred = f360.probs(m, _t(X)).argmax(1)
                lin = {"grupo": g, "cond": m.cond, "semente": m.semente, "foto": k}
                for j, c in enumerate(m.classes):
                    lin[c] = float((pred == j).mean())
                linhas.append(lin)
    df = pd.DataFrame(linhas)
    _MEM["f8res"] = df
    return df


def tabela_fotos(alvo="maçã"):
    df = _MEM["f8res"]
    return (100 * df.groupby(["foto", "grupo", "cond"], sort=False)[alvo].mean().unstack([1, 2])).round(0).loc[list(F8_SONDAS)]


# ======================================================================================
# 8. feature visualization em 96 px
# ======================================================================================
_COLOR = torch.tensor([[0.26, 0.09, 0.02], [0.27, 0.00, -0.05], [0.27, -0.09, 0.03]])


def _otimizar(model, objetivo, n, tam, passos=256, lr=0.02, semente=0):
    """O procedimento do cross-run-experiments.ipynb (Fourier + cor descorrelacionada + transformações)."""
    rng = np.random.default_rng(semente)
    cor = (_COLOR / _COLOR.norm(dim=0).max()).to(f360.DEV)
    size = 2 * tam
    g = torch.Generator().manual_seed(semente)
    fy, fx = torch.fft.fftfreq(size)[:, None], torch.fft.rfftfreq(size)[None, :]
    esc = (1.0 / torch.clamp(torch.sqrt(fx ** 2 + fy ** 2), min=1.0 / size) ** 1.5).to(f360.DEV)
    spec = (torch.randn(n, 3, size, size // 2 + 1, 2, generator=g) * 0.01).to(f360.DEV).requires_grad_(True)
    render = lambda: torch.sigmoid(torch.einsum("nchw,dc->ndhw", torch.fft.irfftn(  # noqa: E731
        torch.view_as_complex(spec) * esc, s=(size, size), norm="ortho"), cor))
    opt = torch.optim.Adam([spec], lr=lr)
    pad = max(1, tam // 8)
    for _ in range(passos):
        x = F.pad(render(), (2 * pad,) * 4, mode="reflect")
        sc = float(rng.choice([0.9, 0.95, 1.0, 1.05, 1.1])) / 2
        x = F.interpolate(x, scale_factor=sc, mode="bilinear", align_corners=False, antialias=True)
        dx, dy = rng.integers(-pad // 2, pad // 2 + 1, 2).tolist()
        x = torch.roll(x, (dx, dy), (2, 3))
        perda = -objetivo(model(x)).mean()
        opt.zero_grad(); perda.backward(); opt.step()
    with torch.no_grad():
        return F.interpolate(render(), size=tam, mode="bilinear", align_corners=False, antialias=True).cpu()


def visualizar_classes(sementes=(0, 1)):
    colunas = ["maçã", "laranja", "rival", "outros"]
    linhas = [(g, c, s) for c in CONDS for g in ("32px", "96px") for s in sementes[:1]] if len(sementes) == 1 else \
             [(g, c, s) for c in CONDS for g in ("32px", "96px") for s in sementes]
    fig, axs = plt.subplots(len(linhas), len(colunas), figsize=(1.35 * len(colunas) + 1.4, 1.25 * len(linhas)), squeeze=False)
    for i, (g, c, s) in enumerate(linhas):
        tam = 32 if g == "32px" else 96
        m = f360.carregar(c, tam, s)
        K = len(m.classes)
        ar = torch.arange(K, device=f360.DEV)
        V = _otimizar(m, lambda lg: lg[ar, ar], K, tam)
        for j, col in enumerate(colunas):
            ax = axs[i, j]; ax.set_xticks([]); ax.set_yticks([])
            nome = _rival(c) if col == "rival" else col
            if nome is None:
                ax.axis("off"); continue
            ax.imshow(V[m.classes.index(nome)].permute(1, 2, 0).numpy(), interpolation="bilinear")
            if col == "rival":
                ax.set_title(nome, fontsize=6.5, loc="center", pad=2, color=TINTA2)
            for sp in ax.spines.values():
                sp.set_color(COR[c]); sp.set_linewidth(1.5)
        axs[i, 0].set_ylabel(f"{c}\n{g} · s{s}", fontsize=7)
    for j, col in enumerate(colunas):
        if col != "rival":
            axs[0, j].set_title(col, fontsize=8, loc="center")
    fig.tight_layout(pad=0.3)
    _salvar(fig, "visualizacao_classes")

"""Modelos experimentais no CIFAR-100 · a representação de 'apple' depende das classes treinadas junto?

Segue o PROTOCOLO.md da raiz do repositório. Usa o common.py (VGG16-BN para 32 × 32, nomes das camadas) e os
hiperparâmetros do base.ipynb (SGD com Nesterov, lr 0,05, OneCycle, 200 épocas, lote 128, dropout 0,5, recorte com
margem 4 + espelhamento, AMP). O notebook treino_cifar100.ipynb treina as redes e exporta os pesos para models/.

Desenho (PROTOCOLO.md, seção 1)
- Referência: apple. Rivais escolhidos por papel: Rc = sweet_pepper (cor), Rf = orange (forma),
  Rp = pear (próximo) e Rd = cloud (distante).
- Condições: a 'completa' (apple + os 4 rivais) e uma remoção por rival ('sem_Rc', ...), cada uma com e sem
  'outros' (sufixo '_sem_outros'): 10 condições. O efeito do rival X é sempre completa × sem X, no mesmo mundo.
- 'outros' = "nem A nem B": imagens de 40 classes sorteadas do CIFAR-100 (sempre as mesmas imagens).
- 5 sementes por condição; a divisão treino/validação é fixa (a semente muda inicialização, ordem dos lotes
  e augmentation).
- As análises usam o checkpoint da última época; redes com acurácia da apple abaixo de LIMIAR_EXCLUSAO ficam
  registradas, mas fora das análises (sementes_validas).
- As condições do desenho anterior (laranja fixa + vizinho trocado) estão em runs/legado/.
"""
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

AQUI = Path(__file__).resolve().parent
REPO = AQUI.parent                                   # raiz do repositório (common.py)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from common import CIFAR100_MEAN, CIFAR100_STD, build_model, classes_dirname, conv_layers, set_seed  # noqa: E402

# Caminhos (podem ser trocados por variáveis de ambiente)
DATA_DIR = Path(os.environ.get("CIFAR_DIR", REPO / "data"))       # CIFAR-100 (baixado na primeira vez)
RUNS = Path(os.environ.get("CIFAR_RUNS", AQUI / "runs"))           # pesos, histórico e métricas de cada rede
MODELS = Path(os.environ.get("MODELS_DIR", REPO / "models"))       # pesos exportados (lidos pelo CRAFT e pelo CKA)
USUARIO = "gabriel"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCAS = 200
SEMENTES = [0, 1, 2, 3, 4]
REFERENCIA = "apple"

LIMIAR_EXCLUSAO = 0.7                                # acurácia mínima da apple (última época) para entrar nas análises

# rivais por papel (PROTOCOLO.md, seção 1), na ordem em que entram nas tarefas
RIVAIS = {"Rc": "sweet_pepper", "Rf": "orange", "Rp": "pear", "Rd": "cloud"}
PAPEL = {"Rc": "rival de cor", "Rf": "rival de forma", "Rp": "rival próximo", "Rd": "rival distante"}
NOME_PT = {"apple": "maçã", "orange": "laranja", "pear": "pera", "sweet_pepper": "pimentão", "cloud": "nuvem",
           "mushroom": "cogumelo", "poppy": "papoula", "rose": "rosa", "tulip": "tulipa", "outros": "outros"}
MUNDOS = {"com": "com 'outros'", "sem": "sem 'outros'"}


def _montar_condicoes():
    """completa + uma remoção por rival, com e sem 'outros' (10 condições)."""
    cond, mundo, removido = {}, {}, {}
    for m in MUNDOS:
        suf = "" if m == "com" else "_sem_outros"
        extra = ["outros"] if m == "com" else []
        for papel in [None, *RIVAIS]:
            nome = ("completa" if papel is None else f"sem_{papel}") + suf
            cond[nome] = [REFERENCIA] + [c for p, c in RIVAIS.items() if p != papel] + extra
            mundo[nome], removido[nome] = m, papel
    return cond, mundo, removido


CONDICOES, MUNDO, REMOVIDO = _montar_condicoes()
CONTROLE = {"com": "completa", "sem": "completa_sem_outros"}       # controle de cada mundo


def condicao(papel, mundo):
    """Nome da condição sem o rival `papel` (None = completa) no `mundo` ('com' ou 'sem'), ou None se não existir."""
    return next((c for c in CONDICOES if MUNDO[c] == mundo and REMOVIDO[c] == papel), None)


TITULO = {c: ("completa" if REMOVIDO[c] is None else f"sem {REMOVIDO[c]} ({NOME_PT[RIVAIS[REMOVIDO[c]]]})")
             + ("" if MUNDO[c] == "com" else ", sem 'outros'") for c in CONDICOES}
DESCRICAO = {c: " · ".join(NOME_PT[k] for k in cl) for c, cl in CONDICOES.items()}
# classes que nunca entram em 'outros' (frutas/legumes, o vizinho distante e flores vermelhas parecidas com maçã)
EXCLUIDAS_DE_OUTROS = ["apple", "orange", "pear", "sweet_pepper", "mushroom", "cloud",
                       "poppy", "rose", "tulip", "orchid", "sunflower"]
N_POOL = 40

MEAN = torch.tensor(CIFAR100_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(CIFAR100_STD).view(1, 3, 1, 1)


# ======================================================================================
# dados
# ======================================================================================
_CACHE = {}


def cifar():
    """(Xtr uint8 N×32×32×3, ytr, Xte, yte, nomes das classes)."""
    if "cifar" not in _CACHE:
        tr = datasets.CIFAR100(str(DATA_DIR), train=True, download=True)
        te = datasets.CIFAR100(str(DATA_DIR), train=False, download=True)
        _CACHE["cifar"] = (tr.data, np.array(tr.targets), te.data, np.array(te.targets), list(tr.classes))
    return _CACHE["cifar"]


def pool_outros():
    """As 40 classes de 'outros' (sorteio fixo) e as classes que não aparecem em nenhum treino."""
    *_, nomes = cifar()
    eleg = [c for c in nomes if c not in EXCLUIDAS_DE_OUTROS]
    pool = sorted(np.random.default_rng(2026).choice(eleg, N_POOL, replace=False).tolist())
    fora = [c for c in nomes if c not in pool and c not in ("apple", "orange")]
    return pool, fora


def _indices_outros():
    """500 imagens de treino e 100 de teste do pool (sorteio fixo, iguais em todas as redes)."""
    if "outros" not in _CACHE:
        _, ytr, _, yte, nomes = cifar()
        pool, _ = pool_outros()
        ids = [nomes.index(c) for c in pool]
        rng = np.random.default_rng(7)
        tr = np.sort(rng.choice(np.flatnonzero(np.isin(ytr, ids)), 500, replace=False))
        te = np.sort(rng.choice(np.flatnonzero(np.isin(yte, ids)), 100, replace=False))
        _CACHE["outros"] = (tr, te)
    return _CACHE["outros"]


def _indices_classe(c, treino):
    _, ytr, _, yte, nomes = cifar()
    if c == "outros":
        return _indices_outros()[0 if treino else 1]
    return np.flatnonzero((ytr if treino else yte) == nomes.index(c))


def dados_tarefa(classes):
    """Tensores (em [0, 1]) de treino, validação e teste. A validação são 10% de cada classe, com sorteio fixo
    por classe (a mesma divisão em todas as condições e sementes)."""
    Xtr_all, _, Xte_all, _, nomes = cifar()
    tr, va, te = [], [], []
    for k, c in enumerate(classes):
        idx = _indices_classe(c, True).copy()
        semente = 42 + (nomes.index(c) if c != "outros" else 100)
        np.random.default_rng(semente).shuffle(idx)
        n_val = int(round(len(idx) * 0.1))
        va += [(i, k) for i in idx[:n_val]]
        tr += [(i, k) for i in idx[n_val:]]
        te += [(i, k) for i in _indices_classe(c, False)]
    conv = lambda X, lst: (torch.tensor(X[[i for i, _ in lst]]).permute(0, 3, 1, 2).float() / 255,  # noqa: E731
                           torch.tensor([k for _, k in lst]))
    return conv(Xtr_all, tr), conv(Xtr_all, va), conv(Xte_all, te)


def imagens_teste(classe):
    """Imagens de teste (em [0, 1]) de uma classe do CIFAR-100 ou de 'outros'."""
    _, _, Xte, _, _ = cifar()
    return torch.tensor(Xte[_indices_classe(classe, False)]).permute(0, 3, 1, 2).float() / 255


# ======================================================================================
# treino (o mesmo do base.ipynb, com os dados já na GPU)
# ======================================================================================
def _aumentar(x, g):
    """RandomCrop(32, padding=4) com preenchimento preto + RandomHorizontalFlip, por imagem, na GPU."""
    B = len(x)
    xp = F.pad(x, (4, 4, 4, 4))
    oy = torch.randint(0, 9, (B,), device=x.device, generator=g)
    ox = torch.randint(0, 9, (B,), device=x.device, generator=g)
    ar = torch.arange(32, device=x.device)
    lin, col = (oy[:, None] + ar), (ox[:, None] + ar)
    x = xp[torch.arange(B, device=x.device)[:, None, None, None], torch.arange(3, device=x.device)[None, :, None, None],
           lin[:, None, :, None], col[:, None, None, :]]
    vira = torch.rand(B, device=x.device, generator=g) < 0.5
    return torch.where(vira[:, None, None, None], x.flip(3), x)


def _avaliar(model, X, y, mean, std, K):
    model.eval()
    acertos = torch.zeros(K)
    total = torch.zeros(K)
    with torch.no_grad(), torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
        for i in range(0, len(X), 500):
            p = model((X[i:i + 500] - mean) / std).argmax(1).cpu()
            yy = y[i:i + 500].cpu()
            for k in range(K):
                m = yy == k
                total[k] += m.sum()
                acertos[k] += (p[m] == k).sum()
    return (acertos / total.clamp(min=1)).tolist(), float(acertos.sum() / total.sum())


def run_dir(cond, semente):
    return RUNS / cond / f"semente{semente}"


def treinar(cond, semente, epocas=EPOCAS, refazer=False, verbose=True):
    rd = run_dir(cond, semente)
    if (rd / "model_final.pt").is_file() and not refazer:
        return rd
    classes = CONDICOES[cond]
    K = len(classes)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = dados_tarefa(classes)
    Xtr, ytr, Xva, yva, Xte, yte = (t.to(DEV) for t in (Xtr, ytr, Xva, yva, Xte, yte))
    mean, std = MEAN.to(DEV), STD.to(DEV)
    set_seed(semente)
    if DEV.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = build_model("cifar", K, 0.5).to(DEV)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.05, epochs=epocas, steps_per_epoch=1, pct_start=0.15)
    usa_amp = DEV.type == "cuda"
    scaler = torch.amp.GradScaler(DEV.type, enabled=usa_amp)
    g = torch.Generator(device=DEV).manual_seed(semente)
    rd.mkdir(parents=True, exist_ok=True)
    cfg = dict(condicao=cond, classes=classes, seed=semente, epochs=epocas, lr=0.05, momentum=0.9,
               weight_decay=5e-4, batch_size=128, dropout=0.5, augment=True, val_frac=0.1, model_variant="cifar",
               img_size=32, pool_outros=pool_outros()[0])
    hist = {"train_loss": [], "train_acc": [], "val_acc": []}
    melhor, t0 = -1.0, time.time()
    N = len(Xtr)
    for ep in range(1, epocas + 1):
        model.train()
        perm = torch.randperm(N, device=DEV, generator=g)
        soma, acertos = 0.0, 0
        for i in range(0, N, 128):
            idx = perm[i:i + 128]
            x = (_aumentar(Xtr[idx], g) - mean) / std
            y = ytr[idx]
            with torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=usa_amp):
                lg = model(x)
                loss = crit(lg, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            soma += loss.item() * len(y)
            acertos += (lg.argmax(1) == y).sum().item()
        sched.step()
        _, va_acc = _avaliar(model, Xva, yva, mean, std, K)
        hist["train_loss"].append(soma / N); hist["train_acc"].append(acertos / N); hist["val_acc"].append(va_acc)
        if va_acc > melhor:
            melhor = va_acc
            torch.save({"model_state": model.state_dict(), "cfg": cfg, "class_names": classes, "epoch": ep,
                        "val_acc": va_acc}, rd / "model.pt")
        if verbose and (ep == 1 or ep % 50 == 0):
            print(f"  {cond}/s{semente} ep {ep:>3} | treino {soma / N:.3f}/{acertos / N:.3f} | val {va_acc:.3f} | "
                  f"{time.time() - t0:.0f}s", flush=True)
    torch.save({"model_state": model.state_dict(), "cfg": cfg, "class_names": classes, "epoch": epocas,
                "val_acc": va_acc}, rd / "model_final.pt")
    met = {}
    for nome, arq in (("final", "model_final.pt"), ("melhor_val", "model.pt")):
        ck = torch.load(rd / arq, map_location=DEV)
        model.load_state_dict(ck["model_state"])
        pc, acc = _avaliar(model, Xte, yte, mean, std, K)
        met[nome] = {"test_acc": acc, "per_class": dict(zip(classes, pc)), "epoch": ck["epoch"], "val_acc": ck["val_acc"]}
    met["tempo_s"] = round(time.time() - t0, 1)
    json.dump(cfg, open(rd / "config.json", "w"), indent=1, ensure_ascii=False)
    json.dump(hist, open(rd / "history.json", "w"))
    json.dump(met, open(rd / "test_metrics.json", "w"), indent=1)
    if verbose:
        print(f"  {cond}/s{semente}: teste final {met['final']['test_acc']:.3f} · melhor val ép. "
              f"{met['melhor_val']['epoch']} ({met['melhor_val']['test_acc']:.3f}) · {met['tempo_s']:.0f}s", flush=True)
    return rd


def treinar_todos(condicoes=None, sementes=None, refazer=False):
    """Treina todas as combinações condição × semente (pula as que já têm model_final.pt)."""
    for cond in condicoes or CONDICOES:
        for s in sementes or SEMENTES:
            treinar(cond, s, refazer=refazer)


def nome_models(cond, semente, usuario=USUARIO):
    """Nome no padrão de models/: <usuario>_<teste>_<classes>.pt, com teste = semente<N>."""
    return f"{usuario}_semente{semente}_{classes_dirname(CONDICOES[cond])}.pt"


def exportar_models(condicoes=None, sementes=None, qual="final", destino=None, usuario=USUARIO):
    """Copia os pesos para models/ no formato do cross-run-experiments (cfg com model_variant/img_size/usuario/teste,
    selected, class_names, epoch, val_acc, model_state), que o conceitos/craft_pytorch.ipynb e o cka/cka.py leem.

    qual='final' exporta a última época (a usada nas análises); qual='melhor_val', o checkpoint da melhor validação.
    Em 'selected', a classe 'outros' (que junta 40 classes do CIFAR-100) aparece como -1."""
    destino = Path(destino or MODELS)
    destino.mkdir(parents=True, exist_ok=True)
    *_, nomes = cifar()
    saida = []
    for cond in condicoes or CONDICOES:
        for s in sementes or SEMENTES:
            rd = run_dir(cond, s)
            arq = rd / ("model_final.pt" if qual == "final" else "model.pt")
            if not arq.is_file():
                continue
            ck = torch.load(arq, map_location="cpu")
            cfg = dict(ck["cfg"], usuario=usuario, teste=f"semente{s}", checkpoint=qual)
            sel = [nomes.index(c) if c != "outros" else -1 for c in ck["class_names"]]
            dst = destino / nome_models(cond, s, usuario)
            torch.save({"model_state": ck["model_state"], "cfg": cfg, "selected": sel, "class_names": ck["class_names"],
                        "epoch": ck["epoch"], "val_acc": ck["val_acc"]}, dst)
            saida.append(dst)
    return saida


# ======================================================================================
# modelos carregados
# ======================================================================================
class Modelo(nn.Module):
    """Rede treinada com a normalização embutida (recebe imagens em [0, 1])."""

    def __init__(self, net, classes, cond, semente):
        super().__init__()
        self.net, self.classes, self.cond, self.semente = net, list(classes), cond, semente
        self.nome = f"{cond}/s{semente}"
        self.register_buffer("mean", MEAN.clone())
        self.register_buffer("std", STD.clone())
        for m in self.net.modules():
            if isinstance(m, nn.ReLU):
                m.inplace = False
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.eval()

    def forward(self, x):
        return self.net((x - self.mean) / self.std)

    def camadas(self):
        d = {k: v[2] for k, v in conv_layers(self.net).items()}
        d["fc1"] = self.net.classifier[2]
        return d


def carregar(cond, semente, qual="final"):
    chave = (cond, semente, qual)
    if chave not in _CACHE:
        arq = "model_final.pt" if qual == "final" else "model.pt"
        ck = torch.load(run_dir(cond, semente) / arq, map_location=DEV)
        net = build_model("cifar", len(ck["class_names"]), 0.5)
        net.load_state_dict(ck["model_state"])
        _CACHE[chave] = Modelo(net, ck["class_names"], cond, semente).to(DEV)
    return _CACHE[chave]


def aleatoria(semente, K=4):
    chave = ("aleatoria", semente)
    if chave not in _CACHE:
        set_seed(1000 + semente)
        _CACHE[chave] = Modelo(build_model("cifar", K, 0.5), ["?"] * K, "aleatoria", semente).to(DEV)
    return _CACHE[chave]


def acuracia_referencia(cond, semente):
    """Acurácia de teste da referência na última época (None se a rede não foi treinada)."""
    arq = run_dir(cond, semente) / "test_metrics.json"
    if not arq.is_file():
        return None
    return json.loads(arq.read_text(encoding="utf-8"))["final"]["per_class"][REFERENCIA]


def sementes_validas(cond):
    """Sementes treinadas cuja acurácia da referência é ≥ LIMIAR_EXCLUSAO (PROTOCOLO.md, 4.1)."""
    return [s for s in SEMENTES if (run_dir(cond, s) / "model_final.pt").is_file()
            and (acuracia_referencia(cond, s) or 0) >= LIMIAR_EXCLUSAO]


def excluidas():
    """Redes treinadas que ficam fora das análises pelo critério de exclusão."""
    return [(c, s) for c in CONDICOES for s in SEMENTES
            if (run_dir(c, s) / "model_final.pt").is_file() and s not in sementes_validas(c)]


def todos(condicoes=None):
    return [carregar(c, s) for c in (condicoes or CONDICOES) for s in sementes_validas(c)]


CAMADAS = [f"conv{b}_{i}" for b, n in ((1, 2), (2, 2), (3, 3), (4, 3), (5, 3)) for i in range(1, n + 1)] + ["fc1"]


def ativacoes(model, X, camadas=None, lote=250):
    """{camada: tensor N × D (achatado), na GPU}."""
    camadas = camadas or CAMADAS
    mods = model.camadas()
    saida = {c: [] for c in camadas}
    ganchos = [mods[c].register_forward_hook(lambda _m, _i, o, c=c: saida[c].append(o.detach().flatten(1).float()))
               for c in camadas]
    try:
        with torch.no_grad():
            for i in range(0, len(X), lote):
                model(X[i:i + lote].to(DEV))
    finally:
        for g in ganchos:
            g.remove()
    return {c: torch.cat(v) for c, v in saida.items()}


def probs(model, X, lote=500):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), lote):
            out.append(torch.softmax(model(X[i:i + lote].to(DEV)), 1).cpu())
    return torch.cat(out).numpy()


def logits(model, X, lote=500):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), lote):
            out.append(model(X[i:i + lote].to(DEV)).cpu())
    return torch.cat(out).numpy()

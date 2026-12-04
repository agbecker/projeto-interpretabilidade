"""Modelos experimentais no CIFAR-100 · a representação de 'apple' depende das classes treinadas junto?

Segue o PROTOCOLO.md da raiz do repositório. Usa o common.py (VGG16-BN para 32 × 32, nomes das camadas) e os
hiperparâmetros do base.ipynb (SGD com Nesterov, lr 0,05, OneCycle, lote 128, dropout 0,5, recorte com margem 4 +
espelhamento, AMP). O notebook treino_cifar100.ipynb treina as redes e exporta os pesos para models/.

Desenho por adição (PROTOCOLO.md, seção 1)
- base = apple + bus (âncora neutra) + outros; nulo = base + keyboard (efeito de "mais uma classe").
- 8 rivais, em ranking de semelhança definido a priori (RIVAIS, do mais ao menos parecido); cada um é somado
  sozinho à base ('com_<rival>'). O efeito de X é base × com_X, descontado o do nulo.
- Fator 'outros' só nos extremos do ranking: 'com_<rival>_sem_outros' = apple + bus + rival.
- 'outros' = "nem A nem B": imagens de 40 classes sorteadas do CIFAR-100 (sempre as mesmas imagens), sem a
  referência, as âncoras, os rivais e as sondas.
- Mesmo número de passos de otimização em todas as condições (PASSOS): as tarefas de 3 classes treinam por mais
  épocas (epocas_da).
- 5 sementes por condição; a divisão treino/validação é fixa (a semente muda inicialização, ordem dos lotes
  e augmentation).
- As análises usam o checkpoint da última época; redes com acurácia da apple abaixo de LIMIAR_EXCLUSAO ficam
  registradas, mas fora das análises (sementes_validas).
- As redes dos desenhos anteriores (laranja fixa + vizinho trocado) estão em runs/legado/.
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
MODELS = Path(os.environ.get("MODELS_DIR", REPO / "models" / "cifar100"))       # pesos exportados (lidos pelo CRAFT e pelo CKA)
USUARIO = "gabriel"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCAS = 200                                         # épocas da tarefa de 4 classes (define PASSOS)
LOTE = 128
SEMENTES = [0, 1, 2, 3, 4]
REFERENCIA = "apple"

LIMIAR_EXCLUSAO = 0.7                                # acurácia mínima da apple (última época) para entrar nas análises

# desenho por adição (PROTOCOLO.md, seção 1.3)
ANCORA = "bus"                                       # âncora neutra: está na base, só para a tarefa não ser binária
ANCORA_NULO = "keyboard"                             # segunda âncora: o controle nulo ("mais uma classe")
RIVAIS = ["pear", "sweet_pepper", "orange", "mushroom", "bowl", "lobster", "clock", "cloud"]   # ranking a priori
RANKING = {r: k + 1 for k, r in enumerate(RIVAIS)}  # 1 = mais parecido com a maçã
EXTREMOS = [RIVAIS[0], RIVAIS[-1]]                   # treinados também sem 'outros' (PROTOCOLO.md, 1.4)
NOME_PT = {"apple": "maçã", "bus": "ônibus", "keyboard": "teclado", "pear": "pera", "sweet_pepper": "pimentão",
           "orange": "laranja", "mushroom": "cogumelo", "bowl": "tigela", "lobster": "lagosta", "clock": "relógio",
           "cloud": "nuvem", "poppy": "papoula", "rose": "rosa", "tulip": "tulipa", "outros": "outros"}
MUNDOS = {"com": "com 'outros'", "sem": "sem 'outros'"}


def _montar_condicoes():
    """base, nulo, base + cada rival e os extremos sem 'outros' (12 condições)."""
    cond, tipo, rival, mundo = {}, {}, {}, {}

    def nova(nome, classes, t, r, m):
        cond[nome], tipo[nome], rival[nome], mundo[nome] = classes, t, r, m

    nova("base", [REFERENCIA, ANCORA, "outros"], "base", None, "com")
    nova("nulo", [REFERENCIA, ANCORA, ANCORA_NULO, "outros"], "nulo", None, "com")
    for r in RIVAIS:
        nova(f"com_{r}", [REFERENCIA, ANCORA, r, "outros"], "rival", r, "com")
    for r in EXTREMOS:
        nova(f"com_{r}_sem_outros", [REFERENCIA, ANCORA, r], "rival", r, "sem")
    return cond, tipo, rival, mundo


CONDICOES, TIPO, RIVAL, MUNDO = _montar_condicoes()
# cada condição sem 'outros' e a sua versão com 'outros' (efeito de 'outros' dado o rival)
PAR_OUTROS = {c: f"com_{RIVAL[c]}" for c in CONDICOES if MUNDO[c] == "sem"}


def _titulo(c):
    if TIPO[c] == "base":
        return "base"
    if TIPO[c] == "nulo":
        return f"nulo (+ {NOME_PT[ANCORA_NULO]})"
    t = f"+ {NOME_PT[RIVAL[c]]} ({RANKING[RIVAL[c]]})"
    return t + (", sem 'outros'" if MUNDO[c] == "sem" else "")


TITULO = {c: _titulo(c) for c in CONDICOES}
DESCRICAO = {c: " · ".join(NOME_PT[k] for k in cl) for c, cl in CONDICOES.items()}
# classes que nunca entram em 'outros': referência, âncoras, rivais, sondas (flores vermelhas) e outras frutas
EXCLUIDAS_DE_OUTROS = [REFERENCIA, ANCORA, ANCORA_NULO, *RIVAIS, "poppy", "rose", "tulip", "orchid", "sunflower"]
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
    treinadas = {REFERENCIA, ANCORA, ANCORA_NULO, *RIVAIS}
    fora = [c for c in nomes if c not in pool and c not in treinadas]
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


def _lotes_por_epoca(n_classes):
    """Lotes por época: 500 imagens de treino por classe (incluindo 'outros'), 10% para validação."""
    return -(-n_classes * 450 // LOTE)


PASSOS = EPOCAS * _lotes_por_epoca(4)                # passos de otimização de toda rede (3000)


def epocas_da(cond):
    """Épocas para a condição treinar PASSOS passos (200 para 4 classes, ~273 para 3)."""
    return round(PASSOS / _lotes_por_epoca(len(CONDICOES[cond])))


def run_dir(cond, semente):
    return RUNS / cond / f"semente{semente}"


def treinar(cond, semente, epocas=None, refazer=False, verbose=True, log_cada=25):
    """Treina uma rede da condição. epocas=None usa epocas_da(cond), para todas terem o mesmo número de passos."""
    epocas = epocas or epocas_da(cond)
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
               img_size=32, passos=epocas * -(-len(Xtr) // LOTE), pool_outros=pool_outros()[0])
    hist = {"train_loss": [], "train_acc": [], "val_acc": []}
    melhor, t0 = -1.0, time.time()
    N = len(Xtr)
    for ep in range(1, epocas + 1):
        model.train()
        perm = torch.randperm(N, device=DEV, generator=g)
        soma, acertos = 0.0, 0
        for i in range(0, N, LOTE):
            idx = perm[i:i + LOTE]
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
        if verbose and (ep == 1 or ep % log_cada == 0 or ep == epocas):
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


def treinar_todos(condicoes=None, sementes=None, refazer=False, log_cada=25):
    """Treina todas as combinações condição × semente (pula as que já têm model_final.pt), mostrando o progresso:
    qual rede, com quais classes, a acurácia de teste por classe ao final e o tempo restante estimado."""
    fila = [(c, s) for c in (condicoes or CONDICOES) for s in (sementes or SEMENTES)]
    faltam = [(c, s) for c, s in fila if refazer or not (run_dir(c, s) / "model_final.pt").is_file()]
    print(f"dispositivo: {DEV} | runs em: {RUNS}")
    print(f"{len(fila) - len(faltam)} de {len(fila)} redes já treinadas; faltam {len(faltam)}", flush=True)
    tempos = []
    for i, (c, s) in enumerate(faltam, 1):
        print("=" * 100)
        print(f"[{i}/{len(faltam)}] {c} ({TITULO[c]}) · semente {s} · {epocas_da(c)} épocas · "
              f"classes: {' · '.join(CONDICOES[c])}", flush=True)
        t = time.time()
        treinar(c, s, refazer=refazer, log_cada=log_cada)
        tempos.append(time.time() - t)
        m = json.loads((run_dir(c, s) / "test_metrics.json").read_text(encoding="utf-8"))["final"]
        aviso = "  ⚠ abaixo do limiar de exclusão" if m["per_class"][REFERENCIA] < LIMIAR_EXCLUSAO else ""
        resta = (len(faltam) - i) * sum(tempos) / len(tempos)
        print("    teste " + " · ".join(f"{k} {v:.2f}" for k, v in m["per_class"].items()) + aviso)
        print(f"    {tempos[-1] / 60:.1f} min nesta rede · ~{resta / 60:.0f} min para as {len(faltam) - i} restantes",
              flush=True)
    if faltam:
        print("\nredes excluídas pelo limiar:", excluidas() or "nenhuma")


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

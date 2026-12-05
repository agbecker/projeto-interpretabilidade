"""Experimento das frutas em resolução maior (Fruits-360) · como a representação de 'maçã' muda com o rival.

Mesma ideia do experimento das frutas no CIFAR-100 (maçã + laranja + rival + "outros"), com o Fruits-360 (Muresan & Oltean, 2018; imagens 100 × 100, fundo branco):
- 'maçã' reúne as 8 variedades do dataset (vermelhas, verdes, amarelas e bicolores); a laranja é fixa;
- 'outros' = "nem A nem B", com imagens de ~40 classes neutras (sem frutas vermelhas, cítricos ou rivais);
- o rival da maçã é TROCADO (tomate, morango, pimentão vermelho, pera, couve-flor) ou removido;
- as mesmas condições são treinadas em 32 × 32 e em 96 × 96 (mesmas imagens, reduzidas), 5 sementes cada;
- controle: a condição 'tomate' treinada só com imagens em tons de cinza.
Treino idêntico ao base.ipynb (VGG16-BN do common.py, SGD Nesterov lr 0,05, OneCycle, 200 épocas, lote 128,
dropout 0,5, recorte com margem tam/8 + espelhamento, AMP), com os dados na GPU.
"""
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

AQUI = Path(__file__).resolve().parent
REPO = AQUI.parent                                   # raiz do repositório (common.py)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from common import CIFAR100_MEAN, CIFAR100_STD, build_model, conv_layers, set_seed  # noqa: E402

# Caminhos (podem ser trocados por variáveis de ambiente). Os dados vêm de baixar_dados.py.
DADOS = Path(os.environ.get("F360_DADOS", AQUI / "dados"))         # parquets do Fruits-360 e do Fruit8
CACHE = Path(os.environ.get("F360_CACHE", DADOS / "cache"))       # imagens por classe já amostradas (.npz)
RUNS = Path(os.environ.get("F360_RUNS", AQUI / "runs"))           # pesos e métricas das 65 redes
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCAS = 200
SEMENTES = [0, 1, 2, 3, 4]
RESOLUCOES = [32, 96]
N_TREINO, N_VAL, N_TESTE = 450, 50, 150

# classes do experimento → variedades do Fruits-360
GRUPOS = {
    "maçã": ["Apple Braeburn", "Apple Crimson Snow", "Apple Golden", "Apple Granny Smith", "Apple Pink Lady",
             "Apple Red", "Apple Red Delicious", "Apple Red Yellow"],
    "laranja": ["Orange"],
    "tomate": ["Tomato", "Tomato Heart", "Tomato Maroon", "Tomato Cherry Red"],
    "morango": ["Strawberry"],
    "pimentão vermelho": ["Pepper Red"],
    "pera": ["Pear", "Pear Abate", "Pear Forelle", "Pear Kaiser", "Pear Monster", "Pear Red", "Pear Stone",
             "Pear Williams"],
    "couve-flor": ["Cauliflower"],
}
# classes que nunca entram em nenhum treino (sondas de especificidade)
SONDAS_FORA = {
    "cereja": ["Cherry", "Cherry Wax Red"], "romã": ["Pomegranate"], "nectarina": ["Nectarine"],
    "pêssego": ["Peach"], "ameixa": ["Plum"], "tamarilho": ["Tamarillo"], "batata vermelha": ["Potato Red"],
    "cebola roxa": ["Onion Red"], "pimentão verde": ["Pepper Green"], "pimentão amarelo": ["Pepper Yellow"],
    "limão": ["Lemon"], "caqui": ["Kaki"], "manga vermelha": ["Mango Red"], "rambutã": ["Rambutan"],
}
# classes 'neutras' que formam 'outros'
POOL_OUTROS = [
    "Avocado", "Banana", "Blueberry", "Cactus fruit", "Cantaloupe", "Carambula", "Chestnut", "Cocos", "Corn",
    "Cucumber Ripe", "Dates", "Eggplant", "Fig", "Ginger Root", "Granadilla", "Grape Blue", "Grape White",
    "Guava", "Hazelnut", "Huckleberry", "Kiwi", "Kohlrabi", "Limes", "Mangostan", "Maracuja",
    "Melon Piel de Sapo", "Mulberry", "Nut Forest", "Nut Pecan", "Onion White", "Papaya", "Passion Fruit",
    "Pepino", "Physalis", "Pineapple", "Potato White", "Potato Sweet", "Quince", "Salak", "Walnut", "Watermelon",
]
CONDICOES = {
    "tomate":            ["maçã", "laranja", "tomate", "outros"],
    "morango":           ["maçã", "laranja", "morango", "outros"],
    "pimentão vermelho": ["maçã", "laranja", "pimentão vermelho", "outros"],
    "pera":              ["maçã", "laranja", "pera", "outros"],
    "couve-flor":        ["maçã", "laranja", "couve-flor", "outros"],
    "sem rival":         ["maçã", "laranja", "outros"],
}
CHAVE = {"tomate": "tomate", "morango": "morango", "pimentão vermelho": "pimentao", "pera": "pera",
         "couve-flor": "couveflor", "sem rival": "semrival"}
MEAN = torch.tensor(CIFAR100_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(CIFAR100_STD).view(1, 3, 1, 1)
_MEM = {}


# ======================================================================================
# dados
# ======================================================================================
def _parquet(split):
    arq = DADOS / f"fruits360_{split}.parquet"
    if not arq.is_file():
        raise FileNotFoundError(f"{arq} não existe: rode `python baixar_dados.py` (ou defina F360_DADOS)")
    if split not in _MEM:
        _MEM[split] = pd.read_parquet(arq)
    return _MEM[split]


def nomes_classes():
    """Nomes das 113 classes do Fruits-360, na ordem dos rótulos dos parquets."""
    return json.load(open(AQUI / "dados" / "classes_fruits360.json", encoding="utf-8"))


def mascara(img):
    """Máscara do objeto (o fundo do Fruits-360 é branco): pixels não-brancos, buracos preenchidos, maior componente."""
    a = img.astype(np.int16)
    fundo = (a.min(2) > 225) & ((a.max(2) - a.min(2)) < 30)
    obj = ndimage.binary_opening(~fundo, iterations=1)
    lab, n = ndimage.label(obj)
    if n == 0:
        return obj
    maior = np.argmax(ndimage.sum(obj, lab, range(1, n + 1))) + 1
    return ndimage.binary_fill_holes(lab == maior)


def _amostrar(variedades, n, split, semente):
    """n imagens equilibradas entre as variedades (100 × 100, uint8) e a variedade de cada uma."""
    df = _parquet(split)
    nomes = nomes_classes()
    rng = np.random.default_rng(semente)
    por = [np.flatnonzero(df.label.values == nomes.index(v)) for v in variedades]
    cotas = np.full(len(variedades), n // len(variedades))
    cotas[: n - cotas.sum()] += 1
    idx, var = [], []
    for v, p, q in zip(variedades, por, cotas):
        esc = rng.choice(p, min(q, len(p)), replace=False)
        idx += esc.tolist(); var += [v] * len(esc)
    if len(idx) < n:                                     # completa com o que sobrar (se houver)
        resto = np.setdiff1d(np.concatenate(por), idx)
        extra = rng.choice(resto, min(n - len(idx), len(resto)), replace=False)
        idx += extra.tolist(); var += [nomes[df.label.values[i]] for i in extra]
    if len(idx) < n:
        print(f"  aviso: {variedades} têm só {len(idx)} imagens em '{split}' (pedidas {n})")
    imgs = np.stack([np.array(Image.open(io.BytesIO(df.image.iloc[i]["bytes"])).convert("RGB")) for i in idx])
    return imgs, np.array(var)


def _classe_dados(classe):
    """Imagens de treino (N_TREINO + N_VAL) e de teste (N_TESTE) de uma classe, com cache em disco."""
    CACHE.mkdir(parents=True, exist_ok=True)
    arq = CACHE / f"{classe.replace(' ', '_')}.npz"
    if not arq.is_file():
        if classe == "outros":
            vars_ = POOL_OUTROS
        elif classe in GRUPOS:
            vars_ = GRUPOS[classe]
        else:
            vars_ = SONDAS_FORA[classe]
        semente = sum(map(ord, classe))
        tr, vtr = _amostrar(vars_, N_TREINO + N_VAL, "train", semente)
        te, vte = _amostrar(vars_, N_TESTE, "test", semente + 1)
        np.savez_compressed(arq, tr=tr, vtr=vtr, te=te, vte=vte)
    d = np.load(arq)
    return d["tr"], d["vtr"], d["te"], d["vte"]


def reduzir(imgs, tam):
    """uint8 N×100×100×3 → tensor N×3×tam×tam em [0, 1] (redução com antialias, como um Resize do torchvision)."""
    x = torch.tensor(imgs).permute(0, 3, 1, 2).float() / 255
    if tam != x.shape[-1]:
        x = F.interpolate(x, size=(tam, tam), mode="bilinear", antialias=True, align_corners=False)
    return x.clamp(0, 1)


def cinza(x):
    g = (x * torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)).sum(1, keepdim=True)
    return g.repeat(1, 3, 1, 1)


def dados_tarefa(classes, tam, em_cinza=False):
    tr, va, te = [], [], []
    for k, c in enumerate(classes):
        a, _, b, _ = _classe_dados(c)
        rng = np.random.default_rng(42 + sum(map(ord, c)))     # divisão fixa por classe
        perm = rng.permutation(len(a))
        va.append((a[perm[:N_VAL]], k)); tr.append((a[perm[N_VAL:]], k)); te.append((b, k))
    f = cinza if em_cinza else (lambda x: x)
    conv = lambda lst: (f(reduzir(np.concatenate([a for a, _ in lst]), tam)),  # noqa: E731
                        torch.cat([torch.full((len(a),), k) for a, k in lst]))
    return conv(tr), conv(va), conv(te)


def imagens(classe, tam=None, split="te", com_variedade=False):
    """Imagens de teste (ou treino) de uma classe; tam=None devolve uint8 100 × 100."""
    a, vtr, b, vte = _classe_dados(classe)
    imgs, var = (b, vte) if split == "te" else (a, vtr)
    x = imgs if tam is None else reduzir(imgs, tam)
    return (x, var) if com_variedade else x


# ======================================================================================
# treino
# ======================================================================================
def _aumentar(x, g):
    """RandomCrop(tam, padding=tam//8) com preenchimento preto + espelhamento horizontal, por imagem."""
    B, _, T, _ = x.shape
    m = T // 8
    xp = F.pad(x, (m, m, m, m))
    oy = torch.randint(0, 2 * m + 1, (B,), device=x.device, generator=g)
    ox = torch.randint(0, 2 * m + 1, (B,), device=x.device, generator=g)
    ar = torch.arange(T, device=x.device)
    lin, col = oy[:, None] + ar, ox[:, None] + ar
    x = xp[torch.arange(B, device=x.device)[:, None, None, None], torch.arange(3, device=x.device)[None, :, None, None],
           lin[:, None, :, None], col[:, None, None, :]]
    vira = torch.rand(B, device=x.device, generator=g) < 0.5
    return torch.where(vira[:, None, None, None], x.flip(3), x)


def _avaliar(model, X, y, K, mean, std):
    model.eval()
    pred = []
    with torch.no_grad(), torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
        for i in range(0, len(X), 250):
            pred.append(model((X[i:i + 250] - mean) / std).argmax(1))
    pred = torch.cat(pred)
    pc = [float((pred[y == k] == k).float().mean()) for k in range(K)]
    return pc, float((pred == y).float().mean())


def run_dir(cond, tam, semente, em_cinza=False):
    return RUNS / f"{tam}px{'_cinza' if em_cinza else ''}" / CHAVE[cond] / f"semente{semente}"


def treinar(cond, tam, semente, em_cinza=False, epocas=EPOCAS, refazer=False, verbose=True):
    rd = run_dir(cond, tam, semente, em_cinza)
    if (rd / "model_final.pt").is_file() and not refazer:
        return rd
    classes = CONDICOES[cond]
    K = len(classes)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (tuple(t.to(DEV) for t in par) for par in dados_tarefa(classes, tam, em_cinza))
    mean, std = MEAN.to(DEV), STD.to(DEV)
    set_seed(semente)
    torch.backends.cudnn.benchmark = True
    model = build_model("cifar", K, 0.5).to(DEV)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.05, epochs=epocas, steps_per_epoch=1, pct_start=0.15)
    amp = DEV.type == "cuda"
    scaler = torch.amp.GradScaler(DEV.type, enabled=amp)
    g = torch.Generator(device=DEV).manual_seed(semente)
    rd.mkdir(parents=True, exist_ok=True)
    cfg = dict(condicao=cond, classes=classes, tam=tam, cinza=em_cinza, seed=semente, epochs=epocas, lr=0.05,
               momentum=0.9, weight_decay=5e-4, batch_size=128, dropout=0.5, augment=True)
    hist = {"train_loss": [], "train_acc": [], "val_acc": []}
    melhor, t0, N = -1.0, time.time(), len(Xtr)
    for ep in range(1, epocas + 1):
        model.train()
        perm = torch.randperm(N, device=DEV, generator=g)
        soma, acertos = 0.0, 0
        for i in range(0, N, 128):
            idx = perm[i:i + 128]
            x, y = (_aumentar(Xtr[idx], g) - mean) / std, ytr[idx]
            with torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=amp):
                lg = model(x)
                loss = crit(lg, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            soma += loss.item() * len(y); acertos += (lg.argmax(1) == y).sum().item()
        sched.step()
        _, va = _avaliar(model, Xva, yva, K, mean, std)
        hist["train_loss"].append(soma / N); hist["train_acc"].append(acertos / N); hist["val_acc"].append(va)
        if va > melhor:
            melhor = va
            torch.save({"model_state": model.state_dict(), "cfg": cfg, "class_names": classes, "epoch": ep,
                        "val_acc": va}, rd / "model.pt")
    torch.save({"model_state": model.state_dict(), "cfg": cfg, "class_names": classes, "epoch": epocas,
                "val_acc": va}, rd / "model_final.pt")
    pc, acc = _avaliar(model, Xte, yte, K, mean, std)
    met = {"final": {"test_acc": acc, "per_class": dict(zip(classes, pc))}, "tempo_s": round(time.time() - t0, 1)}
    json.dump(cfg, open(rd / "config.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(hist, open(rd / "history.json", "w"))
    json.dump(met, open(rd / "test_metrics.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    if verbose:
        print(f"  {tam}px{' cinza' if em_cinza else ''} {cond}/s{semente}: teste {acc:.3f} · {met['tempo_s']:.0f}s", flush=True)
    return rd


def plano():
    """Todas as redes do experimento: 6 condições × 2 resoluções × 5 sementes + controle em tons de cinza."""
    p = [(c, 32, s, False) for s in SEMENTES for c in CONDICOES]
    p += [(c, 96, s, False) for s in SEMENTES for c in CONDICOES]
    p += [("tomate", 96, s, True) for s in SEMENTES]
    return p


def treinar_todos(refazer=False):
    for cond, tam, s, cz in plano():
        treinar(cond, tam, s, cz, refazer=refazer)


# ======================================================================================
# modelos
# ======================================================================================
class Modelo(nn.Module):
    def __init__(self, net, classes, cond, tam, semente, em_cinza):
        super().__init__()
        self.net, self.classes, self.cond, self.tam, self.semente, self.em_cinza = net, list(classes), cond, tam, semente, em_cinza
        self.grupo = f"{tam}px{' cinza' if em_cinza else ''}"
        self.nome = f"{self.grupo}/{cond}/s{semente}"
        self.register_buffer("mean", MEAN.clone()); self.register_buffer("std", STD.clone())
        for m in self.net.modules():
            if isinstance(m, nn.ReLU):
                m.inplace = False
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.eval()

    def forward(self, x):
        if x.shape[-1] != self.tam:
            x = F.interpolate(x, size=(self.tam, self.tam), mode="bilinear", antialias=True, align_corners=False)
        if self.em_cinza:
            x = cinza(x)
        return self.net((x - self.mean) / self.std)

    def camadas(self):
        d = {k: v[2] for k, v in conv_layers(self.net).items()}
        d["fc1"] = self.net.classifier[2]
        return d


def carregar(cond, tam, semente, em_cinza=False):
    chave = (cond, tam, semente, em_cinza)
    if chave not in _MEM:
        ck = torch.load(run_dir(cond, tam, semente, em_cinza) / "model_final.pt", map_location=DEV)
        net = build_model("cifar", len(ck["class_names"]), 0.5)
        net.load_state_dict(ck["model_state"])
        _MEM[chave] = Modelo(net, ck["class_names"], cond, tam, semente, em_cinza).to(DEV)
    return _MEM[chave]


def modelos(tam=96, em_cinza=False, condicoes=None):
    return [carregar(c, tam, s, em_cinza) for c in (condicoes or CONDICOES) for s in SEMENTES
            if (run_dir(c, tam, s, em_cinza) / "model_final.pt").is_file()]


CAMADAS = [f"conv{b}_{i}" for b, n in ((1, 2), (2, 2), (3, 3), (4, 3), (5, 3)) for i in range(1, n + 1)] + ["fc1"]


def probs(model, X, lote=250):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), lote):
            out.append(torch.softmax(model(X[i:i + lote].to(DEV)), 1).cpu())
    return torch.cat(out).numpy()


def logits(model, X, lote=250):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), lote):
            out.append(model(X[i:i + lote].to(DEV)).cpu())
    return torch.cat(out).numpy()

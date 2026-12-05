"""Modelos experimentais no Fruits-360, seguindo o PROTOCOLO.md · a representação de 'maçã' depende das classes
treinadas junto?

Versão do Fruits-360 do cifar100/frutas.py (mesma interface, para que analises.py seja quase igual ao do CIFAR-100).
Os dados vêm de ../f360.py (parquets baixados por ../baixar_dados.py; imagens 100 × 100 com fundo branco).

Desenho por adição (PROTOCOLO.md, seção 1)
- base = maçã + noz (âncora neutra) + outros; nulo = base + abacaxi (efeito de "mais uma classe").
- 8 rivais, em ranking de semelhança definido a priori (RIVAIS, do mais ao menos parecido); cada um é somado
  sozinho à base ('com_<rival>'). O efeito de X é base × com_X, descontado o do nulo.
- Fator 'outros' só nos extremos do ranking: 'com_<rival>_sem_outros' = maçã + noz + rival.
- 'maçã' reúne as 8 variedades do Fruits-360 (vermelhas, verdes, amarelas e bicolores), em partes iguais.
- 'outros' = "nem A nem B": imagens de POOL_OUTROS (30 classes neutras), sempre as mesmas imagens.
- Classes equilibradas: N_TREINO + N_VAL = 450 imagens de treino por classe (limitado pela laranja, que tem 479) e
  N_TESTE = 150 de teste.
- 96 × 96 px. Mesmo número de passos de otimização em todas as condições (PASSOS): as tarefas de 3 classes treinam
  por mais épocas (epocas_da).
- 5 sementes por condição; a divisão treino/validação é fixa (a semente muda inicialização, ordem dos lotes e
  augmentation).
- As análises usam o checkpoint da última época; redes com acurácia da maçã abaixo de LIMIAR_EXCLUSAO ficam
  registradas, mas fora das análises (sementes_validas).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AQUI = Path(__file__).resolve().parent              # fruits360/protocolo
F360_DIR = AQUI.parent                              # fruits360 (f360.py: leitura dos parquets)
REPO = F360_DIR.parent                              # raiz do repositório (common.py)
for p in (str(REPO), str(F360_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
from common import CIFAR100_MEAN, CIFAR100_STD, build_model, classes_dirname, conv_layers, set_seed  # noqa: E402
import f360  # noqa: E402

# Caminhos (podem ser trocados por variáveis de ambiente)
CACHE = Path(os.environ.get("F360P_CACHE", f360.DADOS / "cache_protocolo"))   # imagens por classe (.npz)
RUNS = Path(os.environ.get("F360P_RUNS", AQUI / "runs"))                       # pesos, histórico e métricas
MODELS = Path(os.environ.get("MODELS_DIR", REPO / "models" / "fruits360"))     # pesos exportados (CRAFT e CKA)
USUARIO = "gabriel"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TAM = 96                                             # resolução (PROTOCOLO.md, seção 3)
EPOCAS = 200                                         # épocas da tarefa de 4 classes (define PASSOS)
LOTE = 128
SEMENTES = [0, 1, 2, 3, 4]
N_TREINO, N_VAL, N_TESTE = 405, 45, 150             # por classe (PROTOCOLO.md, seção 2)
REFERENCIA = "maca"

LIMIAR_EXCLUSAO = 0.7                                # acurácia mínima da maçã (última época) para entrar nas análises

# desenho por adição (PROTOCOLO.md, seção 1.3)
ANCORA = "noz"                                       # âncora neutra: está na base, só para a tarefa não ser binária
ANCORA_NULO = "abacaxi"                              # segunda âncora: o controle nulo ("mais uma classe")
RIVAIS = ["pera", "tomate", "pimentao", "laranja", "morango", "batata", "couveflor", "milho"]   # ranking a priori
RANKING = {r: k + 1 for k, r in enumerate(RIVAIS)}  # 1 = mais parecido com a maçã
EXTREMOS = [RIVAIS[0], RIVAIS[-1]]                   # treinados também sem 'outros' (PROTOCOLO.md, 1.4)

# classes do experimento → variedades do Fruits-360
GRUPOS = {
    "maca": ["Apple Braeburn", "Apple Crimson Snow", "Apple Golden", "Apple Granny Smith", "Apple Pink Lady",
             "Apple Red", "Apple Red Delicious", "Apple Red Yellow"],
    "noz": ["Walnut"],
    "abacaxi": ["Pineapple"],
    "pera": ["Pear", "Pear Abate", "Pear Forelle", "Pear Kaiser", "Pear Monster", "Pear Red", "Pear Stone",
             "Pear Williams"],
    "tomate": ["Tomato", "Tomato Heart", "Tomato Maroon", "Tomato Cherry Red"],
    "pimentao": ["Pepper Red"],
    "laranja": ["Orange"],
    "morango": ["Strawberry"],
    "batata": ["Potato Red", "Potato Red Washed"],
    "couveflor": ["Cauliflower"],
    "milho": ["Corn"],
    # sondas parecidas com a maçã (nunca treinadas; PROTOCOLO.md, 4.5)
    "cereja": ["Cherry", "Cherry Wax Red"],
    "roma": ["Pomegranate"],
}
SONDAS_PARECIDAS = ["cereja", "roma"]
# 'outros': classes neutras. Fora: a referência, as âncoras, os rivais e classes do mesmo tipo (outras nozes e
# batatas), o marmelo (Quince, forma de maçã), a lima (Limes, cítrico como a laranja) e o milho (rival 8).
POOL_OUTROS = [
    "Avocado", "Banana", "Blueberry", "Cactus fruit", "Cantaloupe", "Carambula", "Cocos", "Cucumber Ripe", "Dates",
    "Eggplant", "Fig", "Ginger Root", "Granadilla", "Grape Blue", "Grape White", "Guava", "Huckleberry", "Kiwi",
    "Kohlrabi", "Mangostan", "Maracuja", "Melon Piel de Sapo", "Mulberry", "Onion White", "Papaya",
    "Passion Fruit", "Pepino", "Physalis", "Salak", "Watermelon",
]
# classes que não entram em 'outros' nem nas sondas neutras: parecidas com a maçã (vermelhas/redondas ou com forma
# de maçã) ou do mesmo tipo de uma classe treinada (outras variedades de tomate, pimentão, batata, milho, abacaxi;
# outras nozes; outros cítricos, como a laranja)
PARECIDAS_FORA = [
    "Apricot", "Beetroot", "Cherry Rainier", "Cherry Wax Black", "Cherry Wax Yellow", "Kaki", "Lychee", "Mango Red",
    "Nectarine", "Nectarine Flat", "Onion Red", "Onion Red Peeled", "Peach", "Peach Flat", "Pitahaya Red", "Plum",
    "Quince", "Rambutan", "Raspberry", "Redcurrant", "Strawberry Wedge", "Tamarillo", "Banana Red",
    "Tomato Yellow", "Tomato not Ripened", "Pepper Green", "Pepper Orange", "Pepper Yellow", "Potato Sweet",
    "Potato White", "Corn Husk", "Pineapple Mini", "Hazelnut", "Chestnut", "Nut Forest", "Nut Pecan",
    "Limes", "Lemon", "Lemon Meyer", "Grapefruit Pink", "Grapefruit White", "Pomelo Sweetie", "Clementine",
    "Mandarine", "Tangelo", "Kumquats",
]
NOME_PT = {"maca": "maçã", "noz": "noz", "abacaxi": "abacaxi", "pera": "pera", "tomate": "tomate",
           "pimentao": "pimentão", "laranja": "laranja", "morango": "morango", "batata": "batata vermelha",
           "couveflor": "couve-flor", "milho": "milho", "cereja": "cereja", "roma": "romã", "outros": "outros"}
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
TREINADAS = [REFERENCIA, ANCORA, ANCORA_NULO, *RIVAIS]

MEAN = torch.tensor(CIFAR100_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(CIFAR100_STD).view(1, 3, 1, 1)


# ======================================================================================
# dados
# ======================================================================================
_CACHE = {}


def variedades(classe):
    return POOL_OUTROS if classe == "outros" else GRUPOS[classe]


def pool_outros():
    """As classes de 'outros' e as classes do Fruits-360 que não aparecem em nenhum treino."""
    usadas = {v for c in TREINADAS for v in GRUPOS[c]} | set(POOL_OUTROS)
    fora = [v for v in f360.nomes_classes() if v not in usadas]
    return list(POOL_OUTROS), fora


def sondas_neutras():
    """Variedades do Fruits-360 que nunca entram em nenhum treino nem em 'outros' e não são parecidas com a maçã ou
    com algum rival (nem as sondas parecidas)."""
    parecidas = {v for c in SONDAS_PARECIDAS for v in GRUPOS[c]}
    return [v for v in pool_outros()[1] if v not in PARECIDAS_FORA and v not in parecidas]


def _classe_dados(classe):
    """Imagens uint8 100 × 100 de treino (N_TREINO + N_VAL) e de teste (N_TESTE) de uma classe, equilibradas entre
    as variedades, com cache em disco (sorteio fixo: as mesmas imagens em todas as condições e sementes)."""
    if classe in _CACHE:
        return _CACHE[classe]
    CACHE.mkdir(parents=True, exist_ok=True)
    arq = CACHE / f"{classe}.npz"
    if not arq.is_file():
        semente = 2026 + sum(map(ord, classe))
        tr, vtr = f360._amostrar(variedades(classe), N_TREINO + N_VAL, "train", semente)
        te, vte = f360._amostrar(variedades(classe), N_TESTE, "test", semente + 1)
        np.savez_compressed(arq, tr=tr, vtr=vtr, te=te, vte=vte)
    d = np.load(arq)
    _CACHE[classe] = (d["tr"], d["vtr"], d["te"], d["vte"])
    return _CACHE[classe]


def dados_tarefa(classes, tam=TAM):
    """Tensores (em [0, 1], tam × tam) de treino, validação e teste. A validação são N_VAL imagens de cada classe,
    com sorteio fixo por classe (a mesma divisão em todas as condições e sementes)."""
    tr, va, te = [], [], []
    for k, c in enumerate(classes):
        a, _, b, _ = _classe_dados(c)
        perm = np.random.default_rng(42 + sum(map(ord, c))).permutation(len(a))
        va.append((a[perm[:N_VAL]], k)); tr.append((a[perm[N_VAL:]], k)); te.append((b, k))
    conv = lambda lst: (f360.reduzir(np.concatenate([a for a, _ in lst]), tam),  # noqa: E731
                        torch.cat([torch.full((len(a),), k) for a, k in lst]))
    return conv(tr), conv(va), conv(te)


def imagens_teste(classe, tam=TAM, com_variedade=False):
    """Imagens de teste (em [0, 1]) de uma classe do experimento, de 'outros' ou de uma sonda parecida."""
    chave = ("teste", classe, tam)
    if chave not in _CACHE:
        _, _, b, vte = _classe_dados(classe)
        _CACHE[chave] = (f360.reduzir(b, tam), vte)
    X, v = _CACHE[chave]
    return (X, v) if com_variedade else X


def imagens_variedade(variedade, n=None, tam=TAM, semente=0):
    """Imagens de teste de uma variedade qualquer do Fruits-360 (por exemplo, as sondas neutras)."""
    chave = ("var", variedade, n, tam)
    if chave not in _CACHE:
        df = f360._parquet("test")
        idx = np.flatnonzero(df.label.values == f360.nomes_classes().index(variedade))
        if n is not None and len(idx) > n:
            idx = np.sort(np.random.default_rng(semente).choice(idx, n, replace=False))
        import io
        from PIL import Image
        imgs = np.stack([np.array(Image.open(io.BytesIO(df.image.iloc[i]["bytes"])).convert("RGB")) for i in idx])
        _CACHE[chave] = f360.reduzir(imgs, tam)
    return _CACHE[chave]


# ======================================================================================
# treino (o mesmo do base.ipynb, com os dados já na GPU)
# ======================================================================================
def _avaliar(model, X, y, mean, std, K):
    model.eval()
    acertos = torch.zeros(K)
    total = torch.zeros(K)
    with torch.no_grad(), torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
        for i in range(0, len(X), 250):
            p = model((X[i:i + 250] - mean) / std).argmax(1).cpu()
            yy = y[i:i + 250].cpu()
            for k in range(K):
                m = yy == k
                total[k] += m.sum()
                acertos[k] += (p[m] == k).sum()
    return (acertos / total.clamp(min=1)).tolist(), float(acertos.sum() / total.sum())


def _lotes_por_epoca(n_classes):
    return -(-n_classes * N_TREINO // LOTE)


PASSOS = EPOCAS * _lotes_por_epoca(4)                # passos de otimização de toda rede (2600)


def epocas_da(cond):
    """Épocas para a condição treinar PASSOS passos (200 para 4 classes, 260 para 3)."""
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
               weight_decay=5e-4, batch_size=LOTE, dropout=0.5, augment=True, n_treino=N_TREINO, n_val=N_VAL,
               model_variant="cifar", img_size=TAM, dataset="fruits360", passos=epocas * -(-len(Xtr) // LOTE),
               variedades={c: variedades(c) for c in classes})
    hist = {"train_loss": [], "train_acc": [], "val_acc": []}
    melhor, t0 = -1.0, time.time()
    N = len(Xtr)
    for ep in range(1, epocas + 1):
        model.train()
        perm = torch.randperm(N, device=DEV, generator=g)
        soma, acertos = 0.0, 0
        for i in range(0, N, LOTE):
            idx = perm[i:i + LOTE]
            x = (f360._aumentar(Xtr[idx], g) - mean) / std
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
    json.dump(cfg, open(rd / "config.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(hist, open(rd / "history.json", "w"))
    json.dump(met, open(rd / "test_metrics.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    if verbose:
        print(f"  {cond}/s{semente}: teste final {met['final']['test_acc']:.3f} · melhor val ép. "
              f"{met['melhor_val']['epoch']} ({met['melhor_val']['test_acc']:.3f}) · {met['tempo_s']:.0f}s", flush=True)
    return rd


def treinar_todos(condicoes=None, sementes=None, refazer=False, log_cada=25):
    """Treina todas as combinações condição × semente (pula as que já têm model_final.pt), mostrando o progresso.
    A ordem é semente a semente (todas as condições da semente 0, depois da 1...), para que as análises possam
    começar com algumas sementes de cada condição."""
    fila = [(c, s) for s in (sementes or SEMENTES) for c in (condicoes or CONDICOES)]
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
    """Copia os pesos para models/fruits360/ no formato do cross-run-experiments (cfg com model_variant, img_size,
    usuario, teste; selected; class_names; epoch; val_acc; model_state). Como as classes não são do CIFAR-100,
    'selected' é -1 para todas, e as variedades do Fruits-360 de cada classe ficam em cfg['variedades']."""
    destino = Path(destino or MODELS)
    destino.mkdir(parents=True, exist_ok=True)
    saida = []
    for cond in condicoes or CONDICOES:
        for s in sementes or SEMENTES:
            arq = run_dir(cond, s) / ("model_final.pt" if qual == "final" else "model.pt")
            if not arq.is_file():
                continue
            ck = torch.load(arq, map_location="cpu")
            cfg = dict(ck["cfg"], usuario=usuario, teste=f"semente{s}", checkpoint=qual)
            dst = destino / nome_models(cond, s, usuario)
            torch.save({"model_state": ck["model_state"], "cfg": cfg, "selected": [-1] * len(ck["class_names"]),
                        "class_names": ck["class_names"], "epoch": ck["epoch"], "val_acc": ck["val_acc"]}, dst)
            saida.append(dst)
    return saida


# ======================================================================================
# modelos carregados
# ======================================================================================
class Modelo(nn.Module):
    """Rede treinada com a normalização embutida (recebe imagens em [0, 1], redimensionadas para TAM se preciso)."""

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
        if x.shape[-1] != TAM:
            x = F.interpolate(x, size=(TAM, TAM), mode="bilinear", antialias=True, align_corners=False)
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
    arq = run_dir(cond, semente) / "test_metrics.json"
    if not arq.is_file():
        return None
    return json.loads(arq.read_text(encoding="utf-8"))["final"]["per_class"][REFERENCIA]


def sementes_validas(cond):
    """Sementes treinadas cuja acurácia da referência é ≥ LIMIAR_EXCLUSAO (PROTOCOLO.md, 4.1)."""
    return [s for s in SEMENTES if (run_dir(cond, s) / "model_final.pt").is_file()
            and (acuracia_referencia(cond, s) or 0) >= LIMIAR_EXCLUSAO]


def excluidas():
    return [(c, s) for c in CONDICOES for s in SEMENTES
            if (run_dir(c, s) / "model_final.pt").is_file() and s not in sementes_validas(c)]


def todos(condicoes=None):
    return [carregar(c, s) for c in (condicoes or CONDICOES) for s in sementes_validas(c)]


CAMADAS = [f"conv{b}_{i}" for b, n in ((1, 2), (2, 2), (3, 3), (4, 3), (5, 3)) for i in range(1, n + 1)] + ["fc1"]


def ativacoes(model, X, camadas=None, lote=100):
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

"""Gera um dataset sintético de formas geométricas sobre fundo branco.

Estrutura gerada (formato ImageFolder do torchvision):

    dataset_sintetico/
        triangulo/triangulo_0000.png ...
        quadrado/quadrado_0000.png ...
        circulo/circulo_0000.png ...
        metadados.csv     # uma linha por forma: arquivo, classe, centro, tamanho, bbox
        config.json       # parâmetros usados na geração

Uso:
    python dataset_sintetico.py                     # usa a CONFIG abaixo
    python dataset_sintetico.py --por-classe 100    # sobrescreve alguns parâmetros
    python dataset_sintetico.py --sobrescrever      # apaga a pasta de saída antes de gerar

Para mudar cores, formas por imagem, escala etc., edite CONFIG e CLASSES.
"""
import argparse
import csv
import json
import math
import random
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

# ============================================================================ CONFIGURAÇÃO

CONFIG = dict(
    pasta_saida="dataset_sintetico",
    tamanho_imagem=256,          # imagens quadradas (px)
    cor_fundo=(255, 255, 255),
    por_classe=1000,             # exemplares por classe
    formas_por_imagem=(1, 4),    # (mín, máx), inclusivo
    tamanho_forma=(30, 100),     # largura da forma em px (mín, máx), sorteada por forma
    margem=4,                    # distância mínima (px) entre formas e até a borda
    permitir_sobreposicao=False,
    supersampling=4,             # desenha em N× a resolução e reduz (bordas suaves); 1 = sem antialias
    seed=42,
)

# Cada classe: tipo de forma + cor RGB. Para adicionar uma classe, inclua uma entrada aqui.
# Tipos disponíveis: ver FORMAS (abaixo).
CLASSES = {
    "triangulo": dict(forma="triangulo", cor=(0, 255, 0)),
    "quadrado": dict(forma="quadrado", cor=(0, 0, 255)),
    "circulo": dict(forma="circulo", cor=(255, 0, 0)),
}

# ============================================================================ FORMAS
# Cada função recebe o centro (cx, cy) e a largura `s` e devolve a forma para ImageDraw,
# junto com a altura (usada para posicionar sem sair da imagem / sem sobrepor).


def _triangulo(cx, cy, s):
    """Triângulo equilátero apontando para cima, com lado s."""
    h = s * math.sqrt(3) / 2
    pts = [(cx, cy - h / 2), (cx - s / 2, cy + h / 2), (cx + s / 2, cy + h / 2)]
    return ("polygon", pts), h


def _quadrado(cx, cy, s):
    return ("rectangle", [cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2]), s


def _circulo(cx, cy, s):
    return ("ellipse", [cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2]), s


FORMAS = {"triangulo": _triangulo, "quadrado": _quadrado, "circulo": _circulo}


def altura_forma(forma, s):
    return FORMAS[forma](0, 0, s)[1]


# ============================================================================ GERAÇÃO


def sortear_posicoes(rng, forma, n, cfg, max_tentativas=200):
    """Sorteia até n formas (centro + largura) dentro da imagem, sem sobreposição se configurado.
    Retorna lista de dicts com cx, cy, s e bbox (x0, y0, x1, y1)."""
    W = cfg["tamanho_imagem"]
    m = cfg["margem"]
    lo, hi = cfg["tamanho_forma"]
    colocadas = []
    for _ in range(n):
        for _ in range(max_tentativas):
            s = rng.uniform(lo, hi)
            h = altura_forma(forma, s)
            if s + 2 * m > W or h + 2 * m > W:
                continue
            cx = rng.uniform(m + s / 2, W - m - s / 2)
            cy = rng.uniform(m + h / 2, W - m - h / 2)
            bbox = (cx - s / 2, cy - h / 2, cx + s / 2, cy + h / 2)
            if cfg["permitir_sobreposicao"] or all(not _colide(bbox, o["bbox"], m) for o in colocadas):
                colocadas.append(dict(cx=cx, cy=cy, s=s, bbox=bbox))
                break
        else:
            raise RuntimeError(
                f"Não coube a forma {len(colocadas) + 1}/{n} após {max_tentativas} tentativas; "
                "reduza tamanho_forma, margem ou formas_por_imagem."
            )
    return colocadas


def _colide(a, b, margem):
    return not (a[2] + margem <= b[0] or b[2] + margem <= a[0] or a[3] + margem <= b[1] or b[3] + margem <= a[1])


def desenhar(forma, cor, posicoes, cfg):
    W, k = cfg["tamanho_imagem"], cfg["supersampling"]
    img = Image.new("RGB", (W * k, W * k), tuple(cfg["cor_fundo"]))
    draw = ImageDraw.Draw(img)
    for p in posicoes:
        (metodo, geom), _ = FORMAS[forma](p["cx"] * k, p["cy"] * k, p["s"] * k)
        getattr(draw, metodo)(geom, fill=tuple(cor))
    if k > 1:
        img = img.resize((W, W), Image.LANCZOS)
    return img


def gerar(cfg=CONFIG, classes=CLASSES, sobrescrever=False):
    for nome, c in classes.items():
        if c["forma"] not in FORMAS:
            raise ValueError(f"Classe {nome!r}: forma {c['forma']!r} desconhecida (opções: {list(FORMAS)})")
    n_min, n_max = cfg["formas_por_imagem"]
    if not 1 <= n_min <= n_max:
        raise ValueError("formas_por_imagem deve ser (mín, máx) com 1 <= mín <= máx")

    saida = Path(cfg["pasta_saida"])
    if saida.exists():
        if not sobrescrever:
            raise FileExistsError(f"{saida} já existe; use --sobrescrever para apagar e gerar de novo.")
        shutil.rmtree(saida)
    saida.mkdir(parents=True)

    rng = random.Random(cfg["seed"])
    linhas = []
    digitos = len(str(cfg["por_classe"] - 1))
    for nome, c in classes.items():
        (saida / nome).mkdir()
        for i in range(cfg["por_classe"]):
            n = rng.randint(n_min, n_max)
            posicoes = sortear_posicoes(rng, c["forma"], n, cfg)
            arquivo = f"{nome}/{nome}_{i:0{digitos}d}.png"
            desenhar(c["forma"], c["cor"], posicoes, cfg).save(saida / arquivo)
            for p in posicoes:
                x0, y0, x1, y1 = (round(v, 2) for v in p["bbox"])
                linhas.append(dict(arquivo=arquivo, classe=nome, n_formas=n,
                                   cx=round(p["cx"], 2), cy=round(p["cy"], 2), largura=round(p["s"], 2),
                                   x0=x0, y0=y0, x1=x1, y1=y1))
        print(f"{nome}: {cfg['por_classe']} imagens")

    with open(saida / "metadados.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    with open(saida / "config.json", "w") as f:
        json.dump(dict(config=cfg, classes=classes), f, indent=2, ensure_ascii=False)
    print(f"pronto: {saida.resolve()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pasta-saida")
    ap.add_argument("--por-classe", type=int)
    ap.add_argument("--min-formas", type=int)
    ap.add_argument("--max-formas", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--sobrescrever", action="store_true", help="apaga a pasta de saída se já existir")
    args = ap.parse_args()

    cfg = dict(CONFIG)
    if args.pasta_saida:
        cfg["pasta_saida"] = args.pasta_saida
    if args.por_classe is not None:
        cfg["por_classe"] = args.por_classe
    if args.seed is not None:
        cfg["seed"] = args.seed
    lo, hi = cfg["formas_por_imagem"]
    cfg["formas_por_imagem"] = (args.min_formas or lo, args.max_formas or hi)
    gerar(cfg, CLASSES, args.sobrescrever)


if __name__ == "__main__":
    main()

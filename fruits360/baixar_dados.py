"""Baixa os dados do experimento para fruits360/dados/ (cerca de 500 MB). Uso: python baixar_dados.py

* Fruits-360 (Mureșan & Oltean, 2018), cópia em parquet no Hugging Face (PedroSampaio/fruits-360): 113 classes,
  fotos 100 × 100 sobre fundo branco. Os nomes das classes, na ordem dos rótulos, estão em dados/classes_fruits360.json.
* Fruit8 (DavidGU101/Fruit8): fotos da web, usadas só como teste com imagens naturais.

Confere o SHA-256 de cada arquivo com o dos arquivos usados nas análises do notebook.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

DESTINO = Path(__file__).resolve().parent / "dados"
ARQUIVOS = {
    "fruits360_train.parquet": (
        "https://huggingface.co/datasets/PedroSampaio/fruits-360/resolve/main/data/"
        "train-00000-of-00001-086dc013443c484c.parquet",
        "f106d2e75ef050c474eef29ad7dfb16faf5965b71eeef16a05761badb4004a98"),
    "fruits360_test.parquet": (
        "https://huggingface.co/datasets/PedroSampaio/fruits-360/resolve/main/data/"
        "test-00000-of-00001-0d294abe3826b2e6.parquet",
        "23efb4f7d60acc3fc141ca97c77ac27ec16dd7d8b172acf62bc8d90fe3af41cf"),
    "fruit8_train.parquet": (
        "https://huggingface.co/api/datasets/DavidGU101/Fruit8/parquet/default/train/0.parquet",
        "1a001a51789ce4f265dcbae0c290e20e169de8b4066c2a726f26a387031dbd2c"),
}


def sha256(arq):
    h = hashlib.sha256()
    with open(arq, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def main():
    DESTINO.mkdir(exist_ok=True)
    ok = True
    for nome, (url, esperado) in ARQUIVOS.items():
        arq = DESTINO / nome
        if not arq.is_file():
            print(f"baixando {nome} ...", flush=True)
            tmp = arq.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(arq)
        bate = sha256(arq) == esperado
        ok &= bate
        print(f"  {nome}: {arq.stat().st_size / 1e6:.0f} MB · " +
              ("SHA-256 confere" if bate else "SHA-256 DIFERENTE do usado nas análises (o arquivo mudou na origem?)"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
